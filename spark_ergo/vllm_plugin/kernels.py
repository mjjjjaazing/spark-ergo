"""Lazy wrappers over `exllamav3_ext` CUDA kernels for Amazon Ergo EXL3 (`mul1`, K=2..6)."""

from __future__ import annotations

import os
from threading import local
from typing import Any

TILE = 16
HAD_BLOCK = 128
MAX_RECONSTRUCT_SLICE_N = 16384
_EXT: Any = None
_CUSTOM_OPS_REGISTERED = False
_WARM_GEMM_SHAPES: set[tuple[int, int, int, int, int, bool, bool]] = set()
_TP_MOE_WORKSPACE = local()


def get_exl3_ext() -> Any:
    """Lazily load the compiled `exllamav3_ext` CUDA extension.

    Imports `torch` first so `libc10.so` / `libtorch_python.so` are resident in
    process memory before loading the pybind11 extension.
    """
    global _EXT
    if _EXT is None:
        import torch  # noqa: F401

        try:
            import exllamav3_ext  # type: ignore[import-not-found]
        except ImportError:
            from exllamav3.ext import exllamav3_ext  # type: ignore[import-not-found]
        _EXT = exllamav3_ext
    return _EXT


def bits_from_trellis_shape(shape: tuple[int, ...]) -> int:
    if len(shape) != 3 or shape[2] % TILE != 0:
        raise ValueError(f"Invalid EXL3 trellis shape: {shape}")
    return int(shape[2]) // TILE


def _exl3_gemm_without_tuning(ext: Any, x: Any, rows: int, k: int, n: int, bits: int):
    # CUDA shape IDs 5, 6, 7 share a packed weight load across 32, 48, 64 rows.
    # Pick the fewest passes, then the smaller tile for the tail.
    candidates = ((5, 32), (6, 48), (7, 64))
    if rows > 16 and ext.exl3_gemm_num_kernel_shapes() >= 7:
        for mode, _ in sorted(candidates, key=lambda tile: (rows + tile[1] - 1) // tile[1]):
            if ext.exl3_gemm_shape_compat(mode, rows, k, n, bits):
                return mode, 0
    # A positive SM count also bypasses autotuning, using the extension's
    # compatible shape selector when none of the wide tiles applies.
    return -1, ext.g_get_num_sms(x.get_device())


def build_mgemm_ptr_tables(
    trellis: Any,
    suh: Any,
    svh: Any,
) -> tuple[Any, Any, Any]:
    """Build int64 GPU pointer tables for stacked `[E, ...]` EXL3 expert weights."""
    import torch

    if trellis.ndim != 4 or suh.ndim != 2 or svh.ndim != 2:
        raise ValueError(
            f"Expected stacked [E, ...] tensors, got trellis={tuple(trellis.shape)}, "
            f"suh={tuple(suh.shape)}, svh={tuple(svh.shape)}"
        )
    count = int(trellis.shape[0])
    device = trellis.device
    ptrs_trellis = torch.tensor(
        [trellis[i].data_ptr() for i in range(count)], dtype=torch.long, device=device
    )
    ptrs_suh = torch.tensor(
        [suh[i].data_ptr() for i in range(count)], dtype=torch.long, device=device
    )
    ptrs_svh = torch.tensor(
        [svh[i].data_ptr() for i in range(count)], dtype=torch.long, device=device
    )
    return ptrs_trellis, ptrs_suh, ptrs_svh


def build_mixedk_bit_tables(
    trellis: Any, k_up: int, k_down: int,
) -> tuple[Any, Any]:
    import torch

    return tuple(
        torch.full((len(trellis),), 2 * bits, dtype=torch.int32, device=trellis.device)
        for bits in (k_up, k_down)
    )


def prepare_safe_moe_up_svh(
    up_svh: Any,
    down_suh: Any,
    *,
    up_svh_max: float = 8.0,
    up2_down_max: float = 16.0,
) -> tuple[Any, Any | None]:
    """Power-of-2 downscale outlier expert `up_svh` rows so FP16 `ReLU^2` cannot overflow.

    `exl3_moe_mixedk` (`ACT_RELU2_NOGATE`) squares `up(x)` in FP16 and both
    `exl3_moe_mixedk` and `exl3_moe_coop` store `had128(ReLU(up)^2 * down_suh)`
    in FP16. Outlier experts (e.g. `|up_svh| = 273..278`, `up_svh^2 * down_suh > 13,000`)
    overflow FP16 (> 65,504) to `inf -> NaN` on normal activations. Because `ReLU^2`
    is strictly positive-homogeneous of degree 2 and Ergo's expert projections are
    bias-free, scaling expert `e`'s `up_svh` by `s_e = 2^(-k_e)` scales its local
    `down` partial by `s_e^2` exactly, which we undo in FP32 via `inv_scale_sq[e]`.
    Layers without outliers return `(up_svh, None)` for zero overhead.
    """
    import torch

    if up_svh.numel() == 0:
        return up_svh, None
    up_abs = up_svh.float().abs()
    umax = up_abs.amax(dim=-1)
    pmax = (up_abs.square() * down_suh.float().abs()).amax(dim=-1)
    need = torch.maximum(umax / up_svh_max, torch.sqrt(pmax / up2_down_max)).clamp(min=1.0)
    shifts = torch.ceil(torch.log2(need)).clamp(min=0.0)
    if float(shifts.max().item()) == 0.0:
        return up_svh, None
    scale = torch.pow(2.0, -shifts)
    safe_svh = (up_svh.float() * scale.unsqueeze(-1)).to(up_svh.dtype).contiguous()
    inv_scale_sq = torch.pow(2.0, 2.0 * shifts).to(torch.float32).contiguous()
    return safe_svh, inv_scale_sq


def exl3_linear_forward(
    x: Any,
    trellis: Any,
    suh: Any,
    svh: Any,
    *,
    mul1: bool = True,
    mcg: bool = False,
    reconstruct_threshold: int | None = None,
    dynamic_fp16_scale: bool = False,
    fp16_input_limit: float = 16.0,
    output_scale: float = 1.0,
) -> Any:
    """Run one EXL3 matrix multiply `x @ W_eff` using `exllamav3_ext`.

    For small/decode batches (`rows <= reconstruct_threshold`), uses fused `exl3_gemm`.
    For large prefill batches, reconstructs (in N-slices capped at `MAX_RECONSTRUCT_SLICE_N`)
    via `had_r_128` + `reconstruct` / `reconstruct_slice` + cuBLAS `torch.mm`.

    When `dynamic_fp16_scale=True` (used for post-ReLU^2 `down` projections whose
    squared activations can exceed FP16 max 65,504), dynamically scales each row so
    `|a_half| <= fp16_input_limit` before the FP16 kernel and rescales the output.
    """
    import torch

    if reconstruct_threshold is None:
        reconstruct_threshold = int(os.environ.get("SPARK_ERGO_EXL3_RECON_THRESHOLD", "144"))

    in_features = int(trellis.shape[0]) * TILE
    out_features = int(trellis.shape[1]) * TILE
    out_shape = x.shape[:-1] + (out_features,)
    out_dtype = x.dtype

    rows = x.numel() // x.shape[-1]
    if rows == 0:
        return torch.empty(out_shape, dtype=out_dtype, device=x.device)

    a = x.reshape(rows, x.shape[-1])
    if a.shape[1] != in_features:
        raise ValueError(f"EXL3 input width {a.shape[1]} != trellis in_features {in_features}")

    scale = None
    if dynamic_fp16_scale:
        a_f32 = a.float()
        row_max = a_f32.abs().amax(dim=-1, keepdim=True)
        min_scale = 1e-6 if output_scale != 1.0 else 1.0
        scale = (row_max / fp16_input_limit).clamp(min=min_scale)
        a_half = (a_f32 / scale).to(torch.half).contiguous()
    else:
        a_half = a.to(torch.half).contiguous() if a.dtype != torch.half else a.contiguous()

    ext = get_exl3_ext()
    if reconstruct_threshold > 0 and rows > reconstruct_threshold:
        bits = bits_from_trellis_shape(tuple(trellis.shape))
        a_had = torch.empty_like(a_half)
        ext.had_r_128(a_half, a_had, suh, None, 1.0)
        y = torch.empty((rows, out_features), dtype=torch.half, device=x.device)
        if out_features <= MAX_RECONSTRUCT_SLICE_N:
            w_inner = torch.empty((in_features, out_features), dtype=torch.half, device=trellis.device)
            ext.reconstruct(w_inner, trellis, bits, mcg, mul1)
            torch.mm(a_had, w_inner, out=y)
            del w_inner
        else:
            slice_buf = torch.empty(
                (in_features * MAX_RECONSTRUCT_SLICE_N,), dtype=torch.half, device=trellis.device
            )
            for n_start in range(0, out_features, MAX_RECONSTRUCT_SLICE_N):
                n_end = min(n_start + MAX_RECONSTRUCT_SLICE_N, out_features)
                width = n_end - n_start
                w_slice = slice_buf[: in_features * width].view(in_features, width)
                ext.reconstruct_slice(w_slice, trellis, bits, mcg, mul1, n_start)
                y[:, n_start:n_end].copy_(torch.mm(a_had, w_slice))
            del slice_buf
        ext.had_r_128(y, y, None, svh, 1.0)
    else:
        y = torch.empty((rows, out_features), dtype=torch.half, device=x.device)
        a_had = torch.empty_like(a_half)
        mode, force_sms = -1, 0
        warm_key = None
        if x.is_cuda:
            bits = bits_from_trellis_shape(tuple(trellis.shape))
            key = (x.get_device(), rows, in_features, out_features, bits, mcg, mul1)
            capturing = torch.cuda.is_current_stream_capturing()
            # A cold autotune entry synchronizes the capture stream. Wide
            # scheduler warmup also avoids launching the tuner candidates.
            max_tuned_rows = int(os.environ.get("SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS", "64"))
            if (max_tuned_rows > 0 and rows > max_tuned_rows) or (
                capturing and key not in _WARM_GEMM_SHAPES
            ):
                mode, force_sms = _exl3_gemm_without_tuning(
                    ext, x, rows, in_features, out_features, bits,
                )
            elif not capturing:
                warm_key = key
        ext.exl3_gemm(a_half, trellis, y, suh, a_had, svh, mode, mcg, mul1, force_sms)
        if warm_key is not None:
            _WARM_GEMM_SHAPES.add(warm_key)

    if scale is not None:
        total_scale = scale * output_scale if output_scale != 1.0 else scale
        y_out = (y.float() * total_scale).to(out_dtype)
    elif output_scale != 1.0:
        y_out = (y.float() * output_scale).to(out_dtype)
    elif out_dtype != torch.half:
        y_out = y.to(out_dtype)
    else:
        y_out = y
    return y_out.view(out_shape)


def _ergo_relu2(x: Any) -> Any:
    import torch
    import torch.nn.functional as F

    return F.relu(x.float()).square().to(torch.half)


def _ergo_expert_rmsnorm_bf16(down_fp32: Any, scale: Any, eps: float) -> Any:
    """Exact Ergo per-expert output RMSNorm with bf16 rounding matching `vllm.models.ergo.ops`."""
    import torch

    inv_rms = torch.rsqrt(down_fp32.square().mean(dim=-1, keepdim=True) + eps)
    return (down_fp32 * inv_rms * scale.float()).to(torch.bfloat16).float()


def ergo_expert_rmsnorm_combine(
    routed_full: Any,
    expert_norm_scale: Any,
    topk_ids: Any,
    topk_weights: Any,
    eps: float = 1e-12,
    out_dtype: Any | None = None,
    *,
    mask_negative: bool = False,
) -> Any:
    """Apply expert FP32 RMSNorm, round to BF16, and mix reduced or local routes."""
    import torch

    if out_dtype is None:
        out_dtype = routed_full.dtype
    rows, top_k, hidden = routed_full.shape
    if (
        routed_full.is_cuda
        and rows > 0 and 0 < top_k <= 32 and 0 < hidden <= 16384
        and routed_full.stride(-1) == expert_norm_scale.stride(-1) == 1
        and os.environ.get("SPARK_ERGO_TRITON_EXPERT_NORM", "1") == "1"
    ):
        from .expert_norm_triton import expert_rmsnorm_combine

        return expert_rmsnorm_combine(
            routed_full, expert_norm_scale, topk_ids, topk_weights, eps, out_dtype,
            mask_negative=mask_negative,
        )
    ids_i64 = topk_ids.to(torch.int64)
    if mask_negative:
        valid = ids_i64 >= 0
        safe_ids = ids_i64.clamp(min=0)
        scales = expert_norm_scale[safe_ids]
        normed = _ergo_expert_rmsnorm_bf16(routed_full.float(), scales, eps)
        w = torch.where(valid, topk_weights.float(), torch.zeros_like(topk_weights, dtype=torch.float32))
        out_fp32 = (normed * w.unsqueeze(-1)).sum(dim=1)
    else:
        scales = expert_norm_scale[ids_i64]
        normed = _ergo_expert_rmsnorm_bf16(routed_full.float(), scales, eps)
        out_fp32 = (normed * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    return out_fp32.to(out_dtype)


def ergo_ep_rmsnorm_combine_compact(
    compact_routes: Any,
    expert_norm_scale: Any,
    slot_pos: Any,
    local_ids: Any,
    topk_weights: Any,
    eps: float = 1e-12,
    out_dtype: Any | None = None,
) -> Any:
    """Apply exact FP32 per-expert RMSNorm + weighted sum over compacted EP4 valid routes."""
    import torch

    if out_dtype is None:
        out_dtype = compact_routes.dtype
    rows, top_k = local_ids.shape
    hidden = expert_norm_scale.shape[1]
    if compact_routes.shape[0] == 0:
        return torch.zeros((rows, hidden), device=local_ids.device, dtype=out_dtype)
    if (
        compact_routes.is_cuda
        and rows > 0 and 0 < top_k <= 32 and 0 < hidden <= 16384
        and compact_routes.stride(-1) == expert_norm_scale.stride(-1) == 1
        and os.environ.get("SPARK_ERGO_TRITON_EXPERT_NORM", "1") == "1"
    ):
        from .expert_norm_triton import expert_rmsnorm_combine_compact

        return expert_rmsnorm_combine_compact(
            compact_routes, expert_norm_scale, slot_pos, local_ids, topk_weights, eps, out_dtype,
        )
    out_fp32 = torch.zeros((rows, hidden), device=local_ids.device, dtype=torch.float32)
    valid = (slot_pos >= 0) & (local_ids >= 0)
    if bool(valid.any()):
        t_idx, k_idx = torch.nonzero(valid, as_tuple=True)
        pos = slot_pos[t_idx, k_idx].to(torch.int64)
        eids = local_ids[t_idx, k_idx].to(torch.int64)
        vals = compact_routes.index_select(0, pos).float()
        scales = expert_norm_scale.index_select(0, eids)
        normed = _ergo_expert_rmsnorm_bf16(vals, scales, eps)
        w = topk_weights[t_idx, k_idx].float().unsqueeze(-1)
        out_fp32.index_add_(0, t_idx, normed * w)
    return out_fp32.to(out_dtype)


def _mixedk_workspace(
    ext: Any, x: Any, inter_size: int, buffer_rows: int, capturing: bool,
) -> tuple[Any, ...]:
    import torch

    hidden = x.shape[1]
    concurrency = ext.exl3_moe_max_concurrency(x.get_device())
    buffers = None
    if not capturing:
        # Eager work on this stream reuses the same storage across layers.
        # Captures use their graph memory pool so replays don't share live scratch.
        cache = getattr(_TP_MOE_WORKSPACE, "buffers", None)
        if cache is None:
            cache = _TP_MOE_WORKSPACE.buffers = {}
        stream = torch.cuda.current_stream(x.device)
        key = (x.device, stream.cuda_stream, concurrency, hidden, inter_size)
        buffers = cache.get(key)
        if buffers is not None and buffers[0].shape[1] >= buffer_rows:
            return buffers

    # ReLU² writes the activated intermediate and down GEMM result to the
    # gate-side buffers. The CUDA kernel accesses all four via restrict pointers.
    buffers = tuple(
        torch.empty((concurrency, buffer_rows, width), dtype=torch.half, device=x.device)
        for width in (hidden, hidden, inter_size, inter_size)
    )
    if not capturing:
        cache[key] = buffers
    return buffers


def _mixedk_routes(topk_ids: Any, experts: int) -> tuple[Any, ...]:
    import torch

    eid = topk_ids.to(torch.long).reshape(-1)
    valid = eid >= 0
    # The kernel ignores the last bin. Its valid experts appear first in sorted order.
    safe_eid = torch.where(valid, eid, experts)
    order = safe_eid.argsort(stable=True)
    counts = torch.zeros(experts + 1, dtype=torch.long, device=eid.device)
    counts.scatter_add_(0, safe_eid, torch.ones_like(safe_eid))
    return eid, valid, safe_eid, order, counts


def _exl3_ergo_tp_moe_mixedk(
    ext: Any,
    x: Any,
    topk_ids: Any,
    up_ptrs: tuple[Any, Any, Any],
    down_ptrs: tuple[Any, Any, Any],
    bit_tables: tuple[Any, Any],
    inter_size: int,
    max_bits: int,
    mul1: bool,
    mcg: bool,
    capturing: bool,
    up_inv_scale_sq: Any | None = None,
) -> Any:
    import torch

    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts = up_ptrs[0].numel()
    eid, valid, safe_eid, order, counts = _mixedk_routes(topk_ids, experts)

    launches = [(1, rows, 16, -1)]
    buffer_rows = max(rows, 16)
    if not capturing and rows > 16 and mul1:
        # One readback supplies both exact tier sizes and the workspace row bound.
        # Exclude the last bin, which holds padded routes and is ignored by CUDA.
        expert_counts = counts[:-1].tolist()
        max_count = max(expert_counts, default=0)
        if not max_count:
            return x.new_zeros((rows, top_k, hidden))
        # The M5a probe favored m16. Keep that control for the wide-chunk sweep.
        if os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_MTILE") == "1":
            launches = [
                (lo, hi, tile, sum(lo <= count <= hi for count in expert_counts))
                for lo, hi, tile in ((33, max_count, 64), (17, 32, 32), (1, 16, 16))
            ]
            launches = [launch for launch in launches if launch[3]]
        else:
            launches = [(1, max_count, 16, sum(count > 0 for count in expert_counts))]
        buffer_rows = max(max_count, launches[0][2])

    offsets = counts.cumsum(0) - counts
    tokens = order // top_k

    scratch = torch.empty((eid.numel(), hidden), dtype=torch.float32, device=x.device)
    weight = torch.ones(eid.numel(), dtype=torch.half, device=x.device)
    temp = _mixedk_workspace(ext, x, inter_size, buffer_rows, capturing)
    up_bits, down_bits = bit_tables
    x_half = x.to(torch.half).contiguous()
    # ReLU² mode skips the gate projection. Per-route scratch bypasses the
    # extension's weighted combine so TP reduction and expert RMSNorm stay in Ergo.
    # In scratch mode the extension only uses output_state to check its shape.
    for count_lo, count_hi, m_tile, num_active in launches:
        ext.exl3_moe_mixedk(
            x_half, scratch[:rows], counts, tokens, weight, *temp,
            2, up_bits, up_bits, down_bits, *up_ptrs, *up_ptrs, *down_ptrs,
            mcg, mul1, mcg, mul1, mcg, mul1, 0.0, 0.0, num_active,
            scratch, offsets, count_lo, count_hi, m_tile, max_bits,
        )
    if up_inv_scale_sq is not None:
        ordered_eids = safe_eid.index_select(0, order).clamp(max=experts - 1)
        scratch.mul_(up_inv_scale_sq.index_select(0, ordered_eids).unsqueeze(-1))
    ordered = scratch.to(x.dtype)
    del scratch
    partials = torch.empty_like(ordered).index_copy_(0, order, ordered)
    del ordered
    return torch.where(valid[:, None], partials, 0).view(rows, top_k, hidden)


def _exl3_ergo_tp_moe_coop(
    ext: Any,
    x: Any,
    topk_ids: Any,
    up_ptrs: tuple[Any, Any, Any],
    down_ptrs: tuple[Any, Any, Any],
    inter_size: int,
    k_up: int,
    k_down: int,
    up_inv_scale_sq: Any | None = None,
    *,
    mcg: bool = False,
    mul1: bool = True,
) -> Any:
    import torch

    rows, hidden = x.shape
    top_k = topk_ids.shape[1]
    slots = rows * top_k
    # Keep one output row per route for the TP reduction and post-reduce RMSNorm.
    routed = x.to(torch.half).repeat_interleave(top_k, dim=0)
    ids = topk_ids.to(torch.long).reshape(slots, 1).contiguous()
    unit_weights = torch.ones_like(ids, dtype=torch.half)
    had_up = torch.empty_like(routed)
    up = torch.empty((slots, inter_size), dtype=torch.float32, device=x.device)
    activated = torch.empty((slots, inter_size), dtype=torch.half, device=x.device)
    down = torch.empty((slots, hidden), dtype=torch.float32, device=x.device)
    out = torch.empty_like(down)
    counter_size = slots * (inter_size // HAD_BLOCK + hidden // HAD_BLOCK + 2) + 3
    counters = torch.zeros(counter_size, device=x.device, dtype=torch.int32)
    # The upper expert bound is exclusive. With gating disabled, gate buffers are unused.
    ext.exl3_moe_coop(
        routed, ids, unit_weights, 0, up_ptrs[0].numel(), hidden,
        *up_ptrs, *up_ptrs, *down_ptrs, None, None, None, k_up, k_up, k_down,
        mcg, mul1, 2, 0.0, False, had_up, had_up, up, up, activated, down, counters,
        out, None, None,
    )
    if up_inv_scale_sq is not None:
        safe_ids = ids.reshape(-1).clamp(min=0, max=up_inv_scale_sq.shape[0] - 1)
        out.mul_(up_inv_scale_sq.index_select(0, safe_ids).unsqueeze(-1))
    return out.to(x.dtype).view(rows, top_k, hidden)


def exl3_ergo_tp_moe_partial(
    x: Any,
    topk_ids: Any,
    up_trellis: Any,
    up_suh: Any,
    up_svh: Any,
    down_trellis: Any,
    down_suh: Any,
    down_svh: Any,
    *,
    up_ptrs: tuple[Any, Any, Any] | None = None,
    down_ptrs: tuple[Any, Any, Any] | None = None,
    mixedk_bits: tuple[Any, Any] | None = None,
    up_inv_scale_sq: Any | None = None,
    mul1: bool = True,
    mcg: bool = False,
) -> Any:
    """Compute local TP-sharded Ergo MoE partial `[T, K, H]` before TP AllReduce + per-expert RMSNorm.

    Every rank holds `I_local = intermediate_size // tp_size` (e.g. 1024 = 8 Hadamard-128 blocks)
    of ALL `num_experts` (256), giving perfect load balance (zero EP4 straggler variance) and
    routing all collectives through the single `tp` group (`SparknetOneShotAllReduce`).
    """
    import torch
    import torch.nn.functional as F

    num_tokens, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    if num_tokens == 0:
        return torch.empty((0, top_k, hidden), dtype=x.dtype, device=x.device)

    total_slots = num_tokens * top_k
    max_mgemm_tokens = int(os.environ.get("SPARK_ERGO_TP_MOE_MGEMM_MAX_TOKENS", "16"))
    capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
    if x.is_cuda and up_ptrs is not None and down_ptrs is not None and mixedk_bits is not None:
        if (
            not capturing and num_tokens >= 128 and top_k > 0 and mcg != mul1
            and os.environ.get("SPARK_ERGO_TP_MOE_GROUPED_PREFILL") == "1"
            and torch.cuda.get_device_capability(x.device) == (12, 1)
            and x.dtype in (torch.half, torch.bfloat16, torch.float32)
        ):
            inter = up_trellis.shape[2] * TILE
            k_up = up_trellis.shape[3] // TILE
            k_down = down_trellis.shape[3] // TILE
            experts = up_ptrs[0].numel()
            if hidden % HAD_BLOCK == 0 and inter % HAD_BLOCK == 0 and experts > 0 and (
                2 <= k_up <= 4 and 2 <= k_down <= 4
            ):
                from .grouped_prefill import grouped_prefill

                eid, _, _, order, counts = _mixedk_routes(topk_ids, experts)
                return grouped_prefill(
                    x, eid, order, counts, up_ptrs, down_ptrs, mixedk_bits,
                    inter, top_k, mul1, up_inv_scale_sq,
                )
        fused_min = int(os.environ.get("SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS", "8"))
        fused_max = int(os.environ.get("SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS", "1024"))
        if fused_min <= num_tokens <= fused_max and mcg != mul1:
            ext = get_exl3_ext()
            if hasattr(ext, "exl3_moe_mixedk"):
                return _exl3_ergo_tp_moe_mixedk(
                    ext, x, topk_ids, up_ptrs, down_ptrs, mixedk_bits, up_trellis.shape[2] * TILE,
                    max(up_trellis.shape[3], down_trellis.shape[3]) // TILE,
                    mul1, mcg, capturing, up_inv_scale_sq=up_inv_scale_sq,
                )

    use_mgemm = (
        up_ptrs is not None
        and down_ptrs is not None
        and (capturing or (max_mgemm_tokens > 0 and num_tokens <= max_mgemm_tokens))
    )

    if use_mgemm:
        device = x.device
        up_sample_shape = tuple(up_trellis[0].shape)
        down_sample_shape = tuple(down_trellis[0].shape)
        inter_size = up_sample_shape[1] * TILE
        k_up = bits_from_trellis_shape(up_sample_shape)
        k_down = bits_from_trellis_shape(down_sample_shape)
        ext = get_exl3_ext()
        if (
            x.is_cuda and num_tokens in (5, 6)
            and (top_k, hidden, inter_size) == (8, 8192, 1024)
            and mcg != mul1
            and os.environ.get("SPARK_ERGO_TP_MOE_COOP") == "1"
            and hasattr(ext, "exl3_moe_coop")
        ):
            return _exl3_ergo_tp_moe_coop(
                ext, x, topk_ids, up_ptrs, down_ptrs, inter_size, k_up, k_down,
                up_inv_scale_sq=up_inv_scale_sq, mcg=mcg, mul1=mul1,
            )

        ids_flat = topk_ids.to(torch.int64).reshape(1, total_slots).contiguous()
        x_half = x.to(torch.half).contiguous()
        if num_tokens == 1:
            a_up = x_half.view(1, 1, hidden)
        else:
            a_up = (
                x_half.unsqueeze(1)
                .expand(num_tokens, top_k, hidden)
                .reshape(total_slots, 1, hidden)
                .contiguous()
            )

        a_had_up = torch.empty((total_slots, 1, hidden), dtype=torch.half, device=device)
        c_up = torch.empty((total_slots, 1, inter_size), dtype=torch.half, device=device)
        ext.exl3_mgemm(
            a_up,
            up_ptrs[0],
            c_up,
            up_ptrs[1],
            a_had_up,
            up_ptrs[2],
            ids_flat,
            None,
            float(k_up),
            -1,
            mcg,
            mul1,
            -1,
            -1,
            0,
            1,
        )

        act_f32 = F.relu(c_up.float()).square()
        s_act = (act_f32.amax(dim=-1, keepdim=True) / 16.0).clamp(min=1.0)
        act = (act_f32 / s_act).to(torch.half).contiguous()

        a_had_down = torch.empty((total_slots, 1, inter_size), dtype=torch.half, device=device)
        c_down = torch.empty((total_slots, 1, hidden), dtype=torch.half, device=device)
        ext.exl3_mgemm(
            act,
            down_ptrs[0],
            c_down,
            down_ptrs[1],
            a_had_down,
            down_ptrs[2],
            ids_flat,
            None,
            float(k_down),
            -1,
            mcg,
            mul1,
            -1,
            -1,
            0,
            1,
        )
        out_f32 = c_down.float() * s_act
        if up_inv_scale_sq is not None:
            safe_ids = ids_flat.reshape(-1).clamp(min=0, max=up_inv_scale_sq.shape[0] - 1)
            out_f32.mul_(up_inv_scale_sq.index_select(0, safe_ids).view(total_slots, 1, 1))
        return out_f32.to(x.dtype).view(num_tokens, top_k, hidden)

    # Grouped prefill path. The router uses -1 for padded slots.
    eids_flat = topk_ids.to(torch.int64).reshape(-1)
    # Group routes once. CUDA nonzero synchronizes for each expert because its
    # output length is data-dependent. Transfer just the per-expert counts.
    sorted_slots = torch.argsort(eids_flat)
    sorted_tokens = torch.div(sorted_slots, top_k, rounding_mode="floor")
    grouped_inputs = x.index_select(0, sorted_tokens)
    grouped_outputs = torch.empty_like(grouped_inputs)
    padding_count, *expert_counts = torch.bincount(
        eids_flat + 1, minlength=len(up_trellis) + 1
    ).tolist()
    grouped_outputs[:padding_count].zero_()
    offset = padding_count
    for eid, count in enumerate(expert_counts):
        if count == 0:
            continue
        x_e = grouped_inputs.narrow(0, offset, count)
        up = exl3_linear_forward(
            x_e, up_trellis[eid], up_suh[eid], up_svh[eid], mul1=mul1, mcg=mcg
        )
        act_f32 = F.relu(up.float()).square()
        down = exl3_linear_forward(
            act_f32,
            down_trellis[eid],
            down_suh[eid],
            down_svh[eid],
            mul1=mul1,
            mcg=mcg,
            dynamic_fp16_scale=True,
        )
        grouped_outputs.narrow(0, offset, count).copy_(down)
        offset += count
    out_flat = torch.empty_like(grouped_outputs)
    out_flat.index_copy_(0, sorted_slots, grouped_outputs)
    return out_flat.view(num_tokens, top_k, hidden)


def exl3_ergo_local_moe_forward(
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    up_trellis: Any,
    up_suh: Any,
    up_svh: Any,
    down_trellis: Any,
    down_suh: Any,
    down_svh: Any,
    expert_norm_scale: Any,
    *,
    eps: float = 1e-12,
    local_start: int = 0,
    expert_map: Any | None = None,
    up_ptrs: tuple[Any, Any, Any] | None = None,
    down_ptrs: tuple[Any, Any, Any] | None = None,
    mul1: bool = True,
    mcg: bool = False,
) -> Any:
    """Execute Ergo's 2-matrix ReLU^2 MoE + per-expert fp32 RMSNorm over local EP4 experts.

    Supports both:
    - Fast zero-sync `exl3_mgemm` decode path when `up_ptrs`/`down_ptrs` are provided
      and `num_tokens * top_k <= max_mgemm_slots` (default 128).
    - Grouped per-expert `exl3_linear_forward` path for large prefill batches (or
      when pointer tables are omitted).
    """
    import torch

    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return torch.empty_like(x)

    top_k = int(topk_ids.shape[1])
    local_count = len(up_trellis) if isinstance(up_trellis, (list, tuple)) else int(up_trellis.shape[0])

    max_mgemm_slots = int(os.environ.get("SPARK_ERGO_EXL3_MGEMM_MAX_SLOTS", "1024"))
    total_slots = num_tokens * top_k
    capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
    use_mgemm = (
        up_ptrs is not None
        and down_ptrs is not None
        and (capturing or (max_mgemm_slots > 0 and total_slots <= max_mgemm_slots))
    )

    if use_mgemm:
        return _exl3_ergo_moe_mgemm(
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            up_trellis=up_trellis,
            down_trellis=down_trellis,
            expert_norm_scale=expert_norm_scale,
            up_ptrs=up_ptrs,
            down_ptrs=down_ptrs,
            eps=eps,
            local_start=local_start,
            local_count=local_count,
            expert_map=expert_map,
            mul1=mul1,
            mcg=mcg,
        )

    return _exl3_ergo_moe_grouped(
        x=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        up_trellis=up_trellis,
        up_suh=up_suh,
        up_svh=up_svh,
        down_trellis=down_trellis,
        down_suh=down_suh,
        down_svh=down_svh,
        expert_norm_scale=expert_norm_scale,
        eps=eps,
        local_start=local_start,
        local_count=local_count,
        expert_map=expert_map,
        mul1=mul1,
        mcg=mcg,
    )


def _map_to_local_ids(
    topk_ids: Any,
    local_start: int,
    local_count: int,
    expert_map: Any | None,
) -> Any:
    import torch

    ids_i64 = topk_ids.to(torch.int64)
    if expert_map is not None:
        valid = ids_i64 >= 0
        safe_ids = ids_i64.clamp(min=0)
        mapped = expert_map.to(torch.int64)[safe_ids]
        return torch.where(valid, mapped, torch.full_like(mapped, -1))
    local_end = local_start + local_count
    in_range = (ids_i64 >= local_start) & (ids_i64 < local_end)
    return torch.where(in_range, ids_i64 - local_start, torch.full_like(ids_i64, -1))


def _exl3_ergo_moe_mgemm(
    *,
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    up_trellis: Any,
    down_trellis: Any,
    expert_norm_scale: Any,
    up_ptrs: tuple[Any, Any, Any],
    down_ptrs: tuple[Any, Any, Any],
    eps: float,
    local_start: int,
    local_count: int,
    expert_map: Any | None,
    mul1: bool,
    mcg: bool,
) -> Any:
    """Zero-CPU-sync decode MoE path using two `exl3_mgemm` launches + exact Ergo RMSNorm."""
    import torch

    num_tokens, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    total_slots = num_tokens * top_k
    device = x.device

    up_sample_shape = tuple(up_trellis[0].shape)
    down_sample_shape = tuple(down_trellis[0].shape)
    inter_size = up_sample_shape[1] * TILE
    k_up = bits_from_trellis_shape(up_sample_shape)
    k_down = bits_from_trellis_shape(down_sample_shape)

    local_ids = _map_to_local_ids(topk_ids, local_start, local_count, expert_map)
    local_ids_flat = local_ids.reshape(1, total_slots).contiguous()
    is_local = local_ids >= 0
    is_local_flat_mask = is_local.reshape(total_slots, 1, 1)

    # Input `x` to MoE up_proj is already RMS-normalized (|x| ~ O(1)).
    x_half = x.to(torch.half).contiguous()
    if num_tokens == 1:
        a_up = x_half.view(1, 1, hidden)
    else:
        a_up = x_half.unsqueeze(1).expand(num_tokens, top_k, hidden).reshape(total_slots, 1, hidden).contiguous()

    ext = get_exl3_ext()
    a_had_up = torch.empty((total_slots, 1, hidden), dtype=torch.half, device=device)
    c_up = torch.empty((total_slots, 1, inter_size), dtype=torch.half, device=device)
    ext.exl3_mgemm(
        a_up,
        up_ptrs[0],
        c_up,
        up_ptrs[1],
        a_had_up,
        up_ptrs[2],
        local_ids_flat,
        None,
        float(k_up),
        -1,
        mcg,
        mul1,
        -1,
        -1,
        0,
        1,
    )

    # Exact fp32 ReLU^2 + per-slot dynamic scaling before fp16 down_proj mgemm
    # so ReLU^2 activations > 65504 NEVER overflow fp16 into +inf/NaN!
    import torch.nn.functional as F

    c_up_f32 = torch.where(is_local_flat_mask, c_up.float(), 0.0)
    act_f32 = F.relu(c_up_f32).square()
    s_act = (act_f32.amax(dim=-1, keepdim=True) / 16.0).clamp(min=1.0)
    act = (act_f32 / s_act).to(torch.half).contiguous()

    a_had_down = torch.empty((total_slots, 1, inter_size), dtype=torch.half, device=device)
    c_down = torch.empty((total_slots, 1, hidden), dtype=torch.half, device=device)
    ext.exl3_mgemm(
        act,
        down_ptrs[0],
        c_down,
        down_ptrs[1],
        a_had_down,
        down_ptrs[2],
        local_ids_flat,
        None,
        float(k_down),
        -1,
        mcg,
        mul1,
        -1,
        -1,
        0,
        1,
    )

    # Exact Ergo per-expert fp32 RMSNorm + bf16 rounding + weighted sum, masking remote slots.
    safe_slots = local_ids.clamp(min=0)
    down_f32 = (c_down.float() * s_act).view(num_tokens, top_k, hidden)
    down_f32 = torch.where(is_local.unsqueeze(-1), down_f32, 0.0)
    scales = expert_norm_scale[safe_slots]
    normed = _ergo_expert_rmsnorm_bf16(down_f32, scales, eps)
    weights = topk_weights.float().masked_fill(~is_local, 0.0)
    out_fp32 = (normed * weights.unsqueeze(-1)).sum(dim=1)
    return out_fp32.to(x.dtype)


def _exl3_ergo_moe_grouped(
    *,
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    up_trellis: Any,
    up_suh: Any,
    up_svh: Any,
    down_trellis: Any,
    down_suh: Any,
    down_svh: Any,
    expert_norm_scale: Any,
    eps: float,
    local_start: int,
    local_count: int,
    expert_map: Any | None,
    mul1: bool,
    mcg: bool,
) -> Any:
    """Grouped per-expert MoE forward for prefill batches."""
    import torch

    num_tokens, hidden = x.shape
    out_fp32 = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x.device)

    local_ids = _map_to_local_ids(topk_ids, local_start, local_count, expert_map)
    local_mask = local_ids >= 0
    if not bool(local_mask.any()):
        return out_fp32.to(x.dtype)

    tok_idx, slot_idx = local_mask.nonzero(as_tuple=True)
    local_eids = local_ids[tok_idx, slot_idx]
    route_w = topk_weights[tok_idx, slot_idx].to(torch.float32)

    unique_experts = torch.unique(local_eids).tolist()
    for le in unique_experts:
        sel = local_eids == le
        t_ids = tok_idx[sel]
        w_e = route_w[sel].unsqueeze(-1)
        x_e = x.index_select(0, t_ids)

        import torch.nn.functional as F

        up = exl3_linear_forward(
            x_e, up_trellis[le], up_suh[le], up_svh[le], mul1=mul1, mcg=mcg
        )
        # Keep ReLU^2 in fp32 so exl3_linear_forward dynamically scales >65504 values cleanly.
        act_f32 = F.relu(up.float()).square()
        down = exl3_linear_forward(
            act_f32,
            down_trellis[le],
            down_suh[le],
            down_svh[le],
            mul1=mul1,
            mcg=mcg,
            dynamic_fp16_scale=True,
        )
        normed = _ergo_expert_rmsnorm_bf16(
            down.float(), expert_norm_scale[le].unsqueeze(0), eps
        )
        out_fp32.index_add_(0, t_ids, normed * w_e)

    return out_fp32.to(x.dtype)


def register_exl3_custom_ops() -> None:
    """Register EXL3 linear and MoE custom ops for torch.compile / CUDA graph capture."""
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    try:
        import torch
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return

    def _exl3_linear_impl(
        x,
        trellis,
        suh,
        svh,
        mul1,
        mcg,
        dynamic_fp16_scale,
        fp16_input_limit=16.0,
        output_scale=1.0,
    ):
        return exl3_linear_forward(
            x,
            trellis,
            suh,
            svh,
            mul1=mul1,
            mcg=mcg,
            dynamic_fp16_scale=dynamic_fp16_scale,
            fp16_input_limit=fp16_input_limit,
            output_scale=output_scale,
        )

    def _exl3_linear_fake(
        x,
        trellis,
        suh,
        svh,
        mul1,
        mcg,
        dynamic_fp16_scale,
        fp16_input_limit=16.0,
        output_scale=1.0,
    ):
        out_features = int(trellis.shape[1]) * TILE
        return torch.empty(x.shape[:-1] + (out_features,), dtype=x.dtype, device=x.device)

    _sig_ann = {
        "x": torch.Tensor,
        "trellis": torch.Tensor,
        "suh": torch.Tensor,
        "svh": torch.Tensor,
        "mul1": bool,
        "mcg": bool,
        "dynamic_fp16_scale": bool,
        "fp16_input_limit": float,
        "output_scale": float,
        "return": torch.Tensor,
    }
    _exl3_linear_impl.__annotations__ = dict(_sig_ann)
    _exl3_linear_fake.__annotations__ = dict(_sig_ann)

    direct_register_custom_op(
        op_name="spark_ergo_exl3_linear",
        op_func=_exl3_linear_impl,
        fake_impl=_exl3_linear_fake,
    )

    def _exl3_moe_impl(
        x,
        topk_ids,
        topk_weights,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        expert_norm_scale,
        expert_map,
        up_ptr_trellis,
        up_ptr_suh,
        up_ptr_svh,
        down_ptr_trellis,
        down_ptr_suh,
        down_ptr_svh,
        eps,
        mul1,
        mcg,
    ):
        emap = expert_map if expert_map.numel() > 0 else None
        return exl3_ergo_local_moe_forward(
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            up_trellis=up_trellis,
            up_suh=up_suh,
            up_svh=up_svh,
            down_trellis=down_trellis,
            down_suh=down_suh,
            down_svh=down_svh,
            expert_norm_scale=expert_norm_scale,
            eps=eps,
            expert_map=emap,
            up_ptrs=(up_ptr_trellis, up_ptr_suh, up_ptr_svh),
            down_ptrs=(down_ptr_trellis, down_ptr_suh, down_ptr_svh),
            mul1=mul1,
            mcg=mcg,
        )

    def _exl3_moe_fake(
        x,
        topk_ids,
        topk_weights,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        expert_norm_scale,
        expert_map,
        up_ptr_trellis,
        up_ptr_suh,
        up_ptr_svh,
        down_ptr_trellis,
        down_ptr_suh,
        down_ptr_svh,
        eps,
        mul1,
        mcg,
    ):
        return torch.empty_like(x)

    _moe_ann = {
        "x": torch.Tensor,
        "topk_ids": torch.Tensor,
        "topk_weights": torch.Tensor,
        "up_trellis": torch.Tensor,
        "up_suh": torch.Tensor,
        "up_svh": torch.Tensor,
        "down_trellis": torch.Tensor,
        "down_suh": torch.Tensor,
        "down_svh": torch.Tensor,
        "expert_norm_scale": torch.Tensor,
        "expert_map": torch.Tensor,
        "up_ptr_trellis": torch.Tensor,
        "up_ptr_suh": torch.Tensor,
        "up_ptr_svh": torch.Tensor,
        "down_ptr_trellis": torch.Tensor,
        "down_ptr_suh": torch.Tensor,
        "down_ptr_svh": torch.Tensor,
        "eps": float,
        "mul1": bool,
        "mcg": bool,
        "return": torch.Tensor,
    }
    _exl3_moe_impl.__annotations__ = dict(_moe_ann)
    _exl3_moe_fake.__annotations__ = dict(_moe_ann)

    direct_register_custom_op(
        op_name="spark_ergo_exl3_moe",
        op_func=_exl3_moe_impl,
        fake_impl=_exl3_moe_fake,
    )

    def _exl3_tp_moe_partial_impl(
        x,
        topk_ids,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        up_ptr_trellis,
        up_ptr_suh,
        up_ptr_svh,
        down_ptr_trellis,
        down_ptr_suh,
        down_ptr_svh,
        mul1,
        mcg,
        up_bits=None,
        down_bits=None,
        up_inv_scale_sq=None,
    ):
        return exl3_ergo_tp_moe_partial(
            x=x,
            topk_ids=topk_ids,
            up_trellis=up_trellis,
            up_suh=up_suh,
            up_svh=up_svh,
            down_trellis=down_trellis,
            down_suh=down_suh,
            down_svh=down_svh,
            up_ptrs=(up_ptr_trellis, up_ptr_suh, up_ptr_svh),
            down_ptrs=(down_ptr_trellis, down_ptr_suh, down_ptr_svh),
            mixedk_bits=(up_bits, down_bits) if up_bits is not None and down_bits is not None else None,
            up_inv_scale_sq=up_inv_scale_sq,
            mul1=mul1,
            mcg=mcg,
        )

    def _exl3_tp_moe_partial_fake(
        x,
        topk_ids,
        up_trellis,
        up_suh,
        up_svh,
        down_trellis,
        down_suh,
        down_svh,
        up_ptr_trellis,
        up_ptr_suh,
        up_ptr_svh,
        down_ptr_trellis,
        down_ptr_suh,
        down_ptr_svh,
        mul1,
        mcg,
        up_bits=None,
        down_bits=None,
        up_inv_scale_sq=None,
    ):
        return torch.empty(
            (x.shape[0], topk_ids.shape[1], x.shape[1]), dtype=x.dtype, device=x.device
        )

    _tp_moe_ann = {
        "x": torch.Tensor,
        "topk_ids": torch.Tensor,
        "up_trellis": torch.Tensor,
        "up_suh": torch.Tensor,
        "up_svh": torch.Tensor,
        "down_trellis": torch.Tensor,
        "down_suh": torch.Tensor,
        "down_svh": torch.Tensor,
        "up_ptr_trellis": torch.Tensor,
        "up_ptr_suh": torch.Tensor,
        "up_ptr_svh": torch.Tensor,
        "down_ptr_trellis": torch.Tensor,
        "down_ptr_suh": torch.Tensor,
        "down_ptr_svh": torch.Tensor,
        "mul1": bool,
        "mcg": bool,
        "up_bits": torch.Tensor | None,
        "down_bits": torch.Tensor | None,
        "up_inv_scale_sq": torch.Tensor | None,
        "return": torch.Tensor,
    }
    _exl3_tp_moe_partial_impl.__annotations__ = dict(_tp_moe_ann)
    _exl3_tp_moe_partial_fake.__annotations__ = dict(_tp_moe_ann)

    direct_register_custom_op(
        op_name="spark_ergo_exl3_tp_moe_partial",
        op_func=_exl3_tp_moe_partial_impl,
        fake_impl=_exl3_tp_moe_partial_fake,
    )
    _CUSTOM_OPS_REGISTERED = True


def exl3_linear_op(
    x: Any,
    trellis: Any,
    suh: Any,
    svh: Any,
    *,
    mul1: bool = True,
    mcg: bool = False,
    dynamic_fp16_scale: bool = False,
    fp16_input_limit: float = 16.0,
    output_scale: float = 1.0,
) -> Any:
    """Invoke EXL3 linear via registered custom op when available, else directly."""
    if _CUSTOM_OPS_REGISTERED:
        import torch

        return torch.ops.vllm.spark_ergo_exl3_linear(
            x,
            trellis,
            suh,
            svh,
            mul1,
            mcg,
            dynamic_fp16_scale,
            fp16_input_limit,
            output_scale,
        )
    return exl3_linear_forward(
        x,
        trellis,
        suh,
        svh,
        mul1=mul1,
        mcg=mcg,
        dynamic_fp16_scale=dynamic_fp16_scale,
        fp16_input_limit=fp16_input_limit,
        output_scale=output_scale,
    )


def exl3_ergo_local_moe_op(
    *,
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    up_trellis: Any,
    up_suh: Any,
    up_svh: Any,
    down_trellis: Any,
    down_suh: Any,
    down_svh: Any,
    expert_norm_scale: Any,
    eps: float = 1e-12,
    expert_map: Any | None = None,
    up_ptrs: tuple[Any, Any, Any],
    down_ptrs: tuple[Any, Any, Any],
    mul1: bool = True,
    mcg: bool = False,
) -> Any:
    """Invoke Ergo EXL3 local MoE via registered custom op when available, else directly."""
    if _CUSTOM_OPS_REGISTERED:
        import torch

        emap = (
            expert_map
            if expert_map is not None
            else torch.empty(0, dtype=torch.int64, device=x.device)
        )
        return torch.ops.vllm.spark_ergo_exl3_moe(
            x,
            topk_ids,
            topk_weights,
            up_trellis,
            up_suh,
            up_svh,
            down_trellis,
            down_suh,
            down_svh,
            expert_norm_scale,
            emap,
            up_ptrs[0],
            up_ptrs[1],
            up_ptrs[2],
            down_ptrs[0],
            down_ptrs[1],
            down_ptrs[2],
            float(eps),
            bool(mul1),
            bool(mcg),
        )
    return exl3_ergo_local_moe_forward(
        x=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        up_trellis=up_trellis,
        up_suh=up_suh,
        up_svh=up_svh,
        down_trellis=down_trellis,
        down_suh=down_suh,
        down_svh=down_svh,
        expert_norm_scale=expert_norm_scale,
        eps=eps,
        expert_map=expert_map,
        up_ptrs=up_ptrs,
        down_ptrs=down_ptrs,
        mul1=mul1,
        mcg=mcg,
    )


def exl3_ergo_tp_moe_partial_op(
    *,
    x: Any,
    topk_ids: Any,
    up_trellis: Any,
    up_suh: Any,
    up_svh: Any,
    down_trellis: Any,
    down_suh: Any,
    down_svh: Any,
    up_ptrs: tuple[Any, Any, Any],
    down_ptrs: tuple[Any, Any, Any],
    mixedk_bits: tuple[Any, Any] | None = None,
    up_inv_scale_sq: Any | None = None,
    mul1: bool = True,
    mcg: bool = False,
) -> Any:
    """Invoke TP4-sharded Ergo EXL3 MoE partial op via custom op when registered."""
    if _CUSTOM_OPS_REGISTERED:
        import torch

        return torch.ops.vllm.spark_ergo_exl3_tp_moe_partial(
            x,
            topk_ids,
            up_trellis,
            up_suh,
            up_svh,
            down_trellis,
            down_suh,
            down_svh,
            up_ptrs[0],
            up_ptrs[1],
            up_ptrs[2],
            down_ptrs[0],
            down_ptrs[1],
            down_ptrs[2],
            bool(mul1),
            bool(mcg),
            *(mixedk_bits if mixedk_bits is not None else (None, None)),
            up_inv_scale_sq,
        )
    return exl3_ergo_tp_moe_partial(
        x=x,
        topk_ids=topk_ids,
        up_trellis=up_trellis,
        up_suh=up_suh,
        up_svh=up_svh,
        down_trellis=down_trellis,
        down_suh=down_suh,
        down_svh=down_svh,
        up_ptrs=up_ptrs,
        down_ptrs=down_ptrs,
        mixedk_bits=mixedk_bits,
        up_inv_scale_sq=up_inv_scale_sq,
        mul1=mul1,
        mcg=mcg,
    )
