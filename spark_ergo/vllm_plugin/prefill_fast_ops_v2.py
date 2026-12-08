"""M19 Wave 3 prefill fast paths for Ergo on GB10 (opt-in; nothing here is wired into the model).

- `fused_residual_norm_fp8_v2`: v1 `fused_residual_norm_fp8` (same bits on BF16 / FP8B128 branches) that also reads
  FP8B128H (+ outlier side band) rows straight from the FP8 `wo` / MoE AllGather, and can emit the MoE up GEMM's
  shared-up_suh rotation of the next input (bit-identical to grouped_prefill_fp8_v2 `prep_rotate_shared_suh`).
- `fused_scaled_qk_norm_rope_kv_fp8` / `fused_scaled_relu2_fp8_quant`: the wqkv / shared_up consumers reading the raw
  unit-scale FP8 GEMM output and applying cutlass_scaled_mm's scales on load, so those GEMMs can run on cuBLASLt
  (`cublas_fp8_raw_gemm`) without a post-scaling pass.
- `moe_v2_rot_views`: the tp4_v2 workspace rows the MoE up GEMM reads, to pass as rot_fp8 / rot_scale.
- `wqkv_from_fp8`: upstream attention with wqkv fed from (q_fp8, x_scale), so the norm before it can skip the BF16
  next-input write.

Kernels: `csrc/fused_norm_quant_v2.cu` (includes v1), loaded from `$SPARK_ERGO_FUSED_NORM_QUANT_V2_LIB`,
`csrc/libfused_norm_quant_v2.so` or `/tmp/libfused_norm_quant_v2.so` (`scripts/bench_wave3_dense_norm.py` builds
that one). No host syncs, so everything is CUDA-graph capturable.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch

from spark_ergo.vllm_plugin.prefill_comm_v2 import FP8B128H, _Outliers, _outliers_struct, row_bytes, validate_outliers
from spark_ergo.vllm_plugin.prefill_fast_ops import (
    HEAD_DIM, HIDDEN_SIZES, _check, _f32_vec, _out, _ptr, _stream, b128_row_bytes,
)

LIB_NAME = "libfused_norm_quant_v2.so"
ENV_LIB = "SPARK_ERGO_FUSED_NORM_QUANT_V2_LIB"
BRANCH_BF16, BRANCH_FP8B128, BRANCH_FP8B128H = 0, 1, 2
RELU2_COLS = (2048, 4096, 8192)
# spark_ergo_grouped_prefill_fp8_tp4_v2 stage_mask bits. With the rotation done by the norm, run PREP | UP | DOWN.
MOE_STAGE_PREP, MOE_STAGE_ROT, MOE_STAGE_UP, MOE_STAGE_DOWN = 1, 2, 4, 8
MOE_STAGES_PREROTATED = MOE_STAGE_PREP | MOE_STAGE_UP | MOE_STAGE_DOWN


def lib_candidates() -> list[Path]:
    env = os.environ.get(ENV_LIB, "").strip()
    return [Path(p) for p in (env,) if p] + [
        Path(__file__).resolve().parents[1] / "csrc" / LIB_NAME,
        Path("/tmp") / LIB_NAME,
    ]


@lru_cache(maxsize=1)
def _lib():
    path = next((p for p in lib_candidates() if p.is_file()), None)
    if path is None:
        raise RuntimeError(f"prefill_fast_ops_v2 needs a build of csrc/fused_norm_quant_v2.cu at one of "
                           f"{[str(p) for p in lib_candidates()]}")
    lib = ctypes.CDLL(str(path))
    ptr, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
    signatures = {
        "spark_ergo_fused_residual_norm_fp8_v2": [ptr, i32, i64, _Outliers] + [ptr] * 12 + [i32, i32, f32, ptr],
        "spark_ergo_fused_scaled_qk_norm_rope_kv_fp8": (
            [ptr, i32, i64] + [ptr] * 11 + [i32, i64, i64, i64, i32, ptr, ptr] + [i32] * 5 + [f32, ptr]
        ),
        "spark_ergo_fused_scaled_relu2_fp8_quant": [ptr, i32, i64] + [ptr] * 4 + [i32, i32, ptr],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_char_p
    return lib


def _branch_format(branch, m: int, h: int, outliers: tuple[int, ...]) -> tuple[int, int]:
    """(format, row stride in bytes) of a BF16 [M, H] branch or packed uint8 rows, told apart by the row width:
    FP8B128 H + H/32 bytes, FP8B128H H + H/64 (+ 32 with an outlier side band)."""
    if branch.dtype == torch.bfloat16:
        fmt, width, stride = BRANCH_BF16, h, 2 * h
    elif branch.dtype == torch.uint8 and branch.dim() == 2:
        widths = {b128_row_bytes(h): BRANCH_FP8B128, row_bytes(FP8B128H, h, len(outliers)): BRANCH_FP8B128H}
        width = int(branch.shape[1])
        if width not in widths:
            raise ValueError(f"packed branch rows must be {sorted(widths)} bytes for hidden {h} and "
                             f"{len(outliers)} outliers, got {width}")
        fmt, stride = widths[width], width
    else:
        raise ValueError(f"branch must be BF16 [M, H] or uint8 packed rows, got {branch.dtype} {tuple(branch.shape)}")
    if outliers and fmt != BRANCH_FP8B128H:
        raise ValueError("the outlier side band only rides on fp8b128h rows")
    if tuple(branch.shape) != (m, width) or not branch.is_contiguous() or not branch.is_cuda:
        raise ValueError(f"branch must be contiguous CUDA {(m, width)}, got {tuple(branch.shape)}")
    return fmt, stride


def fused_residual_norm_fp8_v2(
    branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps: float,
    *, outliers=(), up_suh=None,
    residual_out=None, next_bf16=None, next_fp8=None, next_scale=None, rot_fp8=None, rot_scale=None,
    want_bf16: bool = True, want_fp8: bool = True,
):
    """Ergo `residual_norm` + per-token FP8 next input (v1), from BF16, FP8B128 or FP8B128H branch rows, plus the
    optional MoE up rotation.

    branch: BF16 [M, H], or contiguous uint8 packed rows: FP8B128 (v1 MoE pack) or FP8B128H with `outliers` the
    side-band channels it was packed with (prefill_comm_v2 `row_bytes(FP8B128H, H, len(outliers))` bytes per row).
    Packed rows are decoded as `prefill_comm_v2.unpack_bf16` would, so the result equals running on its BF16 output.
    up_suh: half [H] (the layer's shared up_suh, `up_ptrs[1]` row 0): also write rot_fp8 uint8 [M, H] (K-permuted
    E4M3) and rot_scale FP32 [M], e.g. into `moe_v2_rot_views(...)`. want_bf16=False skips the BF16 next input.

    Returns (residual_out FP32 [M, H], next_bf16 | None, next_fp8 E4M3 [M, H] | None, next_scale FP32 [M, 1] | None,
    rot_fp8 | None, rot_scale | None).
    """
    if residual.dim() != 2 or residual.dtype != torch.float32 or not residual.is_cuda or not residual.is_contiguous():
        raise ValueError(f"residual must be contiguous 2D FP32 CUDA, got {residual.dtype} {tuple(residual.shape)}")
    m, h = residual.shape
    if h not in HIDDEN_SIZES:
        raise ValueError(f"hidden {h} not in {HIDDEN_SIZES}")
    outliers = validate_outliers(outliers, h)
    fmt, stride = _branch_format(branch, m, h, outliers)
    rot = up_suh is not None
    if not rot and (rot_fp8 is not None or rot_scale is not None):
        raise ValueError("rot_fp8 / rot_scale need up_suh")
    if rot and (up_suh.dtype != torch.float16 or up_suh.numel() != h or not up_suh.is_contiguous()):
        raise ValueError(f"up_suh must be contiguous float16 [{h}], got {up_suh.dtype} {tuple(up_suh.shape)}")
    post_weight, branch_coef, residual_coef, next_weight = (
        _f32_vec(t, h, n) for t, n in ((post_weight, "post_weight"), (branch_coef, "branch_coef"),
                                       (residual_coef, "residual_coef"), (next_weight, "next_weight"))
    )
    want_bf16 = want_bf16 or next_bf16 is not None
    want_fp8 = want_fp8 or next_fp8 is not None
    if not (want_bf16 or want_fp8 or rot):
        raise ValueError("request at least one of the BF16 / FP8 next inputs or the rotation")
    dev = residual.device
    residual_out = _out(residual_out, (m, h), torch.float32, dev, "residual_out")
    next_bf16 = _out(next_bf16, (m, h), torch.bfloat16, dev, "next_bf16") if want_bf16 else None
    next_fp8 = _out(next_fp8, (m, h), torch.float8_e4m3fn, dev, "next_fp8") if want_fp8 else None
    next_scale = _out(next_scale, (m, 1), torch.float32, dev, "next_scale") if want_fp8 else None
    rot_fp8 = _out(rot_fp8, (m, h), torch.uint8, dev, "rot_fp8") if rot else None
    rot_scale = _out(rot_scale, (m,), torch.float32, dev, "rot_scale") if rot else None
    if m:
        with torch.cuda.device(dev):
            _check(_lib().spark_ergo_fused_residual_norm_fp8_v2(
                _ptr(branch), fmt, stride, _outliers_struct(outliers),
                _ptr(post_weight), _ptr(branch_coef), _ptr(residual_coef), _ptr(residual), _ptr(next_weight),
                _ptr(up_suh), _ptr(residual_out), _ptr(next_bf16), _ptr(next_fp8),
                _ptr(next_scale), _ptr(rot_fp8), _ptr(rot_scale), m, h, float(eps), _stream(dev),
            ))
    return residual_out, next_bf16, next_fp8, next_scale, rot_fp8, rot_scale


@lru_cache(maxsize=None)
def _unit_scale(device):
    return torch.ones((1,), device=device, dtype=torch.float32)


def cublas_fp8_raw_gemm(q_x, w_t, out=None, out_dtype=torch.bfloat16, backend: str = "flashinfer"):
    """Raw `q_x @ w_t` on cuBLASLt with unit scales (FP32 accumulate): q_x E4M3 [M, K] row-major, w_t E4M3 [K, N]
    column-major (`layer.weight`). "flashinfer": `flashinfer.gemm.bmm_fp8(..., backend="cublas")`, BF16 / FP16 out;
    "torch": `torch._scaled_mm`, also FP32 out. The consumer applies x_scale / w_scale (fused_scaled_*)."""
    m, n = q_x.shape[0], w_t.shape[1]
    out = _out(out, (m, n), out_dtype, q_x.device, "out")
    one = _unit_scale(q_x.device)
    if backend == "flashinfer":
        if out_dtype == torch.float32:
            raise ValueError("bmm_fp8 writes BF16 / FP16; use backend='torch' for an FP32 raw output")
        import flashinfer

        flashinfer.gemm.bmm_fp8(q_x.unsqueeze(0), w_t.unsqueeze(0), one, one, out_dtype, out=out.unsqueeze(0),
                                backend="cublas")
    elif backend == "torch":
        torch._scaled_mm(q_x, w_t, scale_a=one, scale_b=one, out_dtype=out_dtype, out=out)
    else:
        raise ValueError(f"unknown raw GEMM backend {backend!r}")
    return out


def _raw_operand(raw, m: int, n: int, name: str):
    if raw.dim() != 2 or not raw.is_cuda or raw.dtype not in (torch.bfloat16, torch.float32) or raw.stride(1) != 1 \
            or tuple(raw.shape) != (m, n):
        raise ValueError(f"{name} must be BF16 / FP32 CUDA [{m}, {n}] with unit column stride, "
                         f"got {raw.dtype} {tuple(raw.shape)}")
    return int(raw.dtype == torch.float32)


def _row_scale(x_scale, m: int):
    if x_scale.numel() != m or x_scale.dtype != torch.float32 or not x_scale.is_contiguous():
        raise ValueError(f"x_scale must be contiguous FP32 with {m} values (per-token scale)")
    return x_scale


def fused_scaled_qk_norm_rope_kv_fp8(
    raw, x_scale, w_scale, q_weight, k_weight, eps: float, q_size: int, kv_size: int,
    key_cache, value_cache, slot_mapping, k_scale, v_scale,
    *, positions=None, cos_sin_cache=None, q_scale=None, q_out=None, kv_mul_inverse: bool = False,
):
    """`prefill_fast_ops.fused_qk_norm_rope_kv_fp8` on the raw unit-scale wqkv GEMM output.

    raw: BF16 / FP32 [M, q_size + 2 * kv_size] (`cublas_fp8_raw_gemm(q_x, layer.weight)`), x_scale FP32 [M] / [M, 1]
    (q_x's per-token scale), w_scale [q_size + 2 * kv_size] (`layer.weight_scale`). Every q / k / v value is taken as
    bf16(x_scale * (w_scale * raw)), the BF16 cutlass_scaled_mm writes, then the v1 math runs (x_scale is applied, not
    cancelled: the norm's eps and the BF16 rounding make the cancellation inexact, and the multiply is free).
    The other arguments and the return value are as in the v1 function.
    """
    if q_size <= 0 or kv_size <= 0 or q_size % HEAD_DIM or kv_size % HEAD_DIM:
        raise ValueError(f"q_size {q_size} / kv_size {kv_size} must be positive multiples of {HEAD_DIM}")
    n = q_size + 2 * kv_size
    m = raw.shape[0]
    is_f32 = _raw_operand(raw, m, n, "raw")
    x_scale = _row_scale(x_scale, m)
    w_scale = _f32_vec(w_scale, n, "w_scale")
    nq, nkv = q_size // HEAD_DIM, kv_size // HEAD_DIM
    if cos_sin_cache is not None:
        if positions is None or positions.dim() != 1 or positions.shape[0] < m:
            raise ValueError("RoPE needs positions [>= M]")
        if (cos_sin_cache.dim() != 2 or cos_sin_cache.shape[1] != HEAD_DIM
                or cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous()):
            raise ValueError(f"cos_sin_cache must be contiguous FP32 [max_pos, {HEAD_DIM}]")
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            positions = positions.long().contiguous()
    if (key_cache.dim() != 4 or key_cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or value_cache.dtype != key_cache.dtype or tuple(key_cache.shape[2:]) != (nkv, HEAD_DIM)
            or tuple(value_cache.shape) != tuple(key_cache.shape) or key_cache.stride() != value_cache.stride()
            or key_cache.stride(3) != 1):
        raise ValueError(f"key/value caches must be FP8 [blocks, block_size, {nkv}, {HEAD_DIM}] with equal strides")
    if slot_mapping.dim() != 1:
        raise ValueError("slot_mapping must be 1D")
    if slot_mapping.dtype != torch.int64 or not slot_mapping.is_contiguous():
        slot_mapping = slot_mapping.long().contiguous()
    for t, name in ((k_scale, "k_scale"), (v_scale, "v_scale"), (q_scale, "q_scale")):
        if t is not None and (t.numel() != 1 or t.dtype != torch.float32):
            raise ValueError(f"{name} must be one FP32 element")
    q_weight, k_weight = _f32_vec(q_weight, HEAD_DIM, "q_weight"), _f32_vec(k_weight, HEAD_DIM, "k_weight")
    q_out = _out(q_out, (m, q_size), torch.bfloat16 if q_scale is None else torch.float8_e4m3fn, raw.device, "q_out")
    if m:
        with torch.cuda.device(raw.device):
            _check(_lib().spark_ergo_fused_scaled_qk_norm_rope_kv_fp8(
                _ptr(raw), is_f32, raw.stride(0), _ptr(x_scale), _ptr(w_scale), _ptr(q_weight), _ptr(k_weight),
                _ptr(positions) if cos_sin_cache is not None else None, _ptr(cos_sin_cache),
                _ptr(q_out), _ptr(q_scale), _ptr(key_cache), _ptr(value_cache), _ptr(slot_mapping),
                min(slot_mapping.shape[0], m), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                key_cache.shape[1], _ptr(k_scale), _ptr(v_scale), int(bool(kv_mul_inverse)),
                m, nq, nkv, HEAD_DIM, float(eps), _stream(raw.device),
            ))
    return q_out


def fused_scaled_relu2_fp8_quant(raw, x_scale, w_scale, q_out=None, q_scale=None):
    """`fused_prefill_ops.relu2_per_token_fp8_quant` on the raw unit-scale shared_up GEMM output: raw BF16 / FP32
    [M, K] (K in RELU2_COLS), x_scale FP32 [M] / [M, 1], w_scale [K]. y = bf16(x_scale * (w_scale * raw)), then
    ReLU^2 + dynamic per-token E4M3. Returns (q E4M3 [M, K], scale FP32 [M, 1]) for the shared_down GEMM."""
    m, k = raw.shape[0], raw.shape[-1]
    if k not in RELU2_COLS:
        raise ValueError(f"cols {k} not in {RELU2_COLS}")
    is_f32 = _raw_operand(raw, m, k, "raw")
    x_scale = _row_scale(x_scale, m)
    w_scale = _f32_vec(w_scale, k, "w_scale")
    q_out = _out(q_out, (m, k), torch.float8_e4m3fn, raw.device, "q_out")
    q_scale = _out(q_scale, (m, 1), torch.float32, raw.device, "q_scale")
    if m:
        with torch.cuda.device(raw.device):
            _check(_lib().spark_ergo_fused_scaled_relu2_fp8_quant(
                _ptr(raw), is_f32, raw.stride(0), _ptr(x_scale), _ptr(w_scale), _ptr(q_out), _ptr(q_scale),
                m, k, _stream(raw.device),
            ))
    return q_out, q_scale


def moe_v2_rot_views(rows: int, top_k: int, up_ptrs, hidden: int, inter: int, device):
    """(rot_fp8 uint8 [rows, hidden], rot_scale FP32 [rows]): the rows of grouped_prefill's "moe_v2_ws" workspace that
    `spark_ergo_grouped_prefill_fp8_tp4_v2` reads as its rotated up-GEMM A operand, for the shapes and env
    (SPARK_ERGO_MOE_V2_FLAGS / SPARK_ERGO_MOE_V2_MAX_ROWS) `grouped_prefill_fp8_tp4_pack` uses. None when that call
    would not take the shared-up_suh path. Fill them with `fused_residual_norm_fp8_v2(..., up_suh=, rot_fp8=,
    rot_scale=)` on the same stream right before the MoE call, which must then run MOE_STAGES_PREROTATED."""
    from spark_ergo.vllm_plugin import grouped_prefill as gp

    experts = int(up_ptrs[0].numel())
    flags = int(os.environ.get("SPARK_ERGO_MOE_V2_FLAGS", "7") or 7)
    max_rows = int(os.environ.get("SPARK_ERGO_MOE_V2_MAX_ROWS", "128") or 128)
    if not flags & 1 or not gp._is_shared_up_suh(up_ptrs[1], experts, hidden, device):
        return None
    lib = gp._load_grouped_prefill_fp8_v2_lib()
    offsets_fn = lib.spark_ergo_grouped_prefill_fp8_v2_workspace_offsets
    offsets_fn.argtypes = [ctypes.c_int] * 7 + [ctypes.POINTER(ctypes.c_int64)]
    offsets_fn.restype = None
    off = (ctypes.c_int64 * 11)()
    offsets_fn(rows, top_k, experts, hidden, inter, max_rows, 1, off)
    nbytes = int(lib.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes(rows, top_k, experts, hidden, inter, max_rows, 1))
    ws = gp._workspace("moe_v2_ws", (nbytes,), torch.uint8, device)
    return ws[off[7]:off[7] + rows * hidden].view(rows, hidden), ws[off[8]:off[8] + rows * 4].view(torch.float32)


@contextlib.contextmanager
def wqkv_from_fp8(attention, placeholder, q_fp8, x_scale, gemm=None):
    """Inside the block, `attention.wqkv(x)` returns `gemm(wqkv, q_fp8, x_scale)` (default
    `prefill_fast_ops.dense_fp8_gemm`) without reading x, provided x is `placeholder` (same storage, same rows); any
    other input raises. Pass an unwritten BF16 `placeholder` as the block's attention input after a
    `fused_residual_norm_fp8_v2(..., want_bf16=False)`, so upstream Attention.forward runs unchanged with no BF16
    next input. A consumer that would read the unwritten BF16 fails loudly instead of reading garbage."""
    if gemm is None:
        from spark_ergo.vllm_plugin.prefill_fast_ops import dense_fp8_gemm as gemm
    wqkv = attention.wqkv
    key = (placeholder.data_ptr(), placeholder.numel())

    def forward(x):
        if (x.data_ptr(), x.numel()) != key:
            raise RuntimeError("wqkv_from_fp8: wqkv got a tensor other than the placeholder, whose BF16 values were "
                               "never written")
        y = gemm(wqkv, q_fp8, x_scale)
        return (y, None) if getattr(wqkv, "return_bias", True) else y

    prev = wqkv.__dict__.get("forward")
    wqkv.forward = forward
    try:
        yield
    finally:
        if prev is None:
            del wqkv.forward
        else:
            wqkv.forward = prev
