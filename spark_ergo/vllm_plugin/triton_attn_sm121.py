"""SM121 (NVIDIA GB10) FP8-Q & tiled unified Triton attention patch for vLLM.

Stock vLLM `triton_unified_attention` uses `BLOCK_M=16` (`BLOCK_Q=2` at GQA 8),
`TILE_SIZE=32/16`, `BF16` queries, and 16 Split-K segments on `sm_121a`. On GB10:
- 70K global prefill (`4K@74K`, 16 layers) improves 3.27x (`1,734.6 -> 529.9 ms`,
  cos=0.999645) with dynamic per-tensor FP8 Q + `BLOCK_M=64, TILE_SIZE=64, W=4, S=2`.
- 70K `T=6` spec-decode verification improves 2.33x (`6.52 -> 2.80 ms`,
  cos=0.999620) by tiling all 6..8 verifier rows in one `BLOCK_Q=8` KV walk with
  32 Split-K segments (`TILE_SIZE=64`).

BF16/FP16 KV caches (DSpark draft layers) take the same tiling with BF16/FP16 Q
and `KV_QUANT_MODE=NONE`; `SPARK_ERGO_SM121_TRITON_BF16_KV=0` sends them back to
stock vLLM.

Enabled when `SPARK_ERGO_SM121_TRITON_ATTN=1`.
"""

from __future__ import annotations

import os
from typing import Any

_PATCHED = False
_UNIT_SCALES: dict[Any, Any] = {}


def _unit_fp32_scale(device: Any) -> Any:
    import torch

    key = str(device)
    buf = _UNIT_SCALES.get(key)
    if buf is None:
        buf = torch.ones((), dtype=torch.float32, device=device)
        _UNIT_SCALES[key] = buf
    return buf


def sm121_triton_attn_enabled() -> bool:
    return os.environ.get("SPARK_ERGO_SM121_TRITON_ATTN", "0") == "1"


def sm121_attn_segments() -> int:
    """Split-K segments for single/dual-sequence decode (`SPARK_ERGO_SM121_ATTN_SEGMENTS`, default 32).

    Must be a power of two: vLLM's `reduce_segments` walks segments with
    `tl.arange(0, NUM_SEGMENTS_PER_SEQ)` and both kernels stride the scratch by it, so 24
    (2 KV heads x 24 = 48 CTAs, one wave on GB10's 48 SMs) needs a vLLM kernel change
    (pad the arange to 32 with a `seg < num_segments` mask). Values at or below vLLM's own
    SM121 default (16) leave vLLM's choice untouched.
    """
    raw = os.environ.get("SPARK_ERGO_SM121_ATTN_SEGMENTS", "32")
    segs = int(raw)
    if segs < 1 or segs & (segs - 1):
        raise ValueError(f"SPARK_ERGO_SM121_ATTN_SEGMENTS={raw!r} must be a power of two")
    return segs


def _sm121_fast_unified_attention(orig_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Wrapper around `vllm.v1.attention.ops.triton_unified_attention.unified_attention`."""
    if not sm121_triton_attn_enabled():
        return orig_fn(*args, **kwargs)

    import torch
    import triton
    from vllm.platforms import current_platform
    from vllm.v1.attention.ops import triton_unified_attention as tua

    # Bind positional/keyword arguments cleanly via kwargs fallback.
    q = kwargs.get("q") if "q" in kwargs else (args[0] if len(args) > 0 else None)
    k = kwargs.get("k") if "k" in kwargs else (args[1] if len(args) > 1 else None)
    v = kwargs.get("v") if "v" in kwargs else (args[2] if len(args) > 2 else None)
    out = kwargs.get("out") if "out" in kwargs else (args[3] if len(args) > 3 else None)
    if (
        q is None
        or k is None
        or v is None
        or out is None
        or not q.is_cuda
        or torch.cuda.get_device_capability(q.device) != (12, 1)
    ):
        return orig_fn(*args, **kwargs)

    fp8_dtype = current_platform.fp8_dtype()
    kv_quant_mode = kwargs.get("kv_quant_mode")
    # Resolve default FP8 per-tensor mode when caller omitted kv_quant_mode.
    k_is_fp8 = k.dtype == fp8_dtype
    if k_is_fp8:
        if kv_quant_mode is not None and kv_quant_mode != tua.KVQuantMode.FP8_PER_TENSOR:
            return orig_fn(*args, **kwargs)
        launch_kv_mode = tua.KVQuantMode.FP8_PER_TENSOR
    elif (
        os.environ.get("SPARK_ERGO_SM121_TRITON_BF16_KV", "1") == "1"
        and k.dtype in (torch.bfloat16, torch.float16)
        and v.dtype == k.dtype
        and q.dtype == k.dtype
        and (kv_quant_mode is None or kv_quant_mode == tua.KVQuantMode.NONE)
    ):
        # Unquantized KV: no scales are read (KV_QUANT_MODE=NONE skips both the
        # per-tensor dequant and the FP8-Q descale fold), Q stays BF16/FP16.
        launch_kv_mode = tua.KVQuantMode.NONE
    else:
        return orig_fn(*args, **kwargs)

    num_query_heads = int(q.shape[1])
    num_kv_heads = int(k.shape[2])
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_size = int(q.shape[2])
    block_size = int(k.shape[1])
    causal = kwargs.get("causal", True)
    max_seqlen_q_raw = int(kwargs["max_seqlen_q"])
    max_3d_q = getattr(tua, "MAX_3D_QUERY_LEN", 8)
    allow_noncausal_draft = (
        not causal
        and not isinstance(causal, torch.Tensor)
        and not k_is_fp8
        and max_seqlen_q_raw <= max_3d_q
        and os.environ.get("SPARK_ERGO_SM121_TRITON_NONCAUSAL", "0") == "1"
    )

    # Only handle Ergo/DSpark-shaped GQA=8, D=128 causal attention (plus opt-in
    # non-causal BF16/FP16 DSpark draft attention when SPARK_ERGO_SM121_TRITON_NONCAUSAL=1).
    # The non-TD tile loop gathers the block table per KV slot
    # (`seq_offset // BLOCK_SIZE`, `seq_offset % BLOCK_SIZE`), so TILE_SIZE=64
    # is exact for any BLOCK_SIZE; only `USE_TD` needs BLOCK_SIZE % TILE_SIZE == 0.
    # FP8 keeps its measured block_size>=64 gate.
    if (
        head_size != 128
        or num_queries_per_kv != 8
        or (k_is_fp8 and block_size < 64)
        or kwargs.get("output_scale") is not None
        or kwargs.get("alibi_slopes") is not None
        or kwargs.get("qq_bias") is not None
        or kwargs.get("mm_prefix_range") is not None
        or kwargs.get("rswa_prefix_lens") is not None
        or kwargs.get("per_seq_causal") is not None
        or kwargs.get("chunk_lookback", -1) >= 0
        or kwargs.get("is_batch_invariant", False)
        or isinstance(causal, torch.Tensor)
        or (not causal and not allow_noncausal_draft)
        or (k_is_fp8 and (kwargs.get("k_descale") is None or kwargs.get("v_descale") is None))
    ):
        return orig_fn(*args, **kwargs)

    cu_seqlens_q = kwargs["cu_seqlens_q"]
    max_seqlen_q = int(kwargs["max_seqlen_q"])
    seqused_k = kwargs["seqused_k"]
    softmax_scale = kwargs["softmax_scale"]
    window_size = kwargs.get("window_size", (-1, -1))
    block_table = kwargs["block_table"]
    softcap = float(kwargs.get("softcap", 0.0) or 0.0)
    # BF16/FP16 KV ignores the (always-present) layer k/v scales.
    k_descale = kwargs["k_descale"] if k_is_fp8 else None
    v_descale = kwargs["v_descale"] if k_is_fp8 else None
    sinks = kwargs.get("sinks")
    seq_threshold_3D = kwargs.get("seq_threshold_3D")
    num_par_softmax_segments = kwargs.get("num_par_softmax_segments")
    softmax_segm_output = kwargs.get("softmax_segm_output")
    softmax_segm_max = kwargs.get("softmax_segm_max")
    softmax_segm_expsum = kwargs.get("softmax_segm_expsum")

    num_seqs = int(seqused_k.shape[0])
    sliding_window_val = 1 + int(window_size[0]) if window_size[0] >= 0 else 0

    # Batch-invariant unit-scale FP8 Q conversion (CUDAGraph-safe, zero host sync,
    # zero cross-token amax coupling so greedy verification stays deterministic).
    # E4M3 normal range [2^-6, 448] directly covers QK-RMSNorm queries without rescaling.
    # BF16/FP16 KV keeps Q unquantized (the kernel casts K/V tiles to Q's dtype).
    use_fp8_q = os.environ.get("SPARK_ERGO_SM121_TRITON_FP8_Q", "1") == "1"
    if k_is_fp8 and use_fp8_q and q.dtype != fp8_dtype:
        q_descale = _unit_fp32_scale(q.device)
        q_in = q.to(fp8_dtype)
    elif q.dtype == fp8_dtype:
        q_in = q
        q_descale = kwargs.get("q_descale")
    else:
        q_in = q
        q_descale = None

    # Use BLOCK_M=64 (BLOCK_Q=8) for both prefill and multi-query spec-verify
    # (T=2..8 fits in 1 single KV pass instead of 3), and BLOCK_M=16 for T=1.
    # Optional M19 prefill tuning: BLOCK_M=128 on local SW<=1024 layers (1.05-1.16x on GB10)
    # and TILE_SIZE=128 on global layers (1.03-1.09x on 16K-38K context).
    block_m = 64 if max_seqlen_q > 1 else 16
    if max_seqlen_q >= 256 and 0 < sliding_window_val <= 1024:
        local_bm = int(os.environ.get("SPARK_ERGO_SM121_TRITON_LOCAL_BM", "64") or 64)
        if local_bm in (64, 128):
            block_m = local_bm
    block_q = block_m // num_queries_per_kv
    if (
        num_seqs == 1
        and max_seqlen_q <= max_3d_q
        and os.environ.get("SPARK_ERGO_SM121_TRITON_NONCAUSAL", "0") == "1"
    ):
        total_num_q_blocks = triton.cdiv(int(q_in.shape[0]), block_q)
    else:
        total_num_q_blocks = int(q_in.shape[0]) // block_q + num_seqs

    use_3d = not (
        seq_threshold_3D is None
        or num_par_softmax_segments is None
        or softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
        or (max_seqlen_q > 1 and max_seqlen_q > max_3d_q)
        or num_seqs * triton.cdiv(max_seqlen_q, block_q) > int(seq_threshold_3D)
    )
    if use_3d and softmax_segm_max.shape[0] < q_in.shape[0]:
        use_3d = False
    # Short sliding windows (<= 1024, e.g. Ergo's 48 local SW=512 layers = 8-9 tiles)
    # run faster in 2D mode during multi-query spec-verify (T=2..8): without WINDOW_SEGMENTS,
    # 3D split-K spreads 0..seq_len across 32 segments so 31 segments do no work and all 9
    # window tiles land on 1 segment anyway, plus a wasted reduce_segments launch per layer.
    if (
        use_3d
        and max_seqlen_q > 1
        and 0 < sliding_window_val <= 1024
        and os.environ.get("SPARK_ERGO_SM121_TRITON_SW_2D", "1") == "1"
    ):
        use_3d = False

    tile_size = 64
    if not use_3d and max_seqlen_q >= 256 and sliding_window_val == 0:
        global_tile = int(os.environ.get("SPARK_ERGO_SM121_TRITON_GLOBAL_TILE", "64") or 64)
        if global_tile in (64, 128):
            tile_size = global_tile
    num_segments = int(num_par_softmax_segments) if use_3d else 1
    # WINDOW_SEGMENTS stays decode-only (T=1), same as upstream. With it,
    # `split_k_segment_layout` lays the segments over tiles from
    #   base_tile = max(seq_len - SLIDING_WINDOW, 0) // TILE_SIZE
    # which is exact for one query at seq_len - 1 (first key seq_len - SW).
    # For T = cur_query_len > 1, row i sits at seq_len - T + i and its first
    # key is (seq_len - SW) - (T - 1 - i). No segment visits tiles below
    # base_tile, so row i silently drops (T - 1 - i) - ((seq_len - SW) % TILE)
    # keys whenever that is positive. With SW in {512, 32768} (multiples of
    # 64) that is every seq_len with seq_len % 64 < T - 1:
    #   seq_len=70388, SW=512, T=8: (70388-512) % 64 = 52 >= 7 -> exact.
    #   seq_len=70400, SW=512, T=8: base key 69888, row 0 needs 69881 ->
    #   keys 69881..69887 (7 keys) dropped for row 0, 6 for row 1, ...
    # Exact T>1 window split needs base_tile computed from
    # seq_len - SW - (MAX_Q - 1) in both kernel_unified_attention and
    # reduce_segments (a vLLM kernel change; SLIDING_WINDOW cannot be inflated
    # here because the same constexpr drives the per-key mask). Until then T>1
    # sliding layers use the exact whole-sequence split.
    window_segments = (
        use_3d
        and sliding_window_val > 0
        and (
            max_seqlen_q == 1
            or (
                allow_noncausal_draft
                and os.environ.get("SPARK_ERGO_SM121_TRITON_NONCAUSAL_WS", "1") == "1"
            )
        )
    )

    grid: tuple[int, ...] = (
        (total_num_q_blocks, num_kv_heads, num_segments)
        if use_3d
        else (total_num_q_blocks, num_kv_heads)
    )

    tua.kernel_unified_attention[grid](
        output_ptr=out,
        segm_output_ptr=softmax_segm_output if use_3d else None,
        segm_max_ptr=softmax_segm_max if use_3d else None,
        segm_expsum_ptr=softmax_segm_expsum if use_3d else None,
        query_ptr=q_in,
        key_cache_ptr=k,
        value_cache_ptr=v,
        sink_ptr=sinks,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        alibi_slopes_ptr=None,
        qq_bias_ptr=None,
        k_scale_cache_ptr=None,
        v_scale_cache_ptr=None,
        scale=softmax_scale,
        q_scale=q_descale,
        k_scale=k_descale,
        v_scale=v_descale,
        out_scale=1.0,
        softcap=softcap,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q_in.stride(0),
        query_stride_1=q_in.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        qq_bias_stride_0=0,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=128,
        USE_ALIBI_SLOPES=False,
        USE_ALIBI_SQRT=False,
        USE_QQ_BIAS=False,
        USE_SOFTCAP=(softcap > 0.0),
        USE_SINKS=(sinks is not None),
        SLIDING_WINDOW=sliding_window_val,
        USE_CAUSAL=bool(causal),
        USE_PER_SEQ_CAUSAL=False,
        per_seq_causal_ptr=None,
        USE_MM_PREFIX=False,
        MAX_MM_RANGES=0,
        mm_prefix_range_ptr=None,
        rswa_prefix_lens_ptr=seqused_k,
        R_SWA_WINDOW=0,
        USE_R_SWA=False,
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2),
        stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2),
        stride_v_cache_3=v.stride(3),
        stride_ks_blk=None,
        stride_ks_slot=None,
        stride_ks_head=None,
        stride_vs_blk=None,
        stride_vs_slot=None,
        stride_vs_head=None,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=block_q,
        num_seqs=num_seqs,
        BLOCK_M=block_m,
        NUM_SEGMENTS_PER_SEQ=num_segments,
        USE_FP8=False,
        IS_3D=use_3d,
        KV_QUANT_MODE=launch_kv_mode,
        Q_IS_FP8=(q_in.dtype == fp8_dtype),
        CHUNK_LOOKBACK=-1,
        CHUNK_SIZE=-1,
        USE_TD=False,
        USE_TD_QO=False,
        MM_PREFIX_CLAMP_SW=False,
        WINDOW_SEGMENTS=window_segments,
        num_warps=4,
        num_stages=2,
    )

    if use_3d:
        tua.reduce_segments[(q_in.shape[0], num_query_heads)](
            output_ptr=out,
            segm_output_ptr=softmax_segm_output,
            segm_max_ptr=softmax_segm_max,
            segm_expsum_ptr=softmax_segm_expsum,
            seq_lens_ptr=seqused_k,
            num_seqs=num_seqs,
            num_query_heads=num_query_heads,
            out_scale_inv=1.0,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=128,
            query_start_len_ptr=cu_seqlens_q,
            BLOCK_Q=block_q,
            NUM_SEGMENTS_PER_SEQ=num_segments,
            WINDOW_SEGMENTS=window_segments,
            SLIDING_WINDOW=sliding_window_val if window_segments else 0,
            USE_FP8=False,
        )
    return None


def install_sm121_triton_attn_patch() -> None:
    """Install SM121 FP8-Q + 64-tile + 32-segment Split-K patch into vLLM's Triton backend."""
    global _PATCHED
    if _PATCHED or not sm121_triton_attn_enabled():
        return
    try:
        import torch
        from vllm.v1.attention.backends import triton_attn as ta
        from vllm.v1.attention.ops import triton_unified_attention as tua
    except Exception:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
        return

    orig_ua = tua.unified_attention

    def wrapped_ua(*args: Any, **kwargs: Any) -> Any:
        return _sm121_fast_unified_attention(orig_ua, *args, **kwargs)

    tua.unified_attention = wrapped_ua
    if hasattr(ta, "unified_attention"):
        ta.unified_attention = wrapped_ua

    # Enable 32-segment (SPARK_ERGO_SM121_ATTN_SEGMENTS) Split-K scratch on SM121 (upstream only enabled >16 on SM120).
    builder_cls = getattr(ta, "TritonAttentionMetadataBuilder", None)
    if builder_cls is not None and not getattr(builder_cls, "_spark_ergo_sm121_patched", False):
        orig_init = builder_cls.__init__
        orig_build = builder_cls.build

        def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            if self.headdim == 128 and self.num_heads_q // max(1, self.num_heads_kv) == 8:
                target_segs = sm121_attn_segments()
                if self.num_par_softmax_segments < target_segs:
                    max_toks = int(self.softmax_segm_max.shape[0])
                    dev = self.softmax_segm_max.device
                    self.num_par_softmax_segments = target_segs
                    self.softmax_segm_output = torch.empty(
                        (max_toks, self.num_heads_q, target_segs, 128),
                        dtype=torch.float32,
                        device=dev,
                    )
                    self.softmax_segm_max = torch.empty(
                        (max_toks, self.num_heads_q, target_segs),
                        dtype=torch.float32,
                        device=dev,
                    )
                    self.softmax_segm_expsum = torch.empty(
                        (max_toks, self.num_heads_q, target_segs),
                        dtype=torch.float32,
                        device=dev,
                    )
                    self._spark_ergo_sm121_32seg = True

        def patched_build(self: Any, *args: Any, **kwargs: Any) -> Any:
            meta = orig_build(self, *args, **kwargs)
            if getattr(self, "_spark_ergo_sm121_32seg", False):
                n_seqs = int(meta.seq_lens.shape[0])
                n_toks = getattr(meta, "num_actual_tokens", None)
                segs = self.num_par_softmax_segments
                use_full_segs = n_seqs <= 2 or (n_toks is not None and int(n_toks) <= 9)
                meta.num_par_softmax_segments = segs if use_full_segs else min(segs, 16)
            return meta

        builder_cls.__init__ = patched_init
        builder_cls.build = patched_build
        builder_cls._spark_ergo_sm121_patched = True

    _PATCHED = True
