"""M19 prefill fast paths for Ergo on GB10 (not wired into the model; see the wiring notes in the M19 report).

- `fused_residual_norm_fp8`: Ergo `residual_norm` + dynamic per-token FP8 quant of the next input in one pass.
- `fused_qk_norm_rope_kv_fp8`: Q/K head norm (+ RoPE), Q out, and K/V straight into the paged FP8 KV cache.
- `ErgoPrefillDenseDispatcher` / `dense_fp8_gemm`: per-(K, N, M) choice of W8A8 GEMM backend on
  pre-quantized activations (table written by `scripts/bench_dense_attn_norm.py --write-dispatch`).
- `router_logits_fp8`: FP32 router logits from the FP8 next input (changes routing numerics: KL gate first).
- `cold_prefill_attention`: causal attention of a ctx=0 chunk straight from BF16 q/k/v (KL gate first).

The CUDA kernels are in `csrc/fused_norm_quant_sm121.cu`, loaded from `$SPARK_ERGO_FUSED_NORM_QUANT_LIB`,
`csrc/libfused_norm_quant_sm121.so`, or `/tmp/libfused_norm_quant_sm121.so` (the bench builds that one).
Every function launches on the current stream with no host sync, so all of them are CUDA-graph capturable.
"""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

LIB_NAME = "libfused_norm_quant_sm121.so"
HIDDEN_SIZES = (2048, 4096, 8192)
HEAD_DIM = 128
DENSE_BACKENDS = ("cutlass", "torch", "torch_fast")
ENV_LIB = "SPARK_ERGO_FUSED_NORM_QUANT_LIB"
ENV_DISPATCH = "SPARK_ERGO_DENSE_DISPATCH_JSON"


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
        raise RuntimeError(f"fused norm/quant kernels need a build of csrc/fused_norm_quant_sm121.cu at one of "
                           f"{[str(p) for p in lib_candidates()]}")
    lib = ctypes.CDLL(str(path))
    ptr, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
    signatures = {
        "spark_ergo_fused_residual_norm_fp8": [ptr, i32] + [ptr] * 11 + [i32, i32, f32, ptr],
        "spark_ergo_fused_qk_norm_rope_kv_fp8": (
            [ptr, i64] + [ptr] * 8 + [ptr, i32, i64, i64, i64, i32, ptr, ptr, i32] + [i32] * 4 + [f32, ptr]
        ),
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_char_p
    return lib


def b128_row_bytes(hidden: int) -> int:
    """Bytes per FP8-b128 packed row: `hidden` E4M3 codes, then one FP32 scale per 128 columns."""
    return hidden + (hidden // 128) * 4


def _ptr(t) -> int | None:
    return None if t is None else t.data_ptr()


def _stream(device) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def _check(err: bytes | None) -> None:
    if err is not None:
        raise RuntimeError(err.decode())


def _f32_vec(t, n: int, name: str):
    if t is None or t.numel() != n:
        raise ValueError(f"{name}: expected {n} values, got {None if t is None else t.numel()}")
    return t if t.dtype == torch.float32 and t.is_contiguous() else t.float().contiguous()


def _out(t, shape: tuple[int, ...], dtype, device, name: str):
    if t is None:
        return torch.empty(shape, device=device, dtype=dtype)
    if t.numel() != shape[0] * (shape[1] if len(shape) > 1 else 1) or t.dtype != dtype or not t.is_contiguous():
        raise ValueError(f"{name}: expected contiguous {dtype} {shape}, got {t.dtype} {tuple(t.shape)}")
    return t


def fused_residual_norm_fp8(
    branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps: float,
    *, shared=None, shared_scale=None,
    residual_out=None, next_bf16=None, next_fp8=None, next_scale=None,
    want_bf16: bool = True, want_fp8: bool = True,
):
    """Ergo `residual_norm` plus `scaled_fp8_quant(next, use_per_token_if_dynamic=True)` in one pass over the row.

    branch: BF16 [M, H], or uint8 [M, b128_row_bytes(H)] FP8-b128 packed rows (dequantized and rounded to BF16, as
    unpacking to BF16 first would). residual: FP32 [M, H]. Norm weights / residual coefficients: [H].
    shared + shared_scale: upstream's optional shared-expert term.
    want_bf16=False skips the BF16 next-input write (FP8-only consumers such as wqkv).

    Returns (residual_out FP32 [M, H], next_bf16 or None, next_fp8 E4M3 [M, H] or None, next_scale FP32 [M, 1] or None).
    """
    if residual.dim() != 2 or residual.dtype != torch.float32 or not residual.is_cuda or not residual.is_contiguous():
        raise ValueError(f"residual must be contiguous 2D FP32 CUDA, got {residual.dtype} {tuple(residual.shape)}")
    m, h = residual.shape
    if h not in HIDDEN_SIZES:
        raise ValueError(f"hidden {h} not in {HIDDEN_SIZES}")
    b128 = branch.dtype == torch.uint8
    branch_shape = (m, b128_row_bytes(h)) if b128 else (m, h)
    if tuple(branch.shape) != branch_shape or not (b128 or branch.dtype == torch.bfloat16) or not branch.is_contiguous():
        raise ValueError(f"branch must be contiguous BF16 {(m, h)} or uint8 b128 {(m, b128_row_bytes(h))}, "
                         f"got {branch.dtype} {tuple(branch.shape)}")
    if (shared is None) != (shared_scale is None):
        raise ValueError("shared and shared_scale are a pair")
    if shared is not None and (tuple(shared.shape) != (m, h) or shared.dtype != torch.bfloat16
                               or not shared.is_contiguous()):
        raise ValueError(f"shared must be contiguous BF16 {(m, h)}")
    post_weight, branch_coef, residual_coef, next_weight = (
        _f32_vec(t, h, n) for t, n in ((post_weight, "post_weight"), (branch_coef, "branch_coef"),
                                       (residual_coef, "residual_coef"), (next_weight, "next_weight"))
    )
    shared_scale = None if shared is None else _f32_vec(shared_scale, h, "shared_scale")
    want_bf16 = want_bf16 or next_bf16 is not None
    want_fp8 = want_fp8 or next_fp8 is not None
    if not (want_bf16 or want_fp8):
        raise ValueError("request at least one of the BF16 / FP8 next inputs")
    dev = residual.device
    residual_out = _out(residual_out, (m, h), torch.float32, dev, "residual_out")
    next_bf16 = _out(next_bf16, (m, h), torch.bfloat16, dev, "next_bf16") if want_bf16 else None
    next_fp8 = _out(next_fp8, (m, h), torch.float8_e4m3fn, dev, "next_fp8") if want_fp8 else None
    next_scale = _out(next_scale, (m, 1), torch.float32, dev, "next_scale") if want_fp8 else None
    if m:
        with torch.cuda.device(dev):
            _check(_lib().spark_ergo_fused_residual_norm_fp8(
                _ptr(branch), int(b128), _ptr(shared), _ptr(shared_scale),
                _ptr(post_weight), _ptr(branch_coef), _ptr(residual_coef), _ptr(residual), _ptr(next_weight),
                _ptr(residual_out), _ptr(next_bf16), _ptr(next_fp8),
                _ptr(next_scale), m, h, float(eps), _stream(dev),
            ))
    return residual_out, next_bf16, next_fp8, next_scale


def fused_qk_norm_rope_kv_fp8(
    qkv, q_weight, k_weight, eps: float, q_size: int, kv_size: int,
    key_cache, value_cache, slot_mapping, k_scale, v_scale,
    *, positions=None, cos_sin_cache=None, q_scale=None, q_out=None, kv_mul_inverse: bool = False,
):
    """Per-head Q/K RMSNorm (+ interleaved RoPE when `cos_sin_cache` is given), Q out, and K/V quantized straight into
    the paged FP8 KV cache: one launch instead of qk-norm(+RoPE) + `reshape_and_cache_flash` (+ the static Q quant).

    qkv: BF16 [M, q_size + 2 * kv_size], unit column stride. q_weight / k_weight: [128].
    RoPE layers: positions int [M], cos_sin_cache FP32 [max_pos, 128] (cos | sin, `rotary_emb.cos_sin_cache`).
    key_cache / value_cache: FP8 [num_blocks, block_size, num_kv_heads, 128] views with equal strides
    (`kv_cache.unbind(1)` of vLLM's flash layout). slot_mapping: int [<= M]; negative slots and rows past its end
    are not written. k_scale / v_scale (/ q_scale): one FP32 element each (`layer._k_scale` etc.).
    kv_mul_inverse: quantize K/V as x * (1 / scale) instead of x / scale (match whichever the container's
    `reshape_and_cache_flash` does; the bench reports both).

    Returns q_out [M, q_size]: BF16, or E4M3 `bf16(q) * (1 / q_scale)` when q_scale is given.
    """
    if q_size <= 0 or kv_size <= 0 or q_size % HEAD_DIM or kv_size % HEAD_DIM:
        raise ValueError(f"q_size {q_size} / kv_size {kv_size} must be positive multiples of {HEAD_DIM}")
    if (qkv.dim() != 2 or qkv.dtype != torch.bfloat16 or not qkv.is_cuda
            or qkv.shape[1] != q_size + 2 * kv_size or qkv.stride(1) != 1):
        raise ValueError(f"qkv must be BF16 CUDA [M, {q_size + 2 * kv_size}] with unit column stride, "
                         f"got {qkv.dtype} {tuple(qkv.shape)}")
    m = qkv.shape[0]
    nq, nkv = q_size // HEAD_DIM, kv_size // HEAD_DIM
    if cos_sin_cache is not None:
        if positions is None or positions.dim() != 1 or positions.shape[0] < m:
            raise ValueError("RoPE needs positions [>= M]")
        if (cos_sin_cache.dim() != 2 or cos_sin_cache.shape[1] != HEAD_DIM
                or cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous()):
            raise ValueError(f"cos_sin_cache must be contiguous FP32 [max_pos, {HEAD_DIM}]")
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            positions = positions.long().contiguous()
    fp8_cache = (torch.uint8, torch.float8_e4m3fn)
    if (key_cache.dim() != 4 or key_cache.dtype not in fp8_cache or value_cache.dtype != key_cache.dtype
            or tuple(key_cache.shape[2:]) != (nkv, HEAD_DIM) or tuple(value_cache.shape) != tuple(key_cache.shape)
            or key_cache.stride() != value_cache.stride() or key_cache.stride(3) != 1):
        raise ValueError(f"key/value caches must be FP8 [blocks, block_size, {nkv}, {HEAD_DIM}] with equal strides")
    if slot_mapping.dim() != 1:
        raise ValueError("slot_mapping must be 1D")
    if slot_mapping.dtype != torch.int64 or not slot_mapping.is_contiguous():
        slot_mapping = slot_mapping.long().contiguous()
    for t, name in ((k_scale, "k_scale"), (v_scale, "v_scale"), (q_scale, "q_scale")):
        if t is not None and (t.numel() != 1 or t.dtype != torch.float32):
            raise ValueError(f"{name} must be one FP32 element")
    q_weight, k_weight = _f32_vec(q_weight, HEAD_DIM, "q_weight"), _f32_vec(k_weight, HEAD_DIM, "k_weight")
    q_dtype = torch.bfloat16 if q_scale is None else torch.float8_e4m3fn
    q_out = _out(q_out, (m, q_size), q_dtype, qkv.device, "q_out")
    if m:
        with torch.cuda.device(qkv.device):
            _check(_lib().spark_ergo_fused_qk_norm_rope_kv_fp8(
                _ptr(qkv), qkv.stride(0), _ptr(q_weight), _ptr(k_weight),
                _ptr(positions) if cos_sin_cache is not None else None, _ptr(cos_sin_cache),
                _ptr(q_out), _ptr(q_scale), _ptr(key_cache), _ptr(value_cache), _ptr(slot_mapping),
                min(slot_mapping.shape[0], m), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                key_cache.shape[1], _ptr(k_scale), _ptr(v_scale), int(bool(kv_mul_inverse)),
                m, nq, nkv, HEAD_DIM, float(eps), _stream(qkv.device),
            ))
    return q_out


class ErgoPrefillDenseDispatcher:
    """Per-(K, N, M) W8A8 GEMM backend for per-token FP8 activations x per-channel FP8 weights.

    `table` maps "KxN" to [[m_min, backend], ...]: the entry with the largest m_min <= M wins, and anything not
    covered (all decode sizes below the smallest m_min) stays on CUTLASS, today's backend. Backends:
    "cutlass" (`cutlass_scaled_mm`), "torch" (cuBLASLt `torch._scaled_mm`), "torch_fast" (same, use_fast_accum).
    """

    def __init__(self, table: dict | None = None) -> None:
        self.table: dict[tuple[int, int], list[tuple[int, str]]] = {}
        for key, rows in (table or {}).items():
            k, n = (int(v) for v in key.lower().split("x"))
            entries = sorted((int(m_min), str(backend)) for m_min, backend in rows)
            bad = [b for _, b in entries if b not in DENSE_BACKENDS]
            if bad:
                raise ValueError(f"unknown dense GEMM backend(s) {bad} for {key}; known: {DENSE_BACKENDS}")
            self.table[(k, n)] = entries

    @classmethod
    def from_json(cls, path: str | os.PathLike) -> "ErgoPrefillDenseDispatcher":
        return cls(json.loads(Path(path).read_text())["table"])

    @classmethod
    def from_env(cls) -> "ErgoPrefillDenseDispatcher":
        path = os.environ.get(ENV_DISPATCH, "").strip()
        return cls.from_json(path) if path else cls()

    def backend(self, m: int, k: int, n: int) -> str:
        choice = "cutlass"
        for m_min, backend in self.table.get((k, n), ()):
            if m >= m_min:
                choice = backend
        return choice

    def gemm(self, x_fp8, w_t, x_scale, w_scale, out_dtype=torch.bfloat16, out=None):
        """`bf16((x_fp8 * x_scale) @ (w_t * w_scale))`: x_fp8 [M, K] E4M3, x_scale [M, 1], w_t [K, N] column-major
        E4M3, w_scale [1, N]. Written into `out` (contiguous [M, N] of out_dtype) when given."""
        m, k = x_fp8.shape
        n = w_t.shape[1]
        backend = self.backend(m, k, n)
        out_ok = out is not None and tuple(out.shape) == (m, n) and out.dtype == out_dtype and out.is_contiguous()
        if backend == "cutlass":
            if out_ok and hasattr(getattr(torch.ops, "_C", None), "cutlass_scaled_mm"):
                torch.ops._C.cutlass_scaled_mm(out, x_fp8, w_t, x_scale, w_scale, None)
                return out
            from vllm import _custom_ops as ops

            y = ops.cutlass_scaled_mm(x_fp8, w_t, x_scale, w_scale, out_dtype=out_dtype)
        else:
            kw = dict(scale_a=x_scale, scale_b=w_scale, out_dtype=out_dtype, use_fast_accum=backend == "torch_fast")
            if out_ok:
                return torch._scaled_mm(x_fp8, w_t, out=out, **kw)
            y = torch._scaled_mm(x_fp8, w_t, **kw)
        if out is None:
            return y
        out.copy_(y)
        return out


@lru_cache(maxsize=1)
def default_dispatcher() -> ErgoPrefillDenseDispatcher:
    return ErgoPrefillDenseDispatcher.from_env()


def dense_fp8_gemm(layer, x_fp8, x_scale, out=None, dispatcher: ErgoPrefillDenseDispatcher | None = None):
    """GEMM half of `ErgoFp8PerTokenLinearMethod.apply` on activations already quantized per token (e.g. the
    `next_fp8, next_scale` of `fused_residual_norm_fp8`). Plain local GEMM only: the caller owns bias, splits and
    the TP all-reduce, exactly as `fused_prefill_ops.shared_down_proj_from_preact` does."""
    w_t, w_scale = layer.weight, getattr(layer, "weight_scale", None)
    if w_t.dtype != torch.float8_e4m3fn or w_scale is None or getattr(layer, "bias", None) is not None:
        raise ValueError("dense_fp8_gemm needs a bias-free W8A8 layer (FP8 [K, N] weight + weight_scale)")
    return (dispatcher or default_dispatcher()).gemm(x_fp8, w_t, x_scale, w_scale, torch.bfloat16, out)


def router_logits_fp8(x_fp8, x_scale, w_fp8_t, w_scale):
    """FP32 `(x_fp8 * x_scale) @ (w_fp8_t * w_scale)` for the router: unit-scale cuBLASLt FP8 GEMM with an FP32 output,
    then the row / column scales (row-wise `_scaled_mm` only emits BF16). w_fp8_t / w_scale from
    `ops.scaled_fp8_quant(gate_kernel, use_per_token_if_dynamic=True)` as (q.t(), s.reshape(1, -1)).
    Routing numerics change, so this needs the KL gate before use."""
    one = torch.ones((), device=x_fp8.device, dtype=torch.float32)
    logits = torch._scaled_mm(x_fp8, w_fp8_t, scale_a=one, scale_b=one, out_dtype=torch.float32)
    return logits.mul_(x_scale).mul_(w_scale)


def cold_prefill_attention(q, k, v, softmax_scale: float, sliding_window: int = 0, backend: str = "flashinfer"):
    """Causal attention of one sequence with no cached context (chunk 0 of a cold prefill) straight from BF16 q/k/v:
    no paged FP8 KV reads. q [T, Hq, D], k / v [T, Hkv, D]. sliding_window > 0: each query sees itself and the
    `sliding_window - 1` keys before it (vLLM's per_layer_sliding_window). Returns [T, Hq, D].
    K/V stay BF16 instead of E4M3, so outputs differ from the paged path: KL gate before use."""
    if backend == "cudnn":
        if sliding_window:
            raise ValueError("the cuDNN SDPA path is global causal only")
        from torch.nn.attention import SDPBackend, sdpa_kernel

        qh, kh, vh = (t.transpose(0, 1)[None] for t in (q, k, v))
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            try:
                out = torch.nn.functional.scaled_dot_product_attention(
                    qh, kh, vh, is_causal=True, scale=softmax_scale, enable_gqa=True)
            except RuntimeError:  # cuDNN build without GQA support: expand the KV heads instead
                group = q.shape[1] // k.shape[1]
                out = torch.nn.functional.scaled_dot_product_attention(
                    qh, kh.repeat_interleave(group, 1), vh.repeat_interleave(group, 1),
                    is_causal=True, scale=softmax_scale)
        return out[0].transpose(0, 1)
    if backend == "flashinfer":
        import flashinfer

        return flashinfer.single_prefill_with_kv_cache(
            q, k, v, causal=True, sm_scale=softmax_scale,
            window_left=sliding_window - 1 if sliding_window else -1,
        )
    raise ValueError(f"unknown cold prefill attention backend {backend!r}")
