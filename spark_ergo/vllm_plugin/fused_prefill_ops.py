"""Fused single-pass Triton kernels for Ergo prefill.

`relu2_per_token_fp8_quant`: shared-expert ReLU^2 + dynamic per-token FP8 quant in one
read of the up-projection output, replacing clamp + pow + `scaled_fp8_quant`.

`fused_nope_qk_norm`: per-head FP32 RMSNorm of q and k for NoPE attention layers in one
launch, replacing the reshape/pow/mean/rsqrt/mul chains of both norms.

Both are CUDAGraph-safe: no host syncs, only Triton launches (plus `cutlass_scaled_mm`).
"""

import os

import torch
import triton
import triton.language as tl

from vllm import _custom_ops as ops

from spark_ergo.vllm_plugin.ergo_exl3_quant import (
    fp8_per_token_linear_method_cls,
    use_torch_scaled_mm,
)

# Same constants as `scaled_fp8_quant(..., use_per_token_if_dynamic=True)` on CUDA:
# E4M3FN max, and the per-token scale floor 1 / (fp8_max * 512).
FP8_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)
MAX_BLOCK_K = 4096


@triton.jit
def _relu2_round(row_ptr, cols, K: tl.constexpr):
    """ReLU^2 in FP32, rounded to the input dtype like the unfused clamp + pow."""
    x = tl.load(row_ptr + cols, mask=cols < K, other=0.0)
    v = tl.maximum(x.to(tl.float32), 0.0)
    return (v * v).to(x.dtype).to(tl.float32)


@triton.jit
def _relu2_fp8_quant_kernel(
    X, Q, S, stride_x,
    K: tl.constexpr, FP8_MAX: tl.constexpr, MIN_SCALE: tl.constexpr,
    BLOCK: tl.constexpr, NUM_BLOCKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_x
    q_row = Q + row * K
    cols = tl.arange(0, BLOCK)
    if NUM_BLOCKS == 1:
        y = _relu2_round(x_row, cols, K)
        # IEEE division, as in the CUDA quant kernel, so scales and codes match bit for bit.
        scale = tl.maximum(tl.div_rn(tl.max(y, 0), FP8_MAX), MIN_SCALE)
        q = tl.minimum(tl.div_rn(y, scale), FP8_MAX)
        tl.store(q_row + cols, q.to(Q.dtype.element_ty), mask=cols < K)
    else:
        amax = tl.zeros([BLOCK], dtype=tl.float32)
        for b in range(NUM_BLOCKS):
            amax = tl.maximum(amax, _relu2_round(x_row, b * BLOCK + cols, K))
        scale = tl.maximum(tl.div_rn(tl.max(amax, 0), FP8_MAX), MIN_SCALE)
        for b in range(NUM_BLOCKS):
            c = b * BLOCK + cols
            q = tl.minimum(tl.div_rn(_relu2_round(x_row, c, K), scale), FP8_MAX)
            tl.store(q_row + c, q.to(Q.dtype.element_ty), mask=c < K)
    tl.store(S + row, scale)


def relu2_per_token_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`scaled_fp8_quant(relu(x).square(), use_per_token_if_dynamic=True)` in one pass.

    x: [M, K] BF16/FP16 on CUDA. Returns contiguous FP8 E4M3FN codes [M, K] and FP32
    per-row scales [M, 1].
    """
    if x.dim() != 2 or x.dtype not in (torch.bfloat16, torch.float16) or not x.is_cuda:
        raise ValueError(f"expected a 2D BF16/FP16 CUDA tensor, got {tuple(x.shape)} {x.dtype}")
    if x.stride(1) != 1:
        x = x.contiguous()
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    if m:
        block = min(triton.next_power_of_2(k), MAX_BLOCK_K)
        _relu2_fp8_quant_kernel[(m,)](
            x, q, scale, x.stride(0),
            K=k, FP8_MAX=FP8_MAX, MIN_SCALE=FP8_MIN_SCALE,
            BLOCK=block, NUM_BLOCKS=triton.cdiv(k, block),
            num_warps=max(1, min(16, block // 256)),
        )
    return q, scale


def _fp8_fast_path_ok(layer, x: torch.Tensor) -> bool:
    """Only plain local GEMMs: the fast path skips the layer's own bias/split/all-reduce."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and isinstance(getattr(layer, "quant_method", None), fp8_per_token_linear_method_cls())
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "reduce_results", False)
        and getattr(layer, "input_is_parallel", True)
    )


def shared_down_proj_from_preact(layer, preact: torch.Tensor) -> torch.Tensor:
    """`layer(relu(preact).square())[0]` with ReLU^2 fused into the per-token FP8 quant.

    Fast path when `layer` runs `ErgoFp8PerTokenLinearMethod` (W8A8, weight [K, N] FP8,
    weight_scale [1, N] FP32) with no bias and a deferred all-reduce; it picks the same
    GEMM backend as that method's `apply`. Anything else calls the layer unchanged.
    """
    if not _fp8_fast_path_ok(layer, preact):
        out = layer(torch.relu(preact).square())
        return out[0] if isinstance(out, tuple) else out
    x = preact.reshape(-1, preact.shape[-1])
    q, scale = relu2_per_token_fp8_quant(x)
    w, w_scale = layer.weight, layer.weight_scale
    m, k = x.shape
    n = w.shape[1]
    want_tsm = use_torch_scaled_mm(layer.quant_method.scaled_mm_mode, m, k, n) or (
        os.environ.get("SPARK_ERGO_DENSE_M2736_OPT", "0") == "1"
        and k == 2048
        and n == 8192
        and m >= 2048
    )
    if want_tsm:
        out = torch._scaled_mm(q, w, scale_a=scale, scale_b=w_scale, out_dtype=preact.dtype)
    else:
        out = ops.cutlass_scaled_mm(q, w, scale, w_scale, out_dtype=preact.dtype)
    return out.reshape(*preact.shape[:-1], n)


@triton.jit
def _heads_rms_norm(
    src, dst, w_ptr, eps,
    NH: tl.constexpr, NH_PAD: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr,
):
    h = tl.arange(0, NH_PAD)[:, None]
    d = tl.arange(0, D_PAD)[None, :]
    mask = (h < NH) & (d < D)
    x = tl.load(src + h * D + d, mask=mask, other=0.0).to(tl.float32)
    rms = tl.sqrt_rn(tl.sum(x * x, 1) * (1.0 / D) + eps)
    w = tl.load(w_ptr + d, mask=d < D, other=0.0).to(tl.float32)
    tl.store(dst + h * D + d, (tl.div_rn(x, rms[:, None]) * w).to(dst.dtype.element_ty), mask=mask)


@triton.jit
def _nope_qk_norm_kernel(
    QKV, QW, KW, QO, KO, stride_qkv, eps,
    NQ: tl.constexpr, NQ_PAD: tl.constexpr, NK: tl.constexpr, NK_PAD: tl.constexpr,
    D: tl.constexpr, D_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src = QKV + row * stride_qkv
    _heads_rms_norm(src, QO + row * (NQ * D), QW, eps, NQ, NQ_PAD, D, D_PAD)
    _heads_rms_norm(src + NQ * D, KO + row * (NK * D), KW, eps, NK, NK_PAD, D, D_PAD)


def fused_nope_qk_norm(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    q_size: int,
    kv_size: int,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `qkv` and RMSNorm every q and k head: `x * rsqrt(mean(x^2) + eps) * w` in FP32.

    qkv: [M, q_size + 2 * kv_size] on CUDA. q_weight, k_weight: [head_dim]. Returns
    contiguous q [M, q_size], k [M, kv_size] in qkv's dtype, and v as a view of qkv,
    the same shapes and dtypes as `qkv.split(...)` followed by both head norms.
    """
    if (
        qkv.dim() != 2
        or not qkv.is_cuda
        or qkv.shape[1] != q_size + 2 * kv_size
        or head_dim <= 0
        or q_size % head_dim
        or kv_size % head_dim
        or q_weight.numel() != head_dim
        or k_weight.numel() != head_dim
    ):
        raise ValueError(
            f"bad qkv {tuple(qkv.shape)} for q_size={q_size} kv_size={kv_size} "
            f"head_dim={head_dim} (weights {q_weight.numel()}, {k_weight.numel()}, cuda={qkv.is_cuda})"
        )
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    m = qkv.shape[0]
    q = torch.empty((m, q_size), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty((m, kv_size), device=qkv.device, dtype=qkv.dtype)
    if m:
        nq, nk = q_size // head_dim, kv_size // head_dim
        _nope_qk_norm_kernel[(m,)](
            qkv, q_weight, k_weight, q, k, qkv.stride(0), float(eps),
            NQ=nq, NQ_PAD=triton.next_power_of_2(nq),
            NK=nk, NK_PAD=triton.next_power_of_2(nk),
            D=head_dim, D_PAD=triton.next_power_of_2(head_dim),
            num_warps=4,
        )
    return q, k, qkv[:, q_size + kv_size:]
