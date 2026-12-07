"""Fused FP32 expert RMSNorm and BF16-rounded routing for Ergo."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expert_inv_rms(
    Routes, InvRms, H: tl.constexpr, K: tl.constexpr,
    STRIDE_T: tl.constexpr, STRIDE_K: tl.constexpr, EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    row, route = slot // K, slot % K
    col = tl.arange(0, BLOCK)
    values = tl.load(
        Routes + row * STRIDE_T + route * STRIDE_K + col, col < H, 0,
    ).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, 0) * (1.0 / H) + EPS)
    tl.store(InvRms + slot, inv)


@triton.jit
def _combine_experts(
    Routes, Scale, Ids, Weights, InvRms, Output,
    H: tl.constexpr, K: tl.constexpr, E: tl.constexpr,
    STRIDE_T: tl.constexpr, STRIDE_K: tl.constexpr, STRIDE_SCALE: tl.constexpr,
    STRIDE_ID_T: tl.constexpr, STRIDE_ID_K: tl.constexpr,
    STRIDE_W_T: tl.constexpr, STRIDE_W_K: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
    MASK_NEGATIVE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    route = tl.arange(0, BLOCK_K)
    raw_expert = tl.load(Ids + row * STRIDE_ID_T + route * STRIDE_ID_K, route < K, -1 if MASK_NEGATIVE else 0)
    if MASK_NEGATIVE:
        is_valid_route = (route < K) & (raw_expert >= 0)
        expert = tl.where(is_valid_route, raw_expert, 0)
    else:
        is_valid_route = route < K
        expert = tl.where(raw_expert < 0, raw_expert + E, raw_expert)
    inv = tl.load(InvRms + row * K + route, is_valid_route, 0.0)
    weight = tl.load(
        Weights + row * STRIDE_W_T + route * STRIDE_W_K, is_valid_route, 0.0,
    ).to(tl.float32)
    valid = is_valid_route[:, None] & (col[None, :] < H)
    values = tl.load(
        Routes + row * STRIDE_T + route[:, None] * STRIDE_K + col[None, :], valid, 0.0,
    ).to(tl.float32)
    scale = tl.load(
        Scale + expert[:, None] * STRIDE_SCALE + col[None, :], valid, 0.0,
    ).to(tl.float32)
    normed = (values * inv[:, None] * scale).to(tl.bfloat16).to(tl.float32)
    mixed = tl.sum(normed * weight[:, None], 0)
    tl.store(Output + row * H + col, mixed, col < H)


@triton.jit
def _compact_inv_rms(
    CompactRoutes, InvRms, H: tl.constexpr, STRIDE_R: tl.constexpr,
    EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(CompactRoutes + slot * STRIDE_R + col, col < H, 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, 0) * (1.0 / H) + EPS)
    tl.store(InvRms + slot, inv)


@triton.jit
def _combine_compact_experts(
    CompactRoutes, Scale, SlotPos, Ids, Weights, InvRms, Output,
    H: tl.constexpr, K: tl.constexpr,
    STRIDE_R: tl.constexpr, STRIDE_SCALE: tl.constexpr,
    STRIDE_P_T: tl.constexpr, STRIDE_P_K: tl.constexpr,
    STRIDE_ID_T: tl.constexpr, STRIDE_ID_K: tl.constexpr,
    STRIDE_W_T: tl.constexpr, STRIDE_W_K: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    route = tl.arange(0, BLOCK_K)
    pos = tl.load(SlotPos + row * STRIDE_P_T + route * STRIDE_P_K, route < K, -1)
    raw_expert = tl.load(Ids + row * STRIDE_ID_T + route * STRIDE_ID_K, route < K, -1)
    is_valid_route = (route < K) & (pos >= 0) & (raw_expert >= 0)
    safe_pos = tl.where(is_valid_route, pos, 0)
    safe_expert = tl.where(is_valid_route, raw_expert, 0)
    inv = tl.load(InvRms + safe_pos, is_valid_route, 0.0)
    weight = tl.load(
        Weights + row * STRIDE_W_T + route * STRIDE_W_K, is_valid_route, 0.0,
    ).to(tl.float32)
    valid = is_valid_route[:, None] & (col[None, :] < H)
    values = tl.load(
        CompactRoutes + safe_pos[:, None] * STRIDE_R + col[None, :], valid, 0.0,
    ).to(tl.float32)
    scale = tl.load(
        Scale + safe_expert[:, None] * STRIDE_SCALE + col[None, :], valid, 0.0,
    ).to(tl.float32)
    normed = (values * inv[:, None] * scale).to(tl.bfloat16).to(tl.float32)
    mixed = tl.sum(normed * weight[:, None], 0)
    tl.store(Output + row * H + col, mixed, col < H)


def expert_rmsnorm_combine(routes, scale, ids, weights, eps, out_dtype, *, mask_negative: bool = False):
    rows, top_k, hidden = routes.shape
    inv_rms = torch.empty((rows, top_k), device=routes.device, dtype=torch.float32)
    _expert_inv_rms[(rows * top_k,)](
        routes, inv_rms, hidden, top_k, routes.stride(0), routes.stride(1),
        eps, triton.next_power_of_2(hidden), num_warps=8,
    )
    out = torch.empty((rows, hidden), device=routes.device, dtype=out_dtype)
    block_h = 128
    _combine_experts[(rows, triton.cdiv(hidden, block_h))](
        routes, scale, ids, weights, inv_rms, out, hidden, top_k, scale.size(0),
        routes.stride(0), routes.stride(1), scale.stride(0), *ids.stride(),
        *weights.stride(), block_h, triton.next_power_of_2(top_k), mask_negative,
    )
    return out


def expert_rmsnorm_combine_compact(compact_routes, scale, slot_pos, ids, weights, eps, out_dtype):
    """Exact deterministic FP32 RMSNorm + weighted combine from compacted valid local routes."""
    rows, top_k = ids.shape
    hidden = scale.shape[1]
    num_valid = compact_routes.shape[0]
    if num_valid == 0:
        return torch.zeros((rows, hidden), device=ids.device, dtype=out_dtype)
    inv_rms = torch.empty((num_valid,), device=compact_routes.device, dtype=torch.float32)
    _compact_inv_rms[(num_valid,)](
        compact_routes, inv_rms, hidden, compact_routes.stride(0),
        eps, triton.next_power_of_2(hidden), num_warps=8,
    )
    out = torch.empty((rows, hidden), device=compact_routes.device, dtype=out_dtype)
    block_h = 128
    _combine_compact_experts[(rows, triton.cdiv(hidden, block_h))](
        compact_routes, scale, slot_pos, ids, weights, inv_rms, out, hidden, top_k,
        compact_routes.stride(0), scale.stride(0), *slot_pos.stride(),
        *ids.stride(), *weights.stride(), block_h, triton.next_power_of_2(top_k),
    )
    return out
