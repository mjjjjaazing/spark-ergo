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


@triton.jit
def _combine_shared_and_routed_kernel(
    Routes, ExpertScale, SharedScale, Ids, Weights, InvRms, Output,
    H: tl.constexpr, K: tl.constexpr, E: tl.constexpr,
    STRIDE_T: tl.constexpr, STRIDE_K: tl.constexpr, STRIDE_SCALE: tl.constexpr,
    STRIDE_ID_T: tl.constexpr, STRIDE_ID_K: tl.constexpr,
    STRIDE_W_T: tl.constexpr, STRIDE_W_K: tl.constexpr, STRIDE_O_T: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Routed half mirrors `_combine_experts` (mask_negative=False) on slots 1..K; slot 0 is shared."""
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    route = tl.arange(0, BLOCK_K)
    is_valid_route = route < K
    raw_expert = tl.load(Ids + row * STRIDE_ID_T + route * STRIDE_ID_K, is_valid_route, 0)
    expert = tl.where(raw_expert < 0, raw_expert + E, raw_expert)
    inv = tl.load(InvRms + row * (K + 1) + 1 + route, is_valid_route, 0.0)
    weight = tl.load(
        Weights + row * STRIDE_W_T + route * STRIDE_W_K, is_valid_route, 0.0,
    ).to(tl.float32)
    valid = is_valid_route[:, None] & (col[None, :] < H)
    values = tl.load(
        Routes + row * STRIDE_T + (route[:, None] + 1) * STRIDE_K + col[None, :], valid, 0.0,
    ).to(tl.float32)
    scale = tl.load(
        ExpertScale + expert[:, None] * STRIDE_SCALE + col[None, :], valid, 0.0,
    ).to(tl.float32)
    normed = (values * inv[:, None] * scale).to(tl.bfloat16).to(tl.float32)
    # `routed` leaves `expert_rmsnorm_combine` as BF16, then `_combine_shared_and_routed` upcasts it.
    mixed = tl.sum(normed * weight[:, None], 0).to(tl.bfloat16).to(tl.float32)
    in_h = col < H
    shared = tl.load(Routes + row * STRIDE_T + col, in_h, 0.0).to(tl.float32)
    inv0 = tl.load(InvRms + row * (K + 1))
    shared_scale = tl.load(SharedScale + col, in_h, 0.0).to(tl.float32)
    shared_normed = (shared * inv0 * shared_scale).to(tl.bfloat16).to(tl.float32)
    tl.store(Output + row * STRIDE_O_T + col, (mixed + shared_normed).to(tl.bfloat16), in_h)


def fused_shared_and_routed_rmsnorm_combine(
    routes, topk_ids, topk_weights, expert_norm_weight, shared_norm_weight, eps, *, out=None,
):
    """Fused shared + routed RMSNorm and weighted combine in 2 Triton launches.

    `routes`: `[T, 1 + top_k, H]` BF16, slot 0 = shared partial, slots 1..top_k = routed partials.
    Matches the routed half bit-exactly and the shared output RMSNorm within 1 BF16 ULP of
    `_combine_shared_and_routed`. Host-side shape checks only, no sync: CUDA-graph safe.
    """
    rows, slots, hidden = routes.shape
    top_k = slots - 1
    if routes.dtype != torch.bfloat16 or top_k < 1 or routes.stride(-1) != 1:
        raise ValueError("routes must be [T, 1 + top_k, H] bf16 with a contiguous last dim")
    if tuple(topk_ids.shape) != (rows, top_k) or tuple(topk_weights.shape) != (rows, top_k):
        raise ValueError("topk_ids/topk_weights must be [T, top_k]")
    if (
        expert_norm_weight.shape[-1] != hidden or shared_norm_weight.shape != (hidden,)
        or expert_norm_weight.stride(-1) != 1 or shared_norm_weight.stride(-1) != 1
    ):
        raise ValueError("norm weights must be [E, H] and [H] with a contiguous last dim")
    if out is None:
        out = torch.empty((rows, hidden), device=routes.device, dtype=torch.bfloat16)
    elif tuple(out.shape) != (rows, hidden) or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
        raise ValueError("out must be [T, H] bf16 with a contiguous last dim")
    if rows == 0:
        return out
    inv_rms = torch.empty((rows, slots), device=routes.device, dtype=torch.float32)
    _expert_inv_rms[(rows * slots,)](
        routes, inv_rms, hidden, slots, routes.stride(0), routes.stride(1),
        eps, triton.next_power_of_2(hidden), num_warps=8,
    )
    block_h = 128
    _combine_shared_and_routed_kernel[(rows, triton.cdiv(hidden, block_h))](
        routes, expert_norm_weight, shared_norm_weight, topk_ids, topk_weights, inv_rms, out,
        hidden, top_k, expert_norm_weight.size(0),
        routes.stride(0), routes.stride(1), expert_norm_weight.stride(0),
        *topk_ids.stride(), *topk_weights.stride(), out.stride(0),
        block_h, triton.next_power_of_2(top_k),
    )
    return out
