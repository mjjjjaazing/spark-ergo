"""Exact memory, KV-cache, and bandwidth roofline calculator for Amazon Ergo on DGX Spark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GIB = 1024 ** 3


@dataclass(frozen=True)
class ProfileBudget:
    profile: str
    phase: str
    engine: str
    tp_size: int
    model_id: str
    drafter_id: str
    checkpoint_gib: float
    resident_expert_fraction: float
    resident_weights_gib_per_rank: float
    drafter_gib_per_rank: float
    kv_pool_gib_per_rank: float
    runtime_overhead_gib_per_rank: float
    total_used_gib_per_rank: float
    container_limit_gib: float
    free_headroom_gib_per_rank: float
    kv_bytes_per_tok_per_rank: int
    local_kv_mib_per_seq_per_rank: float
    full_256k_contexts_held: float
    full_1m_contexts_held: float
    active_read_gb_per_step: float
    aggregate_bandwidth_gb_s: float
    raw_decode_roofline_tok_s: float
    fits_container_limit: bool


def kv_dtype_bytes(dtype: str) -> int:
    mapping = {"fp8": 1, "bf16": 2, "bfloat16": 2, "auto": 2, "fp16": 2, "fp4": 1}
    if dtype not in mapping:
        raise ValueError(f"Unsupported kv_cache_dtype: {dtype}")
    return mapping[dtype]


def compute_ergo_kv_metrics(arch: dict[str, Any], tp_size: int, kv_dtype: str) -> tuple[int, float]:
    """Return (global_kv_bytes_per_tok_per_rank, local_kv_mib_per_seq_per_rank)."""
    num_layers = int(arch["num_hidden_layers"])
    global_every = int(arch["global_attention_every_n_layers"])
    local_window = int(arch["local_attention_window"])
    kv_heads = int(arch["num_key_value_heads"])
    head_dim = int(arch["head_dim"])
    elem_bytes = kv_dtype_bytes(kv_dtype)

    if kv_heads % tp_size != 0:
        raise ValueError(f"num_key_value_heads={kv_heads} not divisible by tp_size={tp_size}")

    global_layers = num_layers // global_every
    local_layers = num_layers - global_layers
    kv_heads_per_rank = kv_heads // tp_size

    # K + V per layer per token per rank
    bytes_per_layer_tok_rank = 2 * kv_heads_per_rank * head_dim * elem_bytes
    global_bytes_per_tok_rank = global_layers * bytes_per_layer_tok_rank
    local_bytes_per_seq_rank = local_layers * local_window * bytes_per_layer_tok_rank
    return global_bytes_per_tok_rank, local_bytes_per_seq_rank / (1024 ** 2)


def compute_ergo_param_breakdown(arch: dict[str, Any]) -> dict[str, int]:
    """Compute exact parameter counts for ErgoForCausalLM (verified 2-matrix up/down MLP)."""
    num_layers = int(arch["num_hidden_layers"])
    num_dense = int(arch["num_dense_blocks"])
    num_moe = num_layers - num_dense
    h = int(arch["hidden_size"])
    n_heads = int(arch["num_attention_heads"])
    n_kv = int(arch["num_key_value_heads"])
    head_dim = int(arch["head_dim"])
    vocab = int(arch["vocab_size"])

    attn = num_layers * (2 * h * (n_heads * head_dim) + 2 * h * (n_kv * head_dim))
    dense0 = num_dense * 2 * h * int(arch["first_dense_intermediate_size"])
    shared = num_moe * 2 * h * int(arch["shared_intermediate_size"])
    routers = num_moe * h * int(arch["num_experts"])
    embed = vocab * h
    lm_head = vocab * h if not arch.get("tie_word_embeddings", False) else 0
    routed_total = num_moe * int(arch["num_experts"]) * 2 * h * int(arch["moe_intermediate_size"])
    routed_active = num_moe * int(arch["num_experts_per_tok"]) * 2 * h * int(arch["moe_intermediate_size"])

    non_expert_total = attn + dense0 + shared + routers + embed + lm_head
    active_non_expert = attn + dense0 + shared + routers + lm_head
    return {
        "routed_total": routed_total,
        "routed_active": routed_active,
        "non_expert_total": non_expert_total,
        "active_non_expert": active_non_expert,
        "total_params": routed_total + non_expert_total,
        "active_params": routed_active + active_non_expert,
    }


def compute_profile_budget(cfg: dict[str, Any], profile_name: str) -> ProfileBudget:
    arch = cfg["architecture"]
    host = cfg["host"]
    prof = cfg["profiles"][profile_name]
    model = cfg["models"][prof["model"]]
    drafter = cfg["drafters"][prof["drafter"]]

    tp = int(prof["tp_size"])
    checkpoint_gib = float(model["checkpoint_gib"])
    non_expert_gib = float(model["non_expert_gib"])
    routed_gib = max(0.0, checkpoint_gib - non_expert_gib)

    stream = prof.get("expert_streaming", {})
    frac = float(stream.get("resident_expert_fraction", 1.0)) if stream.get("enabled") else 1.0

    # Non-expert weights + resident fraction of routed experts are sharded across TP ranks.
    resident_total_gib = non_expert_gib + (routed_gib * frac)
    resident_per_rank = resident_total_gib / tp

    drafter_gib = float(drafter["checkpoint_gib"])
    drafter_per_rank = drafter_gib if drafter.get("replicated_across_tp") else drafter_gib / tp

    kv_pool = float(prof["kv_pool_gib_per_rank"])
    overhead = float(prof["runtime_overhead_gib_per_rank"])
    container_limit = float(prof.get("container_memory_gib", host["container_memory_gib"]))

    total_used = resident_per_rank + drafter_per_rank + kv_pool + overhead
    headroom = container_limit - total_used

    kv_b_per_tok_rank, local_mib_per_seq_rank = compute_ergo_kv_metrics(
        arch, tp_size=tp, kv_dtype=prof["kv_cache_dtype"]
    )
    kv_pool_bytes = kv_pool * GIB
    full_256k = kv_pool_bytes / (262_144 * kv_b_per_tok_rank)
    full_1m = kv_pool_bytes / (1_048_576 * kv_b_per_tok_rank)

    # Bandwidth roofline for single-stream decode (before speculative decoding):
    # Exact 2-matrix ErgoForCausalLM active parameters (~33.8B routed + ~20.9B non-expert ~= 54.8B).
    params = compute_ergo_param_breakdown(arch)
    routed_bpw = float(model["routed_bpw"])
    active_routed_gb = (params["routed_active"] * routed_bpw / 8.0) / 1e9
    active_non_expert_ratio = params["active_non_expert"] / params["non_expert_total"]
    active_non_expert_gb = (non_expert_gib * 1.073741824) * active_non_expert_ratio
    active_read_gb = active_routed_gb + active_non_expert_gb

    agg_bw = float(host["node_bandwidth_gb_s"]) * tp
    # Effective LPDDR5X utilization ~0.80 for decode GEMV + RoCE all-reduce overhead.
    raw_roofline = (agg_bw * 0.80) / active_read_gb

    return ProfileBudget(
        profile=profile_name,
        phase=prof["phase"],
        engine=prof["engine"],
        tp_size=tp,
        model_id=model["repo"],
        drafter_id=drafter["repo"],
        checkpoint_gib=checkpoint_gib,
        resident_expert_fraction=frac,
        resident_weights_gib_per_rank=resident_per_rank,
        drafter_gib_per_rank=drafter_per_rank,
        kv_pool_gib_per_rank=kv_pool,
        runtime_overhead_gib_per_rank=overhead,
        total_used_gib_per_rank=total_used,
        container_limit_gib=container_limit,
        free_headroom_gib_per_rank=headroom,
        kv_bytes_per_tok_per_rank=kv_b_per_tok_rank,
        local_kv_mib_per_seq_per_rank=local_mib_per_seq_rank,
        full_256k_contexts_held=full_256k,
        full_1m_contexts_held=full_1m,
        active_read_gb_per_step=active_read_gb,
        aggregate_bandwidth_gb_s=agg_bw,
        raw_decode_roofline_tok_s=raw_roofline,
        fits_container_limit=(headroom >= 0.0),
    )
