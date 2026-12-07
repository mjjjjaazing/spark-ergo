"""Per-rank EP4/TP4 disk sharding planner for Amazon Ergo checkpoints.

Storing only the local 1/TP slice of routed MoE experts (e.g. 64 of 256 experts per rank
under EP4) plus shared non-expert weights shrinks per-node NVMe footprint by ~3.3x-3.8x,
allowing Amazon Ergo to coexist on a 2 TB Spark NVMe alongside DeepSeek V4.1 Flash.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankShardPlan:
    profile: str
    model_repo: str
    drafter_repo: str
    tp_size: int
    total_experts: int
    local_experts_per_rank: int
    unsharded_disk_gib: float
    non_expert_disk_gib: float
    local_routed_disk_gib: float
    drafter_disk_gib: float
    sharded_disk_gib_per_rank: float
    disk_savings_gib_per_rank: float
    fits_460gib_free_nvme: bool
    expert_id_ranges: list[tuple[int, int]]


def compute_rank_shard_plan(cfg: dict[str, Any], profile_name: str) -> RankShardPlan:
    arch = cfg["architecture"]
    prof = cfg["profiles"][profile_name]
    model = cfg["models"][prof["model"]]
    drafter = cfg["drafters"][prof["drafter"]]

    tp = int(prof["tp_size"])
    num_experts = int(arch["num_experts"])
    if num_experts % tp != 0:
        raise ValueError(f"num_experts={num_experts} not divisible by tp_size={tp}")

    local_experts = num_experts // tp
    checkpoint_gib = float(model["checkpoint_gib"])
    non_expert_gib = float(model["non_expert_gib"])
    routed_gib = max(0.0, checkpoint_gib - non_expert_gib)
    local_routed_gib = routed_gib / tp
    drafter_gib = float(drafter["checkpoint_gib"])

    # Each rank keeps non-expert weights + its own 1/TP expert slice + drafter copy.
    sharded_per_rank = non_expert_gib + local_routed_gib + drafter_gib
    unsharded_total = checkpoint_gib + drafter_gib
    savings = unsharded_total - sharded_per_rank

    ranges = [(r * local_experts, (r + 1) * local_experts - 1) for r in range(tp)]

    return RankShardPlan(
        profile=profile_name,
        model_repo=model["repo"],
        drafter_repo=drafter["repo"],
        tp_size=tp,
        total_experts=num_experts,
        local_experts_per_rank=local_experts,
        unsharded_disk_gib=unsharded_total,
        non_expert_disk_gib=non_expert_gib,
        local_routed_disk_gib=local_routed_gib,
        drafter_disk_gib=drafter_gib,
        sharded_disk_gib_per_rank=sharded_per_rank,
        disk_savings_gib_per_rank=savings,
        fits_460gib_free_nvme=(sharded_per_rank + 40.0 <= 460.0),
        expert_id_ranges=ranges,
    )
