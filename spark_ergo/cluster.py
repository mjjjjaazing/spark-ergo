"""Safe read-only cluster status and ordered bring-up planner for spark-ergo."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any

from spark_ergo.doctor import build_ssh_argv
from spark_ergo.render import render_cluster_plan
from spark_ergo.shard import compute_rank_shard_plan

DEFAULT_PROTECTED_CONTAINERS = ("prod-vllm",)


def protected_container_prefixes() -> tuple[str, ...]:
    """Return container name prefixes that must not be clobbered on port 8000."""
    raw = os.environ.get("SPARK_ERGO_PROTECTED_CONTAINERS", "").strip()
    if not raw:
        return DEFAULT_PROTECTED_CONTAINERS
    return tuple(p.strip() for p in raw.split(",") if p.strip())


@dataclass(frozen=True)
class NodeStatus:
    node: str
    rank: int
    management_ip: str
    reachable: bool
    containers: list[str]
    port_8000_busy: bool
    protected_conflict: list[str]
    error: str = ""


def detect_protected_conflicts(
    container_names: list[str],
    protected: tuple[str, ...] | None = None,
) -> list[str]:
    """Return any running production containers that must not be clobbered."""
    prefixes = protected_container_prefixes() if protected is None else protected
    conflicts: list[str] = []
    for name in container_names:
        base = name.split(":", 1)[0].strip()
        if any(base == p or base.startswith(p + "-") for p in prefixes):
            conflicts.append(name)
    return conflicts


def probe_cluster_status(nodes_cfg: dict[str, Any], tp_size: int) -> list[NodeStatus]:
    """Read-only SSH probe across configured ranks; never mutates containers."""
    statuses: list[NodeStatus] = []
    probe_cmd = (
        "echo CONTAINERS=$(docker ps --format '{{.Names}}:{{.Image}}' 2>/dev/null | tr '\\n' ','); "
        "echo PORT8000=$(ss -tln 2>/dev/null | grep -cE ':(8000|8888|18080) ' || true)"
    )

    for node in nodes_cfg["nodes"][:tp_size]:
        ip = node["management_ip"]
        proc = subprocess.run(
            build_ssh_argv(nodes_cfg, node, probe_cmd, timeout_s=6),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            statuses.append(
                NodeStatus(
                    node=node["name"],
                    rank=int(node["rank"]),
                    management_ip=ip,
                    reachable=False,
                    containers=[],
                    port_8000_busy=False,
                    protected_conflict=[],
                    error=(proc.stderr or proc.stdout or "ssh error").strip(),
                )
            )
            continue

        containers: list[str] = []
        port_busy = False
        for line in proc.stdout.splitlines():
            if line.startswith("CONTAINERS="):
                raw = line.split("=", 1)[1].strip(",")
                containers = [c for c in raw.split(",") if c]
            elif line.startswith("PORT8000="):
                port_busy = int(line.split("=", 1)[1].strip() or "0") > 0

        statuses.append(
            NodeStatus(
                node=node["name"],
                rank=int(node["rank"]),
                management_ip=ip,
                reachable=True,
                containers=containers,
                port_8000_busy=port_busy,
                protected_conflict=detect_protected_conflicts(containers),
            )
        )
    return statuses


def build_bringup_plan(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    image: str | None = None,
) -> dict[str, Any]:
    """Build an ordered, read-only bring-up checklist for 4x DGX Sparks."""
    shard = compute_rank_shard_plan(cfg, profile_name)
    ranks = render_cluster_plan(cfg, nodes_cfg, profile_name, image=image)
    head_ip = next(r["management_ip"] for r in ranks if r["head"])

    return {
        "profile": profile_name,
        "head_ip": head_ip,
        "sharded_disk_gib_per_rank": round(shard.sharded_disk_gib_per_rank, 2),
        "unsharded_disk_gib": round(shard.unsharded_disk_gib, 2),
        "steps": [
            {
                "step": 1,
                "name": "preflight-doctor",
                "command": f"./bin/spark-ergo doctor --profile {profile_name} --live --sharded-disk",
            },
            {
                "step": 2,
                "name": "verify-no-production-conflict",
                "command": f"./bin/spark-ergo cluster status --profile {profile_name}",
                "note": "Refuses to proceed if a protected container (SPARK_ERGO_PROTECTED_CONTAINERS) is live on port 8000 until explicitly stopped.",
            },
            {
                "step": 3,
                "name": "stage-per-rank-shards",
                "note": (
                    f"Stage {shard.local_experts_per_rank}/{shard.total_experts} local experts per rank "
                    f"({shard.sharded_disk_gib_per_rank:.1f} GiB/node instead of {shard.unsharded_disk_gib:.1f} GiB/node)."
                ),
                "expert_ranges": {f"rank-{i}": list(rng) for i, rng in enumerate(shard.expert_id_ranges)},
            },
            {
                "step": 4,
                "name": "launch-ranks",
                "commands": {f"{r['node']}-r{r['rank']}": r["shell"] for r in ranks},
            },
            {
                "step": 5,
                "name": "run-quality-gate",
                "command": (
                    f"./bin/spark-ergo eval --base-url http://{head_ip}:8000 "
                    f"--model amazon-ergo-{profile_name} "
                    f"--output manifests/evals/{profile_name}-baseline.json"
                ),
            },
        ],
    }
