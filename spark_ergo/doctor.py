"""Read-only preflight doctor for spark-ergo (offline topology/budget + live SSH host checks)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spark_ergo.budget import compute_profile_budget
from spark_ergo.config import validate_cluster_config
from spark_ergo.shard import compute_rank_shard_plan


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    remediation: str = ""


def validate_nodes_topology(nodes_cfg: dict[str, Any], expected_tp: int) -> list[CheckResult]:
    results: list[CheckResult] = []
    nodes = nodes_cfg.get("nodes", [])
    if len(nodes) < expected_tp:
        results.append(
            CheckResult(
                name="topology.node_count",
                ok=False,
                detail=f"Found {len(nodes)} nodes, profile requires tp_size={expected_tp}",
                remediation="Add all 4 DGX Spark nodes to config/nodes.json (see config/nodes.example.json).",
            )
        )
        return results

    results.append(
        CheckResult(
            name="topology.node_count",
            ok=True,
            detail=f"{len(nodes)} nodes configured (profile tp_size={expected_tp})",
        )
    )

    ranks = sorted(int(n["rank"]) for n in nodes[:expected_tp])
    expected_ranks = list(range(expected_tp))
    ranks_ok = ranks == expected_ranks
    results.append(
        CheckResult(
            name="topology.ranks",
            ok=ranks_ok,
            detail=f"ranks={ranks}" if ranks_ok else f"expected ranks {expected_ranks}, got {ranks}",
            remediation="" if ranks_ok else "Assign contiguous ranks 0..tp_size-1 in config/nodes.json.",
        )
    )

    heads = [n["name"] for n in nodes[:expected_tp] if n.get("head")]
    head_ok = len(heads) == 1
    results.append(
        CheckResult(
            name="topology.head_node",
            ok=head_ok,
            detail=f"head={heads[0]}" if head_ok else f"expected exactly 1 head node, got {heads}",
            remediation="" if head_ok else "Mark exactly one node with '\"head\": true'.",
        )
    )

    # Check bidirectional RoCE ring4 peering symmetry.
    by_rank = {int(n["rank"]): n for n in nodes[:expected_tp]}
    asym: list[str] = []
    for r, node in by_rank.items():
        peers = node.get("roce_peer_hcas", {})
        if expected_tp == 4 and len(peers) < 2:
            asym.append(f"rank {r} ({node['name']}) has only {len(peers)} RoCE peers (ring4 needs 2)")
        for peer_str, hcas in peers.items():
            peer_r = int(peer_str)
            if peer_r not in by_rank:
                asym.append(f"rank {r} references unknown peer rank {peer_r}")
                continue
            reverse_peers = by_rank[peer_r].get("roce_peer_hcas", {})
            if str(r) not in reverse_peers:
                asym.append(f"rank {r} -> {peer_r} missing reverse peer entry on rank {peer_r}")
            elif len(reverse_peers[str(r)]) != len(hcas):
                asym.append(
                    f"rank {r} <-> {peer_r} HCA count mismatch ({len(hcas)} vs {len(reverse_peers[str(r)])})"
                )

    results.append(
        CheckResult(
            name="topology.roce_symmetry",
            ok=(len(asym) == 0),
            detail="bidirectional dual-CX7 ring peers verified" if not asym else "; ".join(asym),
            remediation="" if not asym else "Run 'sparknet topology discover' and mirror peer HCAs in config/nodes.json.",
        )
    )
    return results


def run_offline_doctor(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    schema_errors = validate_cluster_config(cfg)
    results.append(
        CheckResult(
            name="config.schema",
            ok=(len(schema_errors) == 0),
            detail="cluster.json schema valid" if not schema_errors else "; ".join(schema_errors),
            remediation="" if not schema_errors else "Fix schema errors in config/cluster.json.",
        )
    )
    if schema_errors or profile_name not in cfg["profiles"]:
        if profile_name not in cfg.get("profiles", {}):
            results.append(
                CheckResult(
                    name="config.profile",
                    ok=False,
                    detail=f"Unknown profile '{profile_name}'",
                )
            )
        return results

    prof = cfg["profiles"][profile_name]
    budget = compute_profile_budget(cfg, profile_name)
    results.append(
        CheckResult(
            name="budget.container_limit",
            ok=budget.fits_container_limit,
            detail=(
                f"{budget.total_used_gib_per_rank:.2f}/{budget.container_limit_gib:.0f} GiB/rank "
                f"(free={budget.free_headroom_gib_per_rank:.2f} GiB, kv={budget.kv_pool_gib_per_rank:.1f} GiB)"
            ),
            remediation="" if budget.fits_container_limit else "Lower kv_pool_gib_per_rank or resident_expert_fraction.",
        )
    )
    results.extend(validate_nodes_topology(nodes_cfg, expected_tp=int(prof["tp_size"])))
    return results


def build_ssh_argv(nodes_cfg: dict[str, Any], node: dict[str, Any], remote_cmd: str, timeout_s: int = 10) -> list[str]:
    """Build SSH argv honoring optional per-node ssh_host and ssh_config (e.g. Tailscale aliases)."""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout_s}"]
    ssh_cfg = node.get("ssh_config")
    if ssh_cfg:
        cmd.extend(["-F", str(Path(ssh_cfg).expanduser())])
    if node.get("ssh_host"):
        target = str(node["ssh_host"])
    else:
        user = node.get("ssh_user") or nodes_cfg.get("ssh_user", "ubuntu")
        target = f"{user}@{node['management_ip']}"
    cmd.extend([target, remote_cmd])
    return cmd


def _ssh_probe(nodes_cfg: dict[str, Any], node: dict[str, Any], remote_cmd: str, timeout_s: int = 10) -> tuple[int, str]:
    proc = subprocess.run(
        build_ssh_argv(nodes_cfg, node, remote_cmd, timeout_s=timeout_s),
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    return proc.returncode, out


def run_live_doctor(
    cfg: dict[str, Any],
    nodes_cfg: dict[str, Any],
    profile_name: str,
    sharded_disk: bool = False,
) -> list[CheckResult]:
    """Read-only live SSH host checks across all Spark nodes for the selected profile."""
    results = run_offline_doctor(cfg, nodes_cfg, profile_name)
    if any(not r.ok for r in results):
        return results

    host = cfg["host"]
    prof = cfg["profiles"][profile_name]
    expected_page_size = int(prof.get("kernel_page_size", host["page_size"]))
    mem_saver_req = bool(prof.get("memory_saver_required", host["memory_saver_required"]))

    shard = compute_rank_shard_plan(cfg, profile_name)
    use_sharded = sharded_disk or ("local_model_shards" in prof)
    base_disk_gib = shard.sharded_disk_gib_per_rank if use_sharded else shard.unsharded_disk_gib
    required_disk_gib = int(base_disk_gib + 40)
    local_shards_base = prof.get("local_model_shards", "")

    ssh_user = nodes_cfg.get("ssh_user", "ubuntu")

    for node in nodes_cfg["nodes"][: int(prof["tp_size"])]:
        name = node["name"]
        rank = int(node["rank"])
        shard_marker_check = (
            f"echo STAGED=$(test -f \"{local_shards_base}/rank-{rank}/spark_ergo_tp_shard.json\" && echo 1 || echo 0); "
            if local_shards_base
            else "echo STAGED=0; "
        )
        probe_script = (
            "echo KERNEL=$(uname -r); "
            "echo PAGESIZE=$(getconf PAGESIZE); "
            "echo MEMSAV=$(lsmod | grep -c memory_saver || true); "
            "echo IBDEV=$(ls /dev/infiniband/uverbs* 2>/dev/null | wc -l); "
            "echo DOCKER=$(command -v docker >/dev/null 2>&1 && echo 1 || echo 0); "
            f"{shard_marker_check}"
            "echo FREEGIB=$(df -BG --output=avail $HOME | tail -n1 | tr -dc '0-9')"
        )
        target_label = node.get("ssh_host") or f"{ssh_user}@{node['management_ip']}"
        rc, out = _ssh_probe(nodes_cfg, node, probe_script)
        if rc != 0:
            results.append(
                CheckResult(
                    name=f"live.{name}.ssh",
                    ok=False,
                    detail=f"SSH failed to {target_label}: {out}",
                    remediation=f"Verify passwordless SSH to {target_label} and Tailscale/LAN reachability.",
                )
            )
            continue

        kv: dict[str, str] = {}
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()

        kernel = kv.get("KERNEL", "")
        pagesize = kv.get("PAGESIZE", "")
        memsav = int(kv.get("MEMSAV", "0") or 0)
        ibdev = int(kv.get("IBDEV", "0") or 0)
        docker_ok = kv.get("DOCKER", "0") == "1"
        staged_ok = kv.get("STAGED", "0") == "1"
        free_gib = int(kv.get("FREEGIB", "0") or 0)

        page_ok = (
            pagesize in ("4096", "65536")
            if (not mem_saver_req and expected_page_size == 4096)
            else pagesize == str(expected_page_size)
        )
        results.append(
            CheckResult(
                name=f"live.{name}.pagesize",
                ok=page_ok,
                detail=f"kernel={kernel}, pagesize={pagesize} (expected {expected_page_size})",
                remediation="" if page_ok else f"Select matching 4k/64k profile or boot {host['kernel_release']}.",
            )
        )
        results.append(
            CheckResult(
                name=f"live.{name}.memory_saver",
                ok=(memsav > 0 or not mem_saver_req),
                detail=f"memory_saver module entries={memsav} (required={mem_saver_req})",
                remediation="" if (memsav > 0 or not mem_saver_req) else "Install and load signed dgx-spark-memory-saver DKMS.",
            )
        )
        results.append(
            CheckResult(
                name=f"live.{name}.infiniband",
                ok=(ibdev >= 2),
                detail=f"uverbs devices={ibdev}",
                remediation="" if ibdev >= 2 else "Check ConnectX-7 RoCE HCAs and OFED/RDMA stack.",
            )
        )
        results.append(
            CheckResult(
                name=f"live.{name}.docker",
                ok=docker_ok,
                detail="docker installed" if docker_ok else "docker missing",
                remediation="" if docker_ok else "Install Docker + nvidia-container-toolkit.",
            )
        )
        if staged_ok:
            need_gib = 20
            disk_ok = free_gib >= need_gib
            disk_detail = f"shard already staged, free={free_gib} GiB (need >= {need_gib} GiB headroom)"
            disk_fix = "" if disk_ok else f"Free at least {need_gib - free_gib} GiB headroom on {name}."
        else:
            mode_tag = "sharded" if use_sharded else "unsharded"
            disk_ok = free_gib >= required_disk_gib
            disk_detail = f"free={free_gib} GiB (need >= {required_disk_gib} GiB {mode_tag} for {prof['model']})"
            disk_fix = (
                ""
                if disk_ok
                else f"Use per-rank TP4 sharding (--sharded-disk) or free {required_disk_gib - free_gib} GiB on {name}."
            )
        results.append(
            CheckResult(
                name=f"live.{name}.disk",
                ok=disk_ok,
                detail=disk_detail,
                remediation=disk_fix,
            )
        )
    return results
