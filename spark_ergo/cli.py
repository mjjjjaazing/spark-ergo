"""CLI entry point for spark-ergo."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from spark_ergo.budget import compute_profile_budget
from spark_ergo.cluster import build_bringup_plan, probe_cluster_status
from spark_ergo.config import (
    DEFAULT_CLUSTER_CONFIG,
    REPO_ROOT,
    load_cluster_config,
    load_json,
    validate_cluster_config,
)
from spark_ergo.doctor import run_live_doctor, run_offline_doctor
from spark_ergo.ergoq_sharder import shard_ergoq_checkpoint
from spark_ergo.eval_gate import DEFAULT_QUALITY_SUITE, run_quality_gate
from spark_ergo.render import render_cluster_plan
from spark_ergo.shard import compute_rank_shard_plan

DEFAULT_NODES_LOCAL = REPO_ROOT / "config" / "nodes.json"
DEFAULT_NODES_EXAMPLE = REPO_ROOT / "config" / "nodes.example.json"


def _resolve_nodes_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    return DEFAULT_NODES_LOCAL if DEFAULT_NODES_LOCAL.exists() else DEFAULT_NODES_EXAMPLE


def cmd_validate(cfg_path: Path) -> int:
    cfg = load_cluster_config(cfg_path)
    errors = validate_cluster_config(cfg)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    all_ok = True
    for name in cfg["profiles"]:
        b = compute_profile_budget(cfg, name)
        status = "OK" if b.fits_container_limit else "OVER"
        if not b.fits_container_limit:
            all_ok = False
        print(
            f"[{status}] {name:24s} used={b.total_used_gib_per_rank:6.2f}/{b.container_limit_gib:.0f} GiB/rank "
            f"(free={b.free_headroom_gib_per_rank:5.2f} GiB)  kv={b.kv_pool_gib_per_rank:4.1f} GiB "
            f"({b.full_1m_contexts_held:.2f}x 1M)  roofline={b.raw_decode_roofline_tok_s:5.1f} tok/s (pre-DSpark)"
        )
    return 0 if all_ok else 1


def cmd_budget(cfg_path: Path, profile: str | None, as_json: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    names = [profile] if profile else list(cfg["profiles"].keys())
    budgets = [compute_profile_budget(cfg, n) for n in names]

    if as_json:
        print(json.dumps([asdict(b) for b in budgets], indent=2))
        return 0

    header = (
        f"{'Profile':24s} {'Phase':18s} {'Wt/rk':>7s} {'Dft/rk':>6s} {'KV/rk':>6s} "
        f"{'Ovh/rk':>6s} {'Free':>6s} {'1M ctx':>7s} {'256K':>6s} {'Roofline':>10s}"
    )
    print(header)
    print("-" * len(header))
    for b in budgets:
        print(
            f"{b.profile:24s} {b.phase:18s} "
            f"{b.resident_weights_gib_per_rank:6.1f}G "
            f"{b.drafter_gib_per_rank:5.2f}G "
            f"{b.kv_pool_gib_per_rank:5.1f}G "
            f"{b.runtime_overhead_gib_per_rank:5.1f}G "
            f"{b.free_headroom_gib_per_rank:5.1f}G "
            f"{b.full_1m_contexts_held:6.2f}x "
            f"{b.full_256k_contexts_held:5.1f}x "
            f"{b.raw_decode_roofline_tok_s:6.1f} t/s"
        )
    return 0


def cmd_doctor(cfg_path: Path, nodes_path: Path | None, profile: str | None, live: bool, sharded_disk: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    resolved_nodes = _resolve_nodes_path(nodes_path)
    nodes_cfg = load_json(resolved_nodes)
    prof_name = profile or cfg["default_profile"]

    print(f"Doctor profile={prof_name} nodes={resolved_nodes} mode={'live' if live else 'offline'}")
    results = (
        run_live_doctor(cfg, nodes_cfg, prof_name, sharded_disk=sharded_disk)
        if live
        else run_offline_doctor(cfg, nodes_cfg, prof_name)
    )
    ok = True
    for r in results:
        tag = "PASS" if r.ok else "FAIL"
        if not r.ok:
            ok = False
        print(f"  [{tag}] {r.name:28s} {r.detail}")
        if not r.ok and r.remediation:
            print(f"         fix: {r.remediation}")
    return 0 if ok else 1


def cmd_render(
    cfg_path: Path,
    nodes_path: Path | None,
    profile: str | None,
    image: str | None,
    as_json: bool,
) -> int:
    cfg = load_cluster_config(cfg_path)
    resolved_nodes = _resolve_nodes_path(nodes_path)
    nodes_cfg = load_json(resolved_nodes)
    prof_name = profile or cfg["default_profile"]

    plan = render_cluster_plan(cfg, nodes_cfg, prof_name, image=image)
    if as_json:
        print(json.dumps(plan, indent=2))
        return 0

    for item in plan:
        role = "HEAD" if item["head"] else "WORKER"
        print(f"# Rank {item['rank']} ({item['node']} @ {item['management_ip']}, {role})")
        print(item["shell"])
        print()
    return 0


def cmd_eval(
    base_url: str,
    model: str,
    suite_path: Path,
    reference_path: Path | None,
    output_path: Path | None,
    no_determinism: bool,
    api_key: str,
) -> int:
    report = run_quality_gate(
        base_url=base_url,
        model=model,
        suite_path=suite_path,
        reference_path=reference_path,
        check_determinism=not no_determinism,
        api_key=api_key,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    status = "PASS" if s["gate_passed"] else "FAIL"
    print(
        f"[{status}] {report['suite_name']} model={model} "
        f"cases={s['cases_passed']}/{s['cases_total']} "
        f"tool={s['tool_pass_rate']:.0%} det_diffs={s['determinism_diffs']}"
    )
    if s["mean_kl"] is not None:
        print(
            f"       KL vs ref: mean_kl={s['mean_kl']:.4f} "
            f"top1={s['top1_agreement']:.2%} ({s['aligned_kl_tokens']} tokens)"
        )
    for r in report["results"]:
        tag = "OK" if r["passed"] else "FAIL"
        print(f"  [{tag}] {r['id']:24s} ({r['domain']:17s}) det={r['deterministic']} {r['detail']}")
    return 0 if s["gate_passed"] else 1


def cmd_shard_plan(cfg_path: Path, profile: str | None, as_json: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    names = [profile] if profile else list(cfg["profiles"].keys())
    plans = [compute_rank_shard_plan(cfg, n) for n in names]
    if as_json:
        print(json.dumps([asdict(p) for p in plans], indent=2))
        return 0
    header = f"{'Profile':24s} {'Unsharded':>10s} {'Sharded/rk':>11s} {'Saved/rk':>9s} {'Exp/rk':>7s} {'Fits 460G?':>11s}"
    print(header)
    print("-" * len(header))
    for p in plans:
        print(
            f"{p.profile:24s} {p.unsharded_disk_gib:9.1f}G {p.sharded_disk_gib_per_rank:10.1f}G "
            f"{p.disk_savings_gib_per_rank:8.1f}G {p.local_experts_per_rank:3d}/{p.total_experts:<3d} "
            f"{'YES' if p.fits_460gib_free_nvme else 'NO':>11s}"
        )
    return 0


def cmd_cluster(
    cfg_path: Path,
    nodes_path: Path | None,
    profile: str | None,
    action: str,
    image: str | None,
    as_json: bool,
) -> int:
    cfg = load_cluster_config(cfg_path)
    resolved_nodes = _resolve_nodes_path(nodes_path)
    nodes_cfg = load_json(resolved_nodes)
    prof_name = profile or cfg["default_profile"]

    if action == "plan":
        plan = build_bringup_plan(cfg, nodes_cfg, prof_name, image=image)
        if as_json:
            print(json.dumps(plan, indent=2))
            return 0
        print(f"Bring-up plan for {prof_name} (head={plan['head_ip']}, sharded={plan['sharded_disk_gib_per_rank']} GiB/rank):")
        for st in plan["steps"]:
            print(f"  {st['step']}. {st['name']}")
            if "command" in st:
                print(f"     $ {st['command']}")
            if "note" in st:
                print(f"     note: {st['note']}")
        return 0

    statuses = probe_cluster_status(nodes_cfg, tp_size=int(cfg["profiles"][prof_name]["tp_size"]))
    if as_json:
        print(json.dumps([asdict(s) for s in statuses], indent=2))
    else:
        for s in statuses:
            if not s.reachable:
                print(f"  [DOWN] {s.node} (r{s.rank} @ {s.management_ip}): {s.error}")
            else:
                conflict = f" CONFLICT={s.protected_conflict}" if s.protected_conflict else ""
                print(
                    f"  [UP]   {s.node} (r{s.rank} @ {s.management_ip}): "
                    f"port8000={'busy' if s.port_8000_busy else 'free'} containers={s.containers}{conflict}"
                )
    has_conflict = any(s.protected_conflict or not s.reachable for s in statuses)
    return 1 if has_conflict else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spark-ergo", description="4x DGX Spark recipe tools for Amazon Ergo")
    p.add_argument(
        "--cluster-config",
        type=Path,
        default=DEFAULT_CLUSTER_CONFIG,
        help="Path to cluster.json",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Validate cluster.json schema and per-rank memory budgets")

    p_budget = sub.add_parser("budget", help="Print per-rank memory, KV, and bandwidth roofline table")
    p_budget.add_argument("--profile", default=None, help="Inspect a single profile")
    p_budget.add_argument("--json", action="store_true", help="Emit JSON")

    p_doc = sub.add_parser("doctor", help="Run read-only preflight checks (offline or --live SSH)")
    p_doc.add_argument("--profile", default=None, help="Profile to validate (default from cluster.json)")
    p_doc.add_argument("--nodes", type=Path, default=None, help="Node map JSON (default config/nodes.json or example)")
    p_doc.add_argument("--live", action="store_true", help="Run read-only SSH probes on all cluster nodes")
    p_doc.add_argument("--sharded-disk", action="store_true", help="Check free disk against per-rank EP4 sharded size")

    p_ren = sub.add_parser("render", help="Render deterministic per-rank docker run + serving commands")
    p_ren.add_argument("--profile", default=None, help="Profile to render (default from cluster.json)")
    p_ren.add_argument("--nodes", type=Path, default=None, help="Node map JSON")
    p_ren.add_argument("--image", default=None, help="Override container image tag")
    p_ren.add_argument("--json", action="store_true", help="Emit JSON")

    p_eval = sub.add_parser("eval", help="Run quality, tool-calling, determinism, and KL gate against an endpoint")
    p_eval.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000)")
    p_eval.add_argument("--model", required=True, help="Served model name")
    p_eval.add_argument("--suite", type=Path, default=DEFAULT_QUALITY_SUITE, help="Quality suite JSON path")
    p_eval.add_argument("--reference", type=Path, default=None, help="Reference eval JSON for token-level KL comparison")
    p_eval.add_argument("--output", type=Path, default=None, help="Write immutable JSON manifest to path")
    p_eval.add_argument("--no-determinism", action="store_true", help="Skip second temp=0 pass")
    p_eval.add_argument("--api-key", default="EMPTY", help="Bearer token")

    p_shard = sub.add_parser("shard-plan", help="Compute per-rank EP4/TP4 disk sharding savings")
    p_shard.add_argument("--profile", default=None, help="Inspect a single profile")
    p_shard.add_argument("--json", action="store_true", help="Emit JSON")

    p_ergoq = sub.add_parser("shard-ergoq", help="Stream-split an ergoq-1 EXL3 checkpoint into per-rank EP dirs")
    p_ergoq.add_argument("--src", type=Path, required=True, help="Source ergoq-1 snapshot directory")
    p_ergoq.add_argument("--out", type=Path, required=True, help="Output root directory (creates rank-0..rank-N)")
    p_ergoq.add_argument("--tp-size", type=int, default=4, help="Number of EP/TP ranks (default 4)")
    p_ergoq.add_argument("--num-experts", type=int, default=256, help="Total routed experts per layer (default 256)")

    p_cl = sub.add_parser("cluster", help="Safe read-only cluster status and ordered bring-up plan")
    p_cl.add_argument("action", choices=["status", "plan"], help="Cluster sub-action")
    p_cl.add_argument("--profile", default=None, help="Profile to inspect")
    p_cl.add_argument("--nodes", type=Path, default=None, help="Node map JSON")
    p_cl.add_argument("--image", default=None, help="Override image tag")
    p_cl.add_argument("--json", action="store_true", help="Emit JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        return cmd_validate(args.cluster_config)
    if args.command == "budget":
        return cmd_budget(args.cluster_config, args.profile, args.json)
    if args.command == "doctor":
        return cmd_doctor(args.cluster_config, args.nodes, args.profile, args.live, args.sharded_disk)
    if args.command == "render":
        return cmd_render(args.cluster_config, args.nodes, args.profile, args.image, args.json)
    if args.command == "eval":
        return cmd_eval(
            args.base_url,
            args.model,
            args.suite,
            args.reference,
            args.output,
            args.no_determinism,
            args.api_key,
        )
    if args.command == "shard-plan":
        return cmd_shard_plan(args.cluster_config, args.profile, args.json)
    if args.command == "shard-ergoq":
        stats = shard_ergoq_checkpoint(
            args.src,
            args.out,
            tp_size=args.tp_size,
            num_experts=args.num_experts,
        )
        print(
            f"Sharded {stats.source_files} files ({stats.total_input_bytes / (1024**3):.2f} GiB) -> "
            + ", ".join(
                f"rank-{r}={b / (1024**3):.2f} GiB ({e} experts)"
                for r, (b, e) in enumerate(zip(stats.per_rank_bytes, stats.experts_per_rank))
            )
        )
        return 0
    if args.command == "cluster":
        return cmd_cluster(args.cluster_config, args.nodes, args.profile, args.action, args.image, args.json)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
