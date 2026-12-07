#!/usr/bin/env python3
"""Show where a traced prefill step spends its GPU time.

Usage: parse_prefill_trace.py TRACE [TRACE ...] [--layers 64]

Reads Chrome traces written with SPARK_ERGO_PREFILL_TRACE (.json or .json.gz). Per trace it picks
the main compute stream, buckets every main-stream GPU op by kernel name and the record_function
tags open on the CPU thread at its launch, attributes every main-stream idle gap to the side-stream
op running during it (comm first) or to host_or_launch_gap, and checks that
sum(buckets) + sum(gaps) equals the wall time within 1%. Exit code 1 if any trace fails that check.

NCCL kernels bucket by name whatever tags are open: SendRecv (Ring-FP8 ReduceScatter hops) is
comm.moe_ring, AllGather comm.moe_ag, ReduceScatter comm.moe_rs, and AllReduce comm.wo_ar (comm.moe_ring
when launched inside the MoE block). Other collectives (custom AllReduce, SparkNet) are comm.moe_ag or
comm.moe_ring inside the MoE block, else comm.wo_ar.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from typing import Any

HOST_GAP = "host_or_launch_gap"
TOLERANCE = 0.01
GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_CATS = {"cuda_runtime", "cuda_driver"}
TAG_PREFIXES = ("dense.", "attn.", "comm.", "moe", "norm_residual")

COMM_RE = re.compile(
    r"nccl|sendrecv|allreduce|all_reduce|allgather|all_gather|reducescatter|reduce_scatter"
    r"|sparknet|oneshot|cross_device_reduce",
    re.I,
)
GATHER_RE = re.compile(r"allgather|all_gather", re.I)
NCCL_RULES = (
    (re.compile(r"nccl\w*sendrecv", re.I), "comm.moe_ring"),
    (re.compile(r"nccl\w*all_?gather", re.I), "comm.moe_ag"),
    (re.compile(r"nccl\w*reduce_?scatter", re.I), "comm.moe_rs"),
)
NCCL_AR_RE = re.compile(r"nccl\w*all_?reduce", re.I)
# ReLU^2 of the shared expert (torch clamp + pow). The shared output RMSNorm's square() is a
# pow_tensor_scalar too and lands here when launched outside a norm_residual tag.
SHARED_ACT_RE = re.compile(r"clamp_(?:min_)?scalar|pow_tensor_scalar")
ANCHOR_RE = re.compile(r"kernel_unified_attention|grouped_fp8_projection")
ATTN_RE = re.compile(r"unified_attention|flash_?attn|fmha|attention", re.I)
QUANT_RE = re.compile(r"quant|max_reduction|amax|absmax", re.I)
ROUTER_RE = re.compile(r"topk|sort|radix|scan|cumsum|histogram|bincount|rout|softmax|sigmoid|gemm|nvjet|cutlass|mma", re.I)
NORM_RE = re.compile(r"rms_?norm|layer_?norm", re.I)
NAME_RULES = (
    (re.compile(r"^Memcpy DtoD"), "memcpy_dtod"),
    (re.compile(r"scaled_fp8_quant"), "dense.quant"),
    (re.compile(r"_residual_norm_kernel"), "norm_residual"),
    (re.compile(r"fp8_b128_add_inplace|fp8_b128_final_rmsnorm_combine"), "moe.ring_compute"),
    (re.compile(r"grouped_(?:fp8_)?projection<\s*\d+\s*,\s*true"), "moe.up"),
    (re.compile(r"grouped_(?:fp8_)?projection<\s*\d+\s*,\s*false"), "moe.down"),
    (re.compile(r"decode_up|up_relu2"), "moe.up"),
    (re.compile(r"decode_down|down_scatter"), "moe.down"),
    (re.compile(r"rotate_(?:quant_permute_)?input"), "moe.rot"),
    (re.compile(r"pack_bf16_to_fp8|fp8_b128_add|combine_(?:compact_)?experts|_inv_rms"), "moe.pack_combine"),
    (re.compile(r"rotary|_rope|rope_|reshape_and_cache|concat_and_cache", re.I), "attn.rope_kv"),
)


def classify(name: str, chain: tuple[str, ...]) -> str:
    """Bucket one GPU op from its kernel name and the tags open at its launch (outermost first)."""
    tags = [t for t in chain if t.startswith(TAG_PREFIXES)]
    inner = tags[-1] if tags else ""
    in_moe = "moe" in tags
    for pattern, bucket in NCCL_RULES:
        if pattern.search(name):
            return bucket
    if NCCL_AR_RE.search(name):
        return "comm.moe_ring" if in_moe else "comm.wo_ar"
    for pattern, bucket in NAME_RULES:
        if pattern.search(name):
            return bucket
    if COMM_RE.search(name) or inner.startswith("comm."):
        if in_moe:
            return "comm.moe_ag" if GATHER_RE.search(name) or "comm.all_gather" in tags else "comm.moe_ring"
        return "comm.wo_ar"
    if ATTN_RE.search(name) or inner in ("attn.global", "attn.local"):
        return "attn.local" if "attn.local" in tags else "attn.global"
    if inner.startswith("dense."):
        return "dense.quant" if QUANT_RE.search(name) else inner
    if inner in ("attn.rope_kv", "norm_residual"):
        return inner
    if SHARED_ACT_RE.search(name):
        return "dense.shared_act"
    if in_moe:
        return "moe.router_sort" if ROUTER_RE.search(name) else "moe.pack_combine"
    return "norm_residual" if NORM_RE.search(name) else "other"


def load_events(path: str) -> list[dict[str, Any]]:
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        data = json.load(f)
    return data["traceEvents"] if isinstance(data, dict) else data


def launch_chains(events: list[dict[str, Any]]) -> dict[Any, tuple[str, ...]]:
    """Map each launch correlation id to the record_function names open on its CPU thread."""
    anns: dict[Any, list[dict]] = defaultdict(list)
    launches: dict[Any, list[dict]] = defaultdict(list)
    for e in events:
        if e.get("ph") != "X":
            continue
        key = (e.get("pid"), e.get("tid"))
        if e.get("cat") == "user_annotation":
            anns[key].append(e)
        elif e.get("cat") in LAUNCH_CATS and "correlation" in e.get("args", {}):
            launches[key].append(e)
    chains = {}
    for key, thread_launches in launches.items():
        opened = sorted(anns.get(key, ()), key=lambda a: (a["ts"], -a["dur"]))
        stack: list[dict] = []
        i = 0
        for launch in sorted(thread_launches, key=lambda e: e["ts"]):
            t = launch["ts"]
            while i < len(opened) and opened[i]["ts"] <= t:
                stack.append(opened[i])
                i += 1
            stack = [a for a in stack if a["ts"] + a["dur"] > t]
            chains[launch["args"]["correlation"]] = tuple(a["name"] for a in stack)
    return chains


def _gap_label(active: Counter) -> str:
    comm = sorted(label for label in active if label.startswith("comm."))
    if comm:
        return comm[0]
    return min(active) if active else HOST_GAP


def analyze(events: list[dict[str, Any]]) -> dict[str, Any]:
    chains = launch_chains(events)
    streams: dict[tuple, list[tuple[float, float, str, str]]] = defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in GPU_CATS:
            args = e.get("args", {})
            name = e.get("name", "")
            bucket = classify(name, chains.get(args.get("correlation"), ()))
            streams[(args.get("device"), args.get("stream"))].append((e["ts"], e["ts"] + e["dur"], bucket, name))
    if not streams:
        raise ValueError("trace has no GPU kernels")
    main = max(streams, key=lambda s: (any(ANCHOR_RE.search(op[3]) for op in streams[s]), len(streams[s])))
    side = {s: ops for s, ops in streams.items() if s != main and s[0] == main[0]}
    comm_streams = sorted((s for s, ops in side.items() if any(op[2].startswith("comm.") for op in ops)), key=str)

    busy: Counter = Counter()
    for t0, t1, bucket, _ in streams[main]:
        busy[bucket] += t1 - t0
    side_comm: Counter = Counter()
    points: list[tuple[float, int, str | None]] = []
    for t0, t1, _, _ in streams[main]:
        points += [(t0, 1, None), (t1, -1, None)]
    for ops in side.values():
        for t0, t1, bucket, _ in ops:
            points += [(t0, 1, bucket), (t1, -1, bucket)]
            if bucket.startswith("comm."):
                side_comm[bucket] += t1 - t0
    points.sort(key=lambda p: p[0])

    # Sweep: between consecutive boundaries the set of running ops is constant.
    gaps: Counter = Counter()
    active: Counter = Counter()
    main_on = 0
    comm_busy = overlap = 0.0
    prev = points[0][0]
    for t, delta, label in points:
        dt = t - prev
        if dt > 0:
            if any(lbl.startswith("comm.") for lbl in active):
                comm_busy += dt
                overlap += dt if main_on else 0.0
            if not main_on:
                gaps[_gap_label(active)] += dt
        if label is None:
            main_on += delta
        else:
            active[label] += delta
            if not active[label]:
                del active[label]
        prev = t

    wall = points[-1][0] - points[0][0]
    accounted = sum(busy.values()) + sum(gaps.values())
    return {
        "main_stream": main,
        "comm_streams": comm_streams,
        "wall_us": wall,
        "busy_us": dict(busy),
        "gap_us": dict(gaps),
        "side_comm_us": dict(side_comm),
        "comm_busy_us": comm_busy,
        "comm_overlap_us": overlap,
        "overlap_frac": overlap / comm_busy if comm_busy else 0.0,
        "conservation_err": abs(accounted - wall) / wall if wall else 0.0,
    }


def format_report(title: str, r: dict[str, Any], layers: int) -> str:
    wall = r["wall_us"]
    rows = sorted(r["busy_us"].items(), key=lambda kv: -kv[1])
    rows += [(f"exposed: {k}", v) for k, v in sorted(r["gap_us"].items(), key=lambda kv: -kv[1])]
    comm = ", ".join(str(s[1]) for s in r["comm_streams"]) or "none"
    lines = [
        f"## {title}",
        "",
        f"main stream {r['main_stream'][1]} (device {r['main_stream'][0]}), comm streams: {comm}, "
        f"wall {wall / 1e3:.3f} ms, {layers} layers",
        "",
        "| bucket | ms | ms/layer | % wall |",
        "|---|---:|---:|---:|",
    ]
    for name, us in rows:
        lines.append(f"| {name} | {us / 1e3:.3f} | {us / 1e3 / layers:.4f} | {100 * us / wall:.1f} |")
    lines.append(f"| **wall** | {wall / 1e3:.3f} | {wall / 1e3 / layers:.4f} | 100.0 |")
    exposed = r["comm_busy_us"] - r["comm_overlap_us"]
    per_bucket = ", ".join(f"{k} {v / 1e3:.3f} ms" for k, v in sorted(r["side_comm_us"].items()))
    accounted = sum(r["busy_us"].values()) + sum(r["gap_us"].values())
    verdict = "OK" if r["conservation_err"] <= TOLERANCE else "FAIL"
    lines += [
        "",
        f"comm streams: busy {r['comm_busy_us'] / 1e3:.3f} ms ({per_bucket or 'none'}), overlapped with "
        f"main {r['comm_overlap_us'] / 1e3:.3f} ms ({100 * r['overlap_frac']:.1f}%), exposed {exposed / 1e3:.3f} ms",
        f"conservation: buckets + gaps {accounted / 1e3:.3f} ms vs wall {wall / 1e3:.3f} ms, "
        f"error {100 * r['conservation_err']:.2f}% {verdict}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize prefill Chrome traces per bucket.")
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--layers", type=int, default=64)
    args = ap.parse_args(argv)
    ok = True
    for path in args.traces:
        r = analyze(load_events(path))
        print(format_report(path, r, args.layers) + "\n")
        ok = ok and r["conservation_err"] <= TOLERANCE
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
