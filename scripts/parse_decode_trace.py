#!/usr/bin/env python3
"""Show where a traced c=1 decode window spends its GPU time, per rank and across ranks.

Usage: parse_decode_trace.py PATH [PATH ...] [--json-out FILE]

PATH is a SPARK_ERGO_DECODE_TRACE directory (reads every r{rank}_trace.json[.gz] and
r{rank}_cadence.jsonl in it) or individual trace files (cadence is read from the same directory).

Per rank: picks the device's main stream (most kernel time) and assigns each GPU op a phase from the
`ergo.*` record_function open at its launch (graph kernels inherit their cudaGraphLaunch's tags):
ergo.target_forward, ergo.sample (logits), ergo.rejection_sampler, ergo.propose (DSpark). The GPU runs
~2 steps behind the host, so the profiler's warmup steps leave kernels with no tagged launch; each such
graph replay takes the phase of the tagged replay with the most kernel names in common, each eager
kernel the majority phase of tagged eager kernels with its name. A step is one contiguous run of target
kernels on the main stream, so wall / steps is the GPU cadence.

Target kernels are bucketed by name plus their position in the layer (prep -> pre_attn -> attention ->
wo -> post_wo -> mlp -> moe -> moe_routed -> combine), because the same FP8 GEMM serves QKV/WO, the
dense MLP and the shared expert: GEMMs after the WO reduce are shared_expert, except the GEMM (plus its
split-K reduce) right before top-k gating, which is the router gate. DSpark kernels split at the last
GEMM before the first attention (fc + context KV before it), the longest GEMM after the last attention
(lm head) and the Markov tail after it. Main-stream idle time goes to the side-stream op
running during it (comm first), else intra_graph_gap when both neighbours belong to the same graph
launch, else host_inter_launch_gap. As in parse_prefill_trace.py, sum(busy) + sum(gaps) must equal the
wall time within 1%; exit code 1 otherwise.

With several ranks, collectives are keyed by (step counted from the trace end, ordinal in the step):
every rank's trace ends after the same step, but starts are clipped differently. Only steps where every
rank has the modal collective count are matched; each rank's clock offset is the median of
(end_r - end_ref), since collectives end together. Per-step numbers divide by the matched steps. After alignment, per collective the last
arrival gates everyone: wait_r = last_start - start_r, transfer = mean end - last_start.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_prefill_trace as ppt  # noqa: E402  (load_events, launch_chains, GPU_CATS, TOLERANCE)

TOLERANCE = ppt.TOLERANCE
BUCKETS = (
    "routed_moe", "shared_expert", "router", "expert_norm_combine", "comm_moe", "comm_wo_small",
    "attn_qkv_wo_gemm", "attn_kernel", "attn_norms_rope_kv", "target_lm_head_gather", "rejection_sampler",
    "dspark_fc_kv", "dspark_layers", "dspark_lm_head", "dspark_markov", "dspark_comm",
    "intra_graph_gap", "host_inter_launch_gap", "other",
)
COMM_BUCKETS = ("comm_moe", "comm_wo_small", "dspark_comm")
INTRA_GAP, HOST_GAP = "intra_graph_gap", "host_inter_launch_gap"

COMM_RE = re.compile(ppt.COMM_RE.pattern + r"|one_?shot|two_?shot|multimem|custom_?a(?:ll)?r", re.I)
ROPE_KV_RE = re.compile(r"rotary|rope|reshape_and_cache|concat_and_cache|kv_cache|qk_norm|heads_rms_norm", re.I)
ATTN_RE = re.compile(r"attention|flash_?attn|fmha|attn_fwd", re.I)
COMBINE_RE = re.compile(r"inv_rms|combine_experts|pack_bf16|fp8_b128", re.I)
ROUTED_RE = re.compile(r"mgemm|moe|decode_up|decode_down|up_relu2|down_scatter|worklist|grouped_(?:fp8_)?projection"
                       r"|rotate_(?:quant_permute_)?input|mixedk|expert", re.I)
SHARED_RE = re.compile(r"shared", re.I)
ROUTER_RE = re.compile(r"topk|top_k|gating|sort|radix|softmax|sigmoid|router|routing|bincount|histogram|cumsum", re.I)
NORM_RE = re.compile(r"rms_?norm|layer_?norm|norm_kernel", re.I)
MATMUL_RE = re.compile(r"gemm|gemv|nvjet|cutlass|xmma|mma|matmul|exl3", re.I)
GEMM_RE = re.compile(MATMUL_RE.pattern + r"|splitk|quant|amax", re.I)
MARKOV_RE = re.compile(r"markov|argmax|gumbel|sampl|confidence|softmax|topk|top_k|multinomial|exponential", re.I)

PHASES = (("ergo.propose", "dspark"), ("ergo.rejection_sampler", "rejection"),
          ("ergo.sample", "lm_head"), ("ergo.target_forward", "target"))
GEMM_BY_STATE = {"prep": "attn_qkv_wo_gemm", "pre_attn": "attn_qkv_wo_gemm", "wo": "attn_qkv_wo_gemm",
                 "post_wo": "shared_expert", "mlp": "shared_expert", "moe": "shared_expert",
                 "moe_routed": "shared_expert"}
# Unnamed kernels (copies, torch norm/activation pieces) belong to the region they run in; step prep is other.
DEFAULT_BY_STATE = {"prep": "other", "pre_attn": "attn_norms_rope_kv", "wo": "attn_kernel",
                    "post_wo": "attn_norms_rope_kv", "mlp": "shared_expert", "moe": "shared_expert",
                    "moe_routed": "routed_moe"}


def phase_of(chain: tuple[str, ...]) -> str:
    for tag, phase in PHASES:
        if tag in chain:
            return phase
    return "none"


def target_bucket(name: str, state: str) -> tuple[str, str]:
    """Bucket one target-graph kernel given the layer position; return (bucket, next state)."""
    in_moe = state in ("moe", "moe_routed")
    started = "pre_attn" if state == "prep" else state
    if COMM_RE.search(name):
        if in_moe:
            return "comm_moe", state
        # WO reduce -> MLP input; a dense MLP's reduce (no router seen) ends the layer
        return "comm_wo_small", {"wo": "post_wo", "mlp": "pre_attn"}.get(started, started)
    if ROPE_KV_RE.search(name):
        return "attn_norms_rope_kv", started
    if ATTN_RE.search(name):
        return "attn_kernel", "wo"
    if COMBINE_RE.search(name):
        return "expert_norm_combine", ("pre_attn" if "combine" in name.lower() else state)
    if ROUTER_RE.search(name):
        return "router", "moe"
    if ROUTED_RE.search(name):
        return "routed_moe", "moe_routed"
    if SHARED_RE.search(name):
        return "shared_expert", state
    if NORM_RE.search(name):
        return ("expert_norm_combine" if in_moe else "attn_norms_rope_kv"), started
    if GEMM_RE.search(name):
        if state == "moe_routed" and re.search(r"quant|amax", name, re.I):
            return "routed_moe", state
        return GEMM_BY_STATE[state], {"prep": "pre_attn", "post_wo": "mlp"}.get(state, state)
    return DEFAULT_BY_STATE[state], state


def mark_router_gate(seg: list[dict[str, Any]], k: int) -> None:
    """seg[k] is top-k gating: the GEMM right before it (after any split-K reduce) is the router gate."""
    j = k - 1
    while j >= 0 and re.search(r"splitk", seg[j]["name"], re.I) and seg[j]["bucket"] == "shared_expert":
        seg[j]["bucket"] = "router"
        j -= 1
    if j >= 0 and MATMUL_RE.search(seg[j]["name"]) and seg[j]["bucket"] == "shared_expert":
        seg[j]["bucket"] = "router"


def dspark_buckets(ops: list[dict[str, Any]]) -> list[str]:
    """Bucket one contiguous DSpark segment: fc/KV | layers | lm head | Markov tail; comm anywhere.

    Layers start at the first layer's QKV GEMM (the last GEMM before the first attention, when an fc GEMM
    precedes it); the lm head is the longest GEMM after the last attention; everything after it is Markov.
    """
    names = [op["name"] for op in ops]
    comm = [bool(COMM_RE.search(n)) for n in names]
    attns = [i for i, n in enumerate(names) if ATTN_RE.search(n) and not comm[i]]
    mms = [i for i, n in enumerate(names) if MATMUL_RE.search(n) and not comm[i]]
    first, last = (attns[0], attns[-1]) if attns else (len(names), -1)
    before = [i for i in mms if i < first]
    layer_start = before[-1] if len(before) > 1 else first
    after = [i for i in mms if i > last]
    lm_head = max(after, key=lambda i: (ops[i]["end"] - ops[i]["ts"], i)) if after else len(names)
    out = []
    for i in range(len(names)):
        if comm[i]:
            out.append("dspark_comm")
        elif i > lm_head:
            out.append("dspark_markov")
        elif i == lm_head:
            out.append("dspark_lm_head")
        else:
            out.append("dspark_fc_kv" if i < layer_start else "dspark_layers")
    return out


SIMPLE = {"lm_head": "target_lm_head_gather", "rejection": "rejection_sampler", "none": "other"}


def classify_main(ops: list[dict[str, Any]]) -> list[tuple[float, str]]:
    """Set op["bucket"] on the time-sorted main-stream ops; return the target state timeline."""
    timeline: list[tuple[float, str]] = []
    i = 0
    while i < len(ops):
        j = i
        while j < len(ops) and ops[j]["phase"] == ops[i]["phase"]:
            j += 1
        seg, phase = ops[i:j], ops[i]["phase"]
        if phase == "target":
            state = "prep"
            for k, op in enumerate(seg):
                timeline.append((op["ts"], state))
                op["bucket"], state = target_bucket(op["name"], state)
                if op["bucket"] == "router" and ROUTER_RE.search(op["name"]):
                    mark_router_gate(seg, k)
        elif phase == "dspark":
            for op, b in zip(seg, dspark_buckets(seg)):
                op["bucket"] = b
        else:
            for op in seg:
                op["bucket"] = SIMPLE[phase]
        i = j
    return timeline


def classify_side(op: dict[str, Any], timeline: list[tuple[float, str]]) -> str:
    phase, name = op["phase"], op["name"]
    if phase == "target":
        k = bisect.bisect_right(timeline, (op["ts"], "~")) - 1
        return target_bucket(name, timeline[k][1] if k >= 0 else "prep")[0]
    if phase == "dspark":
        return "dspark_comm" if COMM_RE.search(name) else "dspark_markov" if MARKOV_RE.search(name) else "dspark_layers"
    return SIMPLE[phase]


def _gap_label(active: Counter, prev_corr: Any, next_corr: Any) -> str:
    if active:
        comm = sorted(b for b in active if b in COMM_BUCKETS)
        return comm[0] if comm else min(active)
    return INTRA_GAP if prev_corr is not None and prev_corr == next_corr else HOST_GAP


def gpu_ops(events: list[dict[str, Any]]) -> dict[tuple, list[dict[str, Any]]]:
    chains = ppt.launch_chains(events)
    streams: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ppt.GPU_CATS:
            args = e.get("args", {})
            corr = args.get("correlation")
            streams[(args.get("device"), args.get("stream"))].append({
                "ts": e["ts"], "end": e["ts"] + e["dur"], "name": e.get("name", ""), "corr": corr,
                "phase": phase_of(chains.get(corr, ())),
            })
    for ops in streams.values():
        ops.sort(key=lambda op: op["ts"])
    infer_phases([op for ops in streams.values() for op in ops])
    return streams


def infer_phases(ops: list[dict[str, Any]]) -> None:
    """Give untagged ops (warmup steps: launches outside the trace) the phase of matching tagged ops."""
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for op in ops:
        if op["corr"] is not None:
            groups[op["corr"]].append(op)
    graphs = [(Counter(op["name"] for op in g), g[0]["phase"]) for g in groups.values()
              if len(g) > 1 and g[0]["phase"] != "none"]
    eager: dict[str, Counter] = defaultdict(Counter)
    for g in groups.values():
        if len(g) == 1 and g[0]["phase"] != "none":
            eager[g[0]["name"]][g[0]["phase"]] += 1
    for g in groups.values():
        if g[0]["phase"] != "none":
            continue
        if len(g) > 1 and graphs:
            names = Counter(op["name"] for op in g)
            phase = max(graphs, key=lambda t: sum((t[0] & names).values()))[1]
        elif len(g) == 1 and g[0]["name"] in eager:
            phase = eager[g[0]["name"]].most_common(1)[0][0]
        else:
            continue
        for op in g:
            op["phase"] = phase


def step_starts(ops: list[dict[str, Any]]) -> list[float]:
    """Start time of each contiguous run of target kernels (one decode step) on the main stream."""
    return [op["ts"] for k, op in enumerate(ops) if op["phase"] == "target" and (k == 0 or ops[k - 1]["phase"] != "target")]


def analyze(events: list[dict[str, Any]]) -> dict[str, Any]:
    streams = gpu_ops(events)
    if not streams:
        raise ValueError("trace has no GPU kernels")
    main = max(streams, key=lambda s: sum(op["end"] - op["ts"] for op in streams[s]))
    timeline = classify_main(streams[main])
    side = {s: ops for s, ops in streams.items() if s != main and s[0] == main[0]}
    for ops in side.values():
        for op in ops:
            op["bucket"] = classify_side(op, timeline)

    busy: Counter = Counter()
    side_busy: Counter = Counter()
    points: list[tuple[float, int, str | None, Any]] = []
    for op in streams[main]:
        busy[op["bucket"]] += op["end"] - op["ts"]
        points += [(op["ts"], 1, None, op["corr"]), (op["end"], -1, None, op["corr"])]
    for ops in side.values():
        for op in ops:
            side_busy[op["bucket"]] += op["end"] - op["ts"]
            points += [(op["ts"], 1, op["bucket"], None), (op["end"], -1, op["bucket"], None)]
    points.sort(key=lambda p: (p[0], p[1]))
    main_starts = [op["ts"] for op in streams[main]]

    # Sweep (same scheme as parse_prefill_trace.analyze): between boundaries the running set is constant.
    gaps: Counter = Counter()
    active: Counter = Counter()
    main_on = 0
    prev_t, prev_corr = points[0][0], None
    for t, delta, label, corr in points:
        dt = t - prev_t
        if dt > 0 and not main_on:
            k = bisect.bisect_left(main_starts, t)
            next_corr = streams[main][k]["corr"] if k < len(main_starts) else None
            gaps[_gap_label(active, prev_corr, next_corr)] += dt
        if label is None:
            main_on += delta
            if delta < 0:
                prev_corr = corr
        else:
            active[label] += delta
            if not active[label]:
                del active[label]
        prev_t = t

    wall = points[-1][0] - points[0][0]
    accounted = sum(busy.values()) + sum(gaps.values())
    total = busy + gaps
    starts = step_starts(streams[main])
    collectives = sorted(
        (op for ops in [streams[main], *side.values()] for op in ops
         if op["bucket"] in COMM_BUCKETS or COMM_RE.search(op["name"])),
        key=lambda op: op["ts"],
    )
    return {
        "main_stream": list(main),
        "steps": max(len(starts), 1),
        "wall_us": wall,
        "busy_us": dict(busy),
        "gap_us": dict(gaps),
        "side_busy_us": dict(side_busy),
        "bucket_us": {b: total[b] for b in BUCKETS if total[b]},
        "conservation_err": abs(accounted - wall) / wall if wall else 0.0,
        # step counted from the trace end (-1 = last); ops before the first step get -(steps + 1)
        "collectives": [(op["ts"], op["end"], op["bucket"], bisect.bisect_right(starts, op["ts"]) - 1 - len(starts))
                        for op in collectives],
    }


def align(ranks: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Clock offsets from matched collective ends, then per-rank wait/lateness and shared transfer time."""
    ids = sorted(ranks)
    ref = ids[0]
    by_step: dict[int, dict[int, list]] = {r: defaultdict(list) for r in ids}
    for r in ids:
        for c in ranks[r]["collectives"]:
            by_step[r][c[3]].append(c)
    sizes = Counter(len(v) for r in ids for v in by_step[r].values())
    full = sizes.most_common(1)[0][0] if sizes else 0
    complete = sorted(s for s in by_step[ref] if all(len(by_step[r].get(s, ())) == full for r in ids))
    colls = {r: [c for s in complete for c in by_step[r][s]] for r in ids}
    n = len(colls[ref])
    # one offset per step absorbs clock drift (~40 ppm, tens of us over a 1 s window)
    step_off = {r: {s: statistics.median(c[1] - c0[1] for c, c0 in zip(by_step[r][s], by_step[ref][s]))
                    for s in complete} for r in ids}
    offsets = {r: statistics.median(colls[r][i][1] - colls[ref][i][1] for i in range(n)) if n else 0.0 for r in ids}
    wait: dict[int, Counter] = {r: Counter() for r in ids}
    late: dict[int, Counter] = {r: Counter() for r in ids}
    transfer: Counter = Counter()
    resid = []
    for i in range(n):
        start = {r: colls[r][i][0] - step_off[r][colls[r][i][3]] for r in ids}
        end = {r: colls[r][i][1] - step_off[r][colls[r][i][3]] for r in ids}
        bucket = colls[ref][i][2]
        last, first = max(start.values()), min(start.values())
        for r in ids:
            wait[r][bucket] += last - start[r]
            late[r][bucket] += start[r] - first
            resid.append(abs(end[r] - end[ref]))
        transfer[bucket] += max(0.0, statistics.fmean(end.values()) - last)
    steps = max(len(complete), 1)
    return {
        "matched": n,
        "counts": {r: len(ranks[r]["collectives"]) for r in ids},
        "per_step": full,
        "steps": len(complete),
        "offset_us": offsets,
        "drift_us": {r: (step_off[r][complete[-1]] - step_off[r][complete[0]]) if complete else 0.0 for r in ids},
        "end_residual_us_max": max(resid, default=0.0),
        "end_residual_us_median": statistics.median(resid) if resid else 0.0,
        "wait_us_per_step": {r: {b: v / steps for b, v in wait[r].items()} for r in ids},
        "late_us_per_step": {r: {b: v / steps for b, v in late[r].items()} for r in ids},
        "transfer_us_per_step": {b: v / steps for b, v in transfer.items()},
    }


def load_cadence(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    steps = [r for r in rows if r.get("kind") == "step"]
    window = [r for r in steps if "window" in r]
    measured = window or [r for r in steps if r.get("q")]
    by_step = {r["step"]: r for r in steps}
    host = [(r["t_exec0"] - by_step[r["step"] - 1]["t_exec0"]) / 1e6 for r in measured if r["step"] - 1 in by_step]
    gpu: dict[str, list[float]] = defaultdict(list)
    for r in measured:
        for k, v in r.get("gpu", {}).items():
            gpu[k].append(v)
    return {
        "steps": len(steps),
        "qualifying": sum(1 for r in steps if r.get("q")),
        "window_steps": len(window),
        "host_cadence_ms": statistics.fmean(host) if host else None,
        "gpu_ms": {k: statistics.fmean(v) for k, v in sorted(gpu.items())},
    }


def collect(paths: list[str]) -> dict[int, tuple[str, str]]:
    """Map rank -> (trace path, cadence path)."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(f for ext in ("json", "json.gz") for f in glob.glob(os.path.join(p, f"r*_trace.{ext}")))
        else:
            files.append(p)
    out = {}
    for i, f in enumerate(files):
        m = re.match(r"r(\d+)_", os.path.basename(f))
        rank = int(m.group(1)) if m else i
        out[rank] = (f, os.path.join(os.path.dirname(f), f"r{rank}_cadence.jsonl"))
    return out


def format_rank(rank: int, path: str, r: dict[str, Any], cad: dict[str, Any] | None) -> str:
    wall, steps = r["wall_us"], r["steps"]
    lines = [f"## rank {rank}: {path}", "",
             f"main stream {r['main_stream'][1]} (device {r['main_stream'][0]}), {steps} steps, "
             f"wall {wall / 1e3:.3f} ms ({wall / 1e3 / steps:.3f} ms/step)", "",
             "| bucket | ms/step | % wall |", "|---|---:|---:|"]
    for b, us in r["bucket_us"].items():
        lines.append(f"| {b} | {us / 1e3 / steps:.3f} | {100 * us / wall:.1f} |")
    lines.append(f"| **wall** | {wall / 1e3 / steps:.3f} | 100.0 |")
    accounted = sum(r["busy_us"].values()) + sum(r["gap_us"].values())
    verdict = "OK" if r["conservation_err"] <= TOLERANCE else "FAIL"
    lines += ["",
              "side streams busy: " + (", ".join(f"{b} {v / 1e3 / steps:.3f} ms/step" for b, v in sorted(r["side_busy_us"].items()))
                                       or "none"),
              f"conservation: buckets + gaps {accounted / 1e3:.3f} ms vs wall {wall / 1e3:.3f} ms, "
              f"error {100 * r['conservation_err']:.2f}% {verdict}"]
    if cad:
        host = f"{cad['host_cadence_ms']:.3f} ms" if cad["host_cadence_ms"] is not None else "n/a"
        gpu = ", ".join(f"{k} {v:.3f}" for k, v in cad["gpu_ms"].items()) or "none"
        lines.append(f"cadence: {cad['steps']} steps ({cad['qualifying']} qualifying, {cad['window_steps']} in window), "
                     f"host step {host}, gpu ms: {gpu}")
    return "\n".join(lines)


def format_alignment(a: dict[str, Any]) -> str:
    ranks = sorted(a["offset_us"])
    buckets = sorted({b for r in ranks for b in a["wait_us_per_step"][r]} | set(a["transfer_us_per_step"]))
    lines = ["## cross-rank collectives", "",
             f"matched {a['matched']} collectives over {a['steps']} complete steps x {a['per_step']} "
             f"(per rank {a['counts']}), end residual after per-step alignment median "
             f"{a['end_residual_us_median']:.1f} us, max {a['end_residual_us_max']:.1f} us", "",
             "| rank | clock offset us | drift us | " + " | ".join(f"{b} wait ms/step | {b} late ms/step" for b in buckets) + " |",
             "|---|---:|---:|" + "---:|---:|" * len(buckets)]
    for r in ranks:
        cells = [f"{a['wait_us_per_step'][r].get(b, 0) / 1e3:.3f} | {a['late_us_per_step'][r].get(b, 0) / 1e3:.3f}"
                 for b in buckets]
        lines.append(f"| r{r} | {a['offset_us'][r]:.1f} | {a['drift_us'][r]:.1f} | " + " | ".join(cells) + " |")
    lines.append("transfer ms/step (after last arrival): "
                 + ", ".join(f"{b} {v / 1e3:.3f}" for b, v in sorted(a["transfer_us_per_step"].items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize c=1 decode Chrome traces per bucket and across ranks.")
    ap.add_argument("paths", nargs="+", help="trace directories or r{rank}_trace.json[.gz] files")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    files = collect(args.paths)
    if not files:
        print("no traces found", file=sys.stderr)
        return 1
    ranks, report = {}, {"ranks": {}}
    for rank, (trace, cadence) in sorted(files.items()):
        r = analyze(ppt.load_events(trace))
        cad = load_cadence(cadence)
        ranks[rank] = r
        print(format_rank(rank, trace, r, cad) + "\n")
        report["ranks"][rank] = {k: v for k, v in r.items() if k != "collectives"} | {"trace": trace, "cadence": cad}
    if len(ranks) > 1:
        a = align(ranks)
        print(format_alignment(a) + "\n")
        report["alignment"] = a
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
    return 0 if all(r["conservation_err"] <= TOLERANCE for r in ranks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
