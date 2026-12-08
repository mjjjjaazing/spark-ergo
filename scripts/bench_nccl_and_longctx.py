#!/usr/bin/env python3
"""M19 Wave 3: 4-Spark NCCL / ring sub-chunk sweep, the EP4-vs-TP4 and long-context models, and a one-GB10
reverse-scheduled / split-KV / wave-aligned global attention benchmark.

  model      stdlib only, runs anywhere: every number in experiments/2026-12-08-m19-prefill-max/EP4_VS_TP4_ANALYSIS.md
  sweep      one run_m19_arm.py restart + bench per arm, each arm = arm b1's env + one change (--dry-run prints them)
  summarize  best and first prefill tok/s per prompt size per arm, delta vs the mean of the two baseline arms
  attn       one GB10 inside the serving image: forward vs reversed q-block order vs split-KV at T=2736 for ctx in
             {0, 16K, 38K, 76K, 100K} (bit-exactness and parity included), then [2736, 2736, 2720] vs [3072, 3072, 2048]

  python3 scripts/bench_nccl_and_longctx.py model
  python3 scripts/bench_nccl_and_longctx.py sweep --image spark-ergo-exl3:<wave3-tag> [--dry-run]
  python3 scripts/bench_nccl_and_longctx.py summarize
  python3 scripts/bench_nccl_and_longctx.py attn --json-out /tmp/w8-attn.jsonl

One JSON object per line on stdout.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spark_ergo.vllm_plugin import prefill_comm_v2 as pc  # noqa: E402
from spark_ergo.vllm_plugin import prefill_long_ctx as plc  # noqa: E402
from spark_ergo.vllm_plugin import stage_c_nchunk as nc  # noqa: E402

EXP = ROOT / "experiments/2026-12-08-m19-prefill-max"
BASE_SUMMARY = EXP / "arm-b1-nsub2-nch2-summary.json"  # best so far: a6b + n_sub 2 + 2 NCCL channels
RUNNER = EXP / "run_m19_arm.py"
HIDDEN = 8192
EXPERTS, TOP_K, RANKS = 256, 8, 4
W1_SEGMENT_MS = 0.024869875930219464  # w1-moe.jsonl moe.fit: grouped FP8 MoE, ms per (expert, 128-row) segment
A6B_TTFT_8K_S, A6B_8K_TOKENS = 5.567, 8178  # arm a6b best 8K run (1,469.0 tok/s)
A6B_TTFT_30K_S, A6B_30K_TOKENS = 20.509, 30123  # arm a6b 30K run (1,468.8 tok/s)
W0_TTFT_100K_S, W0_100K_TOKENS = 83.0719, 99819  # M18 100K baseline
W0_TTFT_8K_S, W0_8K_TOKENS = 6.5045, 8222  # same file, best 8K run (1,264.0 tok/s)
B1_TTFT_8K_S, B1_TTFT_30K_S, B1_TTFT_60K_S = 5.2882, 20.135, 41.3938  # arm b1: 8178 / 30123 / 60219 tokens
B1_TOK_S = A6B_8K_TOKENS / B1_TTFT_8K_S  # 1,546.5
A6B_PLAN = [2736, 2736, 2720]  # balanced N=3 at cap 3456 for an 8192-token chunk

# One causal variable per arm on top of arm b1 (n_sub 2, 2 NCCL channels; profile: P2P chunk 524288, high-priority
# streams on, NCCL_NTHREADS unset). The two baselines bracket the sweep to expose drift. b2-b4 changed 3-6 knobs at once.
NCH = ("NCCL_MAX_NCHANNELS", "NCCL_MIN_NCHANNELS", "NCCL_NCHANNELS_PER_NET_PEER")
ARMS: dict[str, dict[str, str]] = {
    "baseline": {},
    "nsub4": {"SPARK_ERGO_FP8_RING_SUBCHUNKS": "4"},  # a6b's auto value at c_half = 342
    "nchan4": dict.fromkeys(NCH, "4"),  # profile value
    "nthreads256": {"NCCL_NTHREADS": "256"},
    "nthreads512": {"NCCL_NTHREADS": "512"},
    "p2pchunk256k": {"NCCL_P2P_NET_CHUNKSIZE": "262144"},
    "p2pchunk1m": {"NCCL_P2P_NET_CHUNKSIZE": "1048576"},
    "lowprio": {"SPARK_ERGO_NCCL_HIGH_PRIORITY": "0"},
    "baseline_end": {},
}
# Opt-in arms from the analysis (--arms wave3072,...). wave3072 cuts 8192 into [3072, 3072, 2048]: 22 attention waves
# instead of 24, only visible at long context (run with --prefills 126000).
EXTRA_ARMS: dict[str, dict[str, str]] = {
    "wave3072": {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "0", "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "3072"},
    "attn_reverse": {"SPARK_ERGO_SM121_ATTN_PREFILL_MODE": "reverse"},
    "attn_splitkv2": {"SPARK_ERGO_SM121_ATTN_PREFILL_MODE": "splitkv2"},
    "cleanups": {
        "SPARK_ERGO_EMBED_BF16_EXACT": "1", "SPARK_ERGO_LAYER0_WIRE_AR": "1", "SPARK_ERGO_FUSED_RESIDUAL_NORM_ALL": "1",
    },
}


def emit(row: dict) -> None:
    print(json.dumps(row, sort_keys=True), flush=True)


# ---- model ---------------------------------------------------------------------------------------------------------


def wire_bytes() -> dict[str, dict[str, float]]:
    """Bytes each rank sends per token per MoE layer. RS / AG / one AR phase each ship 3 of 4 shards."""
    rb, r = pc.row_bytes, 0.75
    nv, f8h, f8, bf = rb(pc.NVFP4B16, HIDDEN, 1), rb(pc.FP8B128H, HIDDEN, 1), rb(pc.FP8B128, HIDDEN), 2 * HIDDEN
    rows = {
        "tp4_wave0_v1": {"moe": r * 9 * f8 + r * bf, "wo": 2 * r * bf},  # 9 slots = 8 expert partials + shared
        "tp4_a6b": {"moe": r * 9 * nv + r * f8h, "wo": 2 * r * f8h},
        # replicated input after the wo AllReduce: 0-byte dispatch; [shared partial, local routed sum] reduced
        "ep4_as_coded": {"moe": r * 2 * bf + r * bf, "wo": 2 * r * bf},
        "ep4_ported_wires": {"moe": r * 2 * nv + r * f8h, "wo": 2 * r * f8h},
        # brief's All-to-All: 6 remote routes x (dispatch + combine) per token, spread over 4 ranks
        "ep4_a2a_bf16": {"moe": 6 * 2 * bf / RANKS, "wo": 2 * r * f8h},
        "ep4_a2a_fp8": {"moe": 6 * 2 * f8h / RANKS, "wo": 2 * r * f8h},
    }
    for v in rows.values():
        v["total"] = v["moe"] + v["wo"]
    return rows


def _poisson(rng: random.Random, mu: float) -> int:
    if mu > 50:
        return max(0, round(rng.gauss(mu, math.sqrt(mu))))
    limit, k, p = math.exp(-mu), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


@functools.lru_cache(maxsize=None)
def ep4_segment_factor(rows: int, zipf_s: float = 0.0, trials: int = 64, seed: int = 19) -> float:
    """E[EP4 busiest-rank expert cost] / TP4 per-rank expert cost for one `rows` micro-chunk.

    TP4: every rank runs every expert's ceil(n_e / 128) segments at quarter width. EP4: a rank runs its 64 experts'
    segments at full width (4x). Expert popularity ~ 1 / rank^zipf_s over a fresh random placement each trial (a
    model: no Ergo routing histogram is in the repo); counts ~ Poisson(rows * 8 * p_e), capped at rows."""
    rng = random.Random(seed)
    per = EXPERTS // RANKS
    acc = 0.0
    for _ in range(trials):
        pop = [1.0 / (i + 1) ** zipf_s for i in range(EXPERTS)]
        rng.shuffle(pop)
        total = sum(pop)
        segs = [-(-min(rows, _poisson(rng, min(rows, rows * TOP_K * p / total))) // nc.SEGMENT_ROWS) for p in pop]
        acc += RANKS * max(sum(segs[r * per:(r + 1) * per]) for r in range(RANKS)) / max(1, sum(segs))
    return acc / trials


@functools.lru_cache(maxsize=None)
def ep4_decode_ratio(tokens: int, trials: int = 20000, seed: int = 19) -> float:
    """Decode MoE weight bytes, EP4 busiest rank / TP4 rank, for `tokens` rows of 8 uniform routes each (TP4 reads a
    quarter of every touched expert on every rank; EP4 reads its touched experts whole)."""
    rng = random.Random(seed)
    per = EXPERTS // RANKS
    ep = tp = 0.0
    for _ in range(trials):
        touched: set[int] = set()
        for _ in range(tokens):
            touched.update(rng.sample(range(EXPERTS), TOP_K))
        counts = [0] * RANKS
        for e in touched:
            counts[e // per] += 1
        ep += max(counts)
        tp += len(touched) / RANKS
    return ep / tp


@dataclasses.dataclass(frozen=True)
class EP4Model(nc.CostModel):
    """`stage_c_nchunk.CostModel` with the expert-segment term scaled by the EP4 busiest-rank factor."""

    zipf_s: float = 0.0

    def moe_ms(self, rows: int) -> float:
        segs = self.segment_ms * nc.expected_segments(rows) * ep4_segment_factor(rows, self.zipf_s)
        return segs + self.linear_ms_per_token * rows


def comm_model(base: nc.CostModel, wires: dict[str, float], ref: dict[str, float]) -> nc.CostModel:
    """Scale the Wave-0 comm busy times (v1 wires) by bytes on the wire."""
    return dataclasses.replace(
        base,
        ring_ms_per_token=base.ring_ms_per_token * wires["moe"] / ref["moe"],
        wo_ar_ms_per_token=base.wo_ar_ms_per_token * wires["wo"] / ref["wo"],
    )


def fit_main(model: nc.CostModel, wall_ms: float, plan: list[int]) -> nc.CostModel:
    """`main_ms_per_layer` for which `simulate_prefill(plan)` takes `wall_ms` (one-parameter fit)."""
    lo, hi = 1.0, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if nc.simulate_prefill(plan, dataclasses.replace(model, main_ms_per_layer=mid))["wall"] < wall_ms:
            lo = mid
        else:
            hi = mid
    return dataclasses.replace(model, main_ms_per_layer=lo)


def run_model(args: argparse.Namespace) -> int:
    wires = wire_bytes()
    for name, w in wires.items():
        emit({"kind": "wire_bytes_per_token_layer", "variant": name, **{k: round(v) for k, v in w.items()}})
    base = dataclasses.replace(nc.MODEL, segment_ms=W1_SEGMENT_MS)
    base = dataclasses.replace(base, comm_stretch=nc.calibrate(base))
    v1 = wires["tp4_wave0_v1"]
    eff_gb_s = v1["moe"] * 1e-6 / base.ring_ms_per_token
    emit({"kind": "comm_rate", "calibrated_send_gb_s": round(eff_gb_s, 2), "nominal_link_gb_s": 23.05,
          "note": "Wave-0 comm-stream busy per byte sent per rank (v1 MoE ring + BF16 AllGather)"})
    tokens = 8192
    for tok_s in (args.tp4_tok_s or [A6B_8K_TOKENS / A6B_TTFT_8K_S, B1_TOK_S, 1800.0, 2000.0]):
        wall = tokens / tok_s * 1000.0
        tp4 = fit_main(comm_model(base, wires["tp4_a6b"], v1), wall, A6B_PLAN)
        sim = nc.simulate_prefill(A6B_PLAN, tp4)
        row = {"kind": "ep4_vs_tp4_8k", "tp4_tok_s": round(tok_s, 1), "tp4_exposed_ms": round(sim["exposed"], 1),
               "tp4_main_ms": round(sim["main_busy"], 1)}
        seg_share = W1_SEGMENT_MS * nc.expected_segments(2736) * 63 * len(A6B_PLAN) / sim["main_busy"]
        row["expert_segment_share_of_main"] = round(seg_share, 3)
        ep_main = dataclasses.replace(comm_model(tp4, wires["ep4_ported_wires"], wires["tp4_a6b"]))
        for zipf in (0.0, 0.3, 0.6):
            ep = nc.simulate_prefill(A6B_PLAN, EP4Model(**{**dataclasses.asdict(ep_main), "zipf_s": zipf}))
            row[f"ep4_ported_zipf{zipf}_tok_s"] = round(tokens / ep["wall"] * 1000.0, 1)
        ep_comm = (wires["ep4_as_coded"]["moe"] + wires["ep4_as_coded"]["wo"]) * tokens * 63 * 1e-6 / eff_gb_s
        row["ep4_as_coded_tok_s"] = round(tokens / (sim["main_busy"] + ep_comm) * 1000.0, 1)
        emit(row)
    for rows in (2048, 2736, 4096):
        emit({"kind": "ep4_segment_factor", "rows": rows,
              **{f"zipf{z}": round(ep4_segment_factor(rows, z), 4) for z in (0.0, 0.3, 0.6)}})
    for t in (1, 8):
        emit({"kind": "ep4_decode_weight_ratio", "tokens": t, "ep4_over_tp4": round(ep4_decode_ratio(t), 3)})
    per_layer_mib = ((256 - 64) * HIDDEN * 2 * 2 + (256 - 64) * HIDDEN * 4) / 2**20
    emit({"kind": "ep4_memory_saving", "mib_per_layer": per_layer_mib, "gib_per_rank": round(per_layer_mib * 63 / 1024, 2),
          "note": "up_suh + down_svh FP16 and expert_output_norm_scale FP32 shrink from 256 to 64 rows; trellis bytes equal"})

    measured = [(A6B_8K_TOKENS, A6B_TTFT_8K_S, "a6b"), (A6B_30K_TOKENS, A6B_TTFT_30K_S, "a6b"),
                (W0_100K_TOKENS, W0_TTFT_100K_S, "wave0")]
    for n, ttft, src in measured:
        attn = plc.prompt_global_attn_ms(n) / 1000.0
        emit({"kind": "long_ctx_global_attn", "tokens": n, "attn_s": round(attn, 3), "ttft_s": ttft, "source": src,
              "share": round(attn / ttft, 4)})
    a8 = plc.prompt_global_attn_ms(A6B_8K_TOKENS)
    # Long prompt vs the same arm's best 8K rate: how much of the extra global-attention FLOP time reached TTFT. The 8K
    # reference is a best-of-3 (biased fast), so short-gap points carry a few hundred ms of noise.
    exposed: dict[tuple[str, int], float] = {}
    for arm, n8, t8, n, t in (("a6b", A6B_8K_TOKENS, A6B_TTFT_8K_S, A6B_30K_TOKENS, A6B_TTFT_30K_S),
                              ("b1", A6B_8K_TOKENS, B1_TTFT_8K_S, A6B_30K_TOKENS, B1_TTFT_30K_S),
                              ("b1", A6B_8K_TOKENS, B1_TTFT_8K_S, 60219, B1_TTFT_60K_S),
                              ("wave0", W0_8K_TOKENS, W0_TTFT_8K_S, W0_100K_TOKENS, W0_TTFT_100K_S)):
        extra_attn = plc.prompt_global_attn_ms(n) - plc.prompt_global_attn_ms(n8) * n / n8
        extra_ttft = (t - n * t8 / n8) * 1000
        exposed[arm, n] = extra_ttft / extra_attn
        emit({"kind": "long_ctx_marginal", "arm": arm, "tokens": n, "tok_s": round(n / t, 1),
              "extra_attn_flop_ms": round(extra_attn, 1), "extra_ttft_ms_vs_8k_rate": round(extra_ttft, 1),
              "exposed_fraction": round(exposed[arm, n], 3)})
    # Wave 0 hid half of it behind 1.3 s of exposed comm per 8K; with ~0.06 s exposed now there is little to hide behind.
    exposed_frac = exposed["b1", 60219]
    for tok_s in (1469.0, round(B1_TOK_S, 1), 1800.0, 2000.0):
        for n in (30123, 60219, 99819):
            per_tok = 1.0 / tok_s - a8 / 1000.0 / A6B_8K_TOKENS
            attn = plc.prompt_global_attn_ms(n) / 1000.0
            emit({"kind": "long_ctx_projection", "tok_s_8k": tok_s, "tokens": n,
                  "tok_s_no_overlap": round(n / (n * per_tok + attn), 1), "attn_share": round(attn / (n * per_tok + attn), 4),
                  "tok_s_b1_exposure": round(n / (n * per_tok + attn * exposed_frac), 1)})
    a6b = fit_main(comm_model(base, wires["tp4_a6b"], v1), A6B_TTFT_8K_S * 1000.0, A6B_PLAN)
    ref_wall = nc.simulate_prefill(A6B_PLAN, a6b)["wall"]
    for tokens, plan in ((8192, A6B_PLAN), (8192, [3072, 3072, 2048]),
                         (16384, nc.chunk_sizes(nc.balanced_bounds(16384, nc.plan_num_chunks(16384))))):
        sim = nc.simulate_prefill(plan, a6b)
        mem = nc.memory_audit(tokens, plan[0])["total"] - nc.memory_audit(8192, A6B_PLAN[0])["total"]
        emit({"kind": "plan_sim_a6b_fit", "tokens": tokens, "plan": plan, "attn_waves": plc.plan_waves(plan),
              "moe_layers_ms_per_8k": round(sim["wall"] * 8192 / tokens, 1),
              "delta_vs_a6b_pct": round(100 * (ref_wall / (sim["wall"] * 8192 / tokens) - 1), 2),
              "extra_prefill_buffers_gib": round(mem / nc.GIB, 2)})
    for t in (2736, 4096):
        emit({"kind": "reverse_gain", "tokens": t,
              **{f"ctx{c}": round(plc.reverse_gain(t, c), 4) for c in (0, 16384, 38000, 76000, 100000)}})
    for plan in (A6B_PLAN, [3072, 3072, 2048], [4096, 4096], [2048] * 4):
        emit({"kind": "attn_waves", "plan": plan, "waves": plc.plan_waves(plan),
              "ctas": [plc.attn_ctas(c) for c in plan]})
    return 0


# ---- sweep ---------------------------------------------------------------------------------------------------------


DEFAULT_BASE_ENV: dict[str, str] = {
    "NCCL_MAX_NCHANNELS": "2",
    "NCCL_MIN_NCHANNELS": "2",
    "NCCL_NCHANNELS_PER_NET_PEER": "2",
    "SPARK_ERGO_FP8_RING_SUBCHUNKS": "2",
    "SPARK_ERGO_NCCL_HIGH_PRIORITY": "1",
    "SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1",
    "SPARK_ERGO_PREFILL_NCHUNK": "1",
}


def base_env(path: Path = BASE_SUMMARY) -> dict[str, str]:
    """Arm B1's env overrides as a dict (from archived summary when present, else built-in defaults)."""
    if not path.is_file():
        return dict(DEFAULT_BASE_ENV)
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(kv.split("=", 1) for kv in data["env_overrides"])


def arm_plan(names: list[str], base: dict[str, str]) -> list[tuple[str, dict[str, str]]]:
    table = {**ARMS, **EXTRA_ARMS}
    unknown = [n for n in names if n not in table]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {sorted(table)}")
    return [(n, {**base, **table[n]}) for n in names]


def arm_command(args: argparse.Namespace, label: str, env: dict[str, str]) -> list[str]:
    cmd = [sys.executable, str(RUNNER), "--label", label, "--image", args.image, "--profile", args.profile,
           "--prefills", args.prefills, "--concurrencies", args.concurrencies, "--out-dir", str(args.out_dir)]
    for k, v in env.items():
        cmd += ["--env", f"{k}={v}"]
    if args.max_batched_tokens:
        cmd += ["--max-batched-tokens", str(args.max_batched_tokens)]
    if args.skip_kl:
        cmd.append("--skip-kl")
    if args.run_eval:
        cmd.append("--run-eval")
    return cmd


def run_sweep(args: argparse.Namespace) -> int:
    names = args.arms.split(",") if args.arms else list(ARMS)
    rc = 0
    for name, env in arm_plan(names, base_env(args.base_summary)):
        cmd = arm_command(args, f"{args.prefix}-{name}", env)
        emit({"kind": "arm", "arm": name, "cmd": shlex.join(cmd)})
        if not args.dry_run:
            rc = subprocess.run(cmd).returncode or rc
    return rc


def prefill_stats(bench: dict) -> dict[int, dict[str, float]]:
    """target_tokens -> first (cold) and best tok/s over the repeats of that size."""
    out: dict[int, dict[str, float]] = {}
    for p in bench.get("prefill", []):
        s = out.setdefault(int(p["target_tokens"]), {"first": p["prefill_tok_s"], "best": 0.0, "n": 0})
        s["best"] = max(s["best"], p["prefill_tok_s"])
        s["n"] += 1
    return out


def run_summarize(args: argparse.Namespace) -> int:
    names = args.arms.split(",") if args.arms else list(ARMS)
    stats = {}
    for name in names:
        path = args.out_dir / f"{args.prefix}-{name}-summary.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            stats[name] = (prefill_stats(summary.get("bench", {})), summary.get("kl"), summary.get("bench", {}))
        else:
            emit({"kind": "missing", "arm": name, "path": str(path)})
    bases = [stats[b][0] for b in ("baseline", "baseline_end") if b in stats]
    ref = {t: sum(b[t]["best"] for b in bases if t in b) / max(1, sum(t in b for b in bases))
           for t in set().union(*bases)} if bases else {}
    if len(bases) == 2:
        emit({"kind": "baseline_drift", **{str(t): round(bases[1][t]["best"] - bases[0][t]["best"], 1)
                                            for t in bases[0] if t in bases[1]}})
    for name, (pre, kl, bench) in stats.items():
        dec = {d["concurrency"]: d.get("mean_per_req_decode_tok_s") for d in bench.get("decode", [])}
        emit({"kind": "arm_result", "arm": name, "kl": kl, "decode_tok_s": dec,
              **{str(t): {"best": s["best"], "first": s["first"],
                          "delta_pct": round(100 * (s["best"] / ref[t] - 1), 2) if ref.get(t) else None}
                 for t, s in sorted(pre.items())}})
    return 0


# ---- attn (one GB10) -----------------------------------------------------------------------------------------------


def compiled_meta(kernel: Any) -> list[dict]:
    """Registers / spills / shared memory of every compiled variant Triton cached for `kernel` (best effort)."""
    caches = getattr(kernel, "device_caches", None) or getattr(kernel, "cache", None) or {}
    out = []
    for per_dev in caches.values():
        entries = per_dev[0] if isinstance(per_dev, tuple) else per_dev
        for ck in getattr(entries, "values", lambda: [])():
            md = getattr(ck, "metadata", None)
            out.append({"n_regs": getattr(ck, "n_regs", None), "n_spills": getattr(ck, "n_spills", None),
                        "shared": getattr(md, "shared", None), "num_warps": getattr(md, "num_warps", None)})
    return out


def run_attn(args: argparse.Namespace) -> int:
    import torch

    os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "1"
    os.environ["SPARK_ERGO_SM121_TRITON_GLOBAL_TILE"] = str(args.global_tile)
    from vllm.v1.attention.ops import triton_unified_attention as tua

    from scripts import bench_dense_attn_norm as dan
    from spark_ergo.vllm_plugin import triton_attn_sm121 as ta

    dev, bs = args.device, args.kv_block_size
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    fp8, scale, one = torch.float8_e4m3fn, dan.D ** -0.5, torch.ones(1, device=dev)
    out_rows: list[dict] = []

    def record(row: dict) -> None:
        out_rows.append(row)
        emit(row)

    def no_fallback(*a: Any, **k: Any) -> Any:
        raise RuntimeError("triton_attn_sm121 fell back to stock vLLM for this shape")

    def kv(total: int) -> tuple:
        cache, table, slots = dan.kv_cache(torch, total, bs, dev, gen)
        k_all = torch.randn(total, dan.NKV, dan.D, generator=gen, device=dev).bfloat16()
        v_all = torch.randn(total, dan.NKV, dan.D, generator=gen, device=dev).bfloat16()
        flat = cache.view(-1, 2, bs, dan.NKV, dan.D)
        flat[slots // bs, 0, slots % bs] = k_all.to(fp8).view(torch.uint8)
        flat[slots // bs, 1, slots % bs] = v_all.to(fp8).view(torch.uint8)
        k_c, v_c = cache.view(fp8).unbind(1)
        return k_c, v_c, table, k_all, v_all

    def meta(q8: Any, out: Any, k_c: Any, v_c: Any, table: Any, rows: int, seq: int) -> dict:
        return dict(q=q8, k=k_c, v=v_c, out=out, cu_seqlens_q=torch.tensor([0, rows], device=dev, dtype=torch.int32),
                    max_seqlen_q=rows, seqused_k=torch.tensor([seq], device=dev, dtype=torch.int32), max_seqlen_k=seq,
                    softmax_scale=scale, causal=True, window_size=(-1, -1), block_table=table[None], softcap=0.0,
                    q_descale=one, k_descale=one, v_descale=one)

    def call(m: dict, modes: frozenset, ctx: int) -> Any:
        if not modes:
            ta._sm121_fast_unified_attention(no_fallback, **m)
            return m["out"]
        with plc.attn_prefill_mode(tua, modes, ctx_fn=lambda _rows: ctx):
            ta._sm121_fast_unified_attention(no_fallback, **m)
        return m["out"]

    cands = {"forward": frozenset(), "reverse": frozenset({"reverse"}), "splitkv2": frozenset({"splitkv2"}),
             "splitkv4": frozenset({"splitkv4"}), "reverse_splitkv2": frozenset({"reverse", "splitkv2"})}
    t = args.tokens
    for ctx in args.ctx:
        k_c, v_c, table, k_all, v_all = kv(ctx + t)
        q = torch.randn(t, dan.NQ, dan.D, generator=gen, device=dev).bfloat16()
        q8 = q.to(fp8)
        outs = {n: torch.empty(t, dan.NQ, dan.D, device=dev, dtype=torch.bfloat16) for n in cands}
        fns = {n: functools.partial(call, meta(q8, outs[n], k_c, v_c, table, t, ctx + t), modes, ctx)
               for n, modes in cands.items()}
        rows_idx = torch.linspace(0, t - 1, 32, device=dev).long()
        ref = dan.attn_reference(torch, q8.float(), k_all.to(fp8).float(), v_all.to(fp8).float(), rows_idx, ctx, 0,
                                 scale)
        parity = {}
        for name, fn in fns.items():
            try:
                got = fn()
                torch.cuda.synchronize()
            except Exception as exc:
                parity[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            parity[name] = {"cos_vs_fp8_ref": round(dan.cos(torch, got[rows_idx].float(), ref), 6)}
        if "error" not in parity.get("reverse", {"error": 1}):
            parity["reverse"]["bit_exact_vs_forward"] = bool(torch.equal(outs["reverse"], outs["forward"]))
        timing = dan.interleaved(torch, {n: f for n, f in fns.items() if "error" not in parity[n]},
                                 args.repeats, args.iters)
        fwd = timing.get("forward", {}).get("median_us")
        record({"suite": "attn_schedule", "tokens": t, "ctx": ctx, "global_tile": args.global_tile, "parity": parity,
                "timing": timing, "gain_vs_forward": {n: round(1 - v["median_us"] / fwd, 4)
                                                      for n, v in timing.items() if fwd and "median_us" in v},
                "model_reverse_gain": round(plc.reverse_gain(t, ctx, tile=args.global_tile), 4),
                "model_waves": plc.plan_waves([t])})
    record({"suite": "attn_kernel_meta", "forward": compiled_meta(tua.kernel_unified_attention),
            "props": {k: getattr(torch.cuda.get_device_properties(dev), k, None)
                      for k in ("multi_processor_count", "regs_per_multiprocessor", "shared_memory_per_multiprocessor",
                                "max_threads_per_multi_processor")}})

    for base_ctx in args.plan_ctx:
        k_c, v_c, table, _, _ = kv(base_ctx + 8192)
        plans = {"balanced_2736": A6B_PLAN, "wave_3072": [3072, 3072, 2048]}
        fns = {}
        for name, plan in plans.items():
            parts, lo = [], 0
            for rows in plan:
                q8 = torch.randn(rows, dan.NQ, dan.D, generator=gen, device=dev).bfloat16().to(fp8)
                out = torch.empty(rows, dan.NQ, dan.D, device=dev, dtype=torch.bfloat16)
                parts.append(meta(q8, out, k_c, v_c, table, rows, base_ctx + lo + rows))
                lo += rows
            fns[name] = lambda parts=parts: [ta._sm121_fast_unified_attention(no_fallback, **m) for m in parts]
        timing = dan.interleaved(torch, fns, args.repeats, args.iters)
        bal = timing.get("balanced_2736", {}).get("median_us")
        record({"suite": "attn_plan", "ctx": base_ctx, "timing": timing,
                "model_waves": {n: plc.plan_waves(p) for n, p in plans.items()},
                "gain_vs_balanced": {n: round(1 - v["median_us"] / bal, 4) for n, v in timing.items()
                                     if bal and "median_us" in v}})
    if args.json_out:
        args.json_out.write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    return 0


# ---- cli -----------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("--tp4-tok-s", type=float, nargs="+", help="8K TP4 throughputs to project (default a6b, 1800, 2000)")
    for name in ("sweep", "summarize"):
        s = sub.add_parser(name)
        s.add_argument("--arms", default="", help=f"comma list (default all of {list(ARMS)}); extras: {list(EXTRA_ARMS)}")
        s.add_argument("--prefix", default="w3-nccl")
        s.add_argument("--out-dir", type=Path, default=EXP)
        if name == "sweep":
            s.add_argument("--image", default="spark-ergo-exl3:m19-w2c")
            s.add_argument("--profile", default="tp4-ring-exl3-250")
            s.add_argument("--base-summary", type=Path, default=BASE_SUMMARY)
            s.add_argument("--prefills", default="5175,5175,10300,10300,10300,38000,76000")  # arms b1-b4
            s.add_argument("--concurrencies", default="1,8")  # NCCL knobs moved decode too (b1 c=1: 40.29 -> 45.22)
            s.add_argument("--max-batched-tokens", type=int, default=0)
            s.add_argument("--skip-kl", action="store_true")
            s.add_argument("--run-eval", action="store_true")
            s.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("attn")
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--seed", type=int, default=8)
    a.add_argument("--tokens", type=int, default=2736)
    a.add_argument("--ctx", type=int, nargs="+", default=[0, 16384, 38000, 76000, 100000])
    a.add_argument("--plan-ctx", type=int, nargs="+", default=[38000, 76000])
    a.add_argument("--global-tile", type=int, choices=(64, 128), default=128, help="production a6b uses 128")
    a.add_argument("--kv-block-size", type=int, default=64)
    a.add_argument("--repeats", type=int, default=5)
    a.add_argument("--iters", type=int, default=3)
    a.add_argument("--json-out", type=Path)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"model": run_model, "sweep": run_sweep, "summarize": run_summarize, "attn": run_attn}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
