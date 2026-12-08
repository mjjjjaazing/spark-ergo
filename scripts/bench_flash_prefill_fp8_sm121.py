#!/usr/bin/env python3
"""M20 W3: the sm_121a FP8 flash prefill attention kernel vs Triton unified_attention on one GB10 (serving image).

  build   nvcc csrc/flash_prefill_fp8_sm121.cu -> --lib with -Xptxas=-v; registers per kernel; exit 3 on any spill or
          stack frame
  check   accuracy, exact Ergo TP4 shapes (16 q / 2 KV heads, D 128, FP8 Q and paged KV):
            ctx {0, 16K, 38K, 76K, 100K} x window {0, 512} x {single request T=2736, packed 3-request batch},
            flash fp8 / fp8x2 x splits {1, auto, 3} vs an FP32 reference on the FP8-rounded Q/K/V (sampled rows) and
            vs Triton (all rows); block_size 16 for the CUDA kernel alone (Triton's FP8 path needs >= 64);
            mask probe (Q = 0, one-hot V: exact uniform attention, catches any off-by-one in causal / window / paging)
  bench   median us per call vs Triton forward and reverse,splitkv2 (the production M19 config: global TILE 128, local
          BLOCK_M 128) at T=2736 for every ctx, global and local, plus the flash splits / stages / P-mode sweep
  all     build, check, bench

  python3 scripts/bench_flash_prefill_fp8_sm121.py all --json-out /tmp/m20-w3-flash.jsonl

Accuracy gates (exit 1 on any failure):
  fp8x2   cos >= --min-cos (0.9999) and max_abs < --max-abs (0.015) vs the FP32 reference
  fp8     cos >= --fp8-min-cos (0.9995); max_abs and the Triton comparison are reported, not gated. E4M3 P keeps 3
          mantissa bits: ~2.6% rms relative error per weight, so cos ~0.99965 on random V whatever the kernel. W4
          measured Triton at cos 0.99965-0.9997 vs the same reference at ctx >= 16K (w4-bench.jsonl), so 0.9999 is
          out of reach for single-term FP8 P; fp8x2 is the mode that meets it.
  probe   every output within 2^-8 relative + 1e-6 of the reference (both P modes; P = 240 exactly when Q = 0), so
          masking, paging and the split merge are checked exactly, independent of P rounding

One JSON object per line on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import bench_dense_attn_norm as dan  # noqa: E402
from spark_ergo.vllm_plugin import flash_prefill_fp8_sm121 as fp  # noqa: E402
from spark_ergo.vllm_plugin import prefill_long_ctx as plc  # noqa: E402

SRC = ROOT / "spark_ergo" / "csrc" / "flash_prefill_fp8_sm121.cu"
NVCC_FLAGS = ("-O3", "-std=c++17", "-arch=sm_121a", "--expt-relaxed-constexpr", "-Xcompiler=-fPIC", "-shared")
SW = 512
# Packed batch, sum 2736 like one production chunk: a long-context request, a half-context one, a fresh prompt.
PACKED = ((1000, 1.0), (900, 0.5), (836, 0.0))
PRODUCTION_ENV = {"SPARK_ERGO_SM121_TRITON_ATTN": "1", "SPARK_ERGO_SM121_TRITON_GLOBAL_TILE": "128",
                  "SPARK_ERGO_SM121_TRITON_LOCAL_BM": "128"}  # config/cluster.json, tp4-ring-exl3-250


def emit(row: dict) -> None:
    print(json.dumps(row), flush=True)


def nvcc_command(nvcc: str, lib: Path, ptxas_verbose: bool = True) -> list[str]:
    return [nvcc, *NVCC_FLAGS, *(["-Xptxas=-v"] if ptxas_verbose else []), str(SRC), "-o", str(lib)]


def spill_report(ptxas_text: str) -> dict:
    """Kernels with registers / spills / stack from ptxas -v; ok iff every function is spill- and stack-free."""
    kernels = dan.parse_ptxas(ptxas_text)
    bad = [k.get("demangled", k["name"]) for k in kernels
           if k.get("spill_stores") or k.get("spill_loads") or k.get("stack_bytes")]
    regs = [k for k in kernels if "registers" in k]
    return {"ok": bool(regs) and not bad, "bad": bad, "kernels": regs}


def flops(q_len: int, ctx: int, window: int = 0, q_heads: int = dan.NQ) -> float:
    """QK^T + PV FLOPs of one request over its causal (windowed) key counts."""
    keys = sum(min(ctx + i + 1, window) if window else ctx + i + 1 for i in range(q_len))
    return 4.0 * q_heads * dan.D * keys


def packed_seqs(tokens: int, ctx: int) -> list[tuple[int, int]]:
    """[(q_len, ctx)] for the packed batch; q_lens scale with --tokens and sum to it."""
    lens = [round(tokens * n / sum(n for n, _ in PACKED)) for n, _ in PACKED]
    lens[-1] = tokens - sum(lens[:-1])
    return [(n, int(ctx * f)) for n, (_, f) in zip(lens, PACKED)]


def run_build(args: argparse.Namespace) -> int:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    cmd = nvcc_command(nvcc, args.lib)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        emit({"suite": "build", "ok": False, "cmd": " ".join(cmd), "stderr": proc.stderr[-4000:]})
        return 2
    rep = spill_report(proc.stdout + proc.stderr)
    emit({"suite": "build", "cmd": " ".join(cmd), "spill_free": rep["ok"], "bad": rep["bad"],
          "kernels": [{k: v for k, v in r.items() if k != "name"} for r in rep["kernels"]]})
    return 0 if rep["ok"] or args.allow_spill else 3


# ---- GPU side ------------------------------------------------------------------------------------------------------


class Batch:
    """FP8 Q + paged FP8 KV for [(q_len, ctx)] requests, block tables over one shuffled page pool."""

    def __init__(self, torch: Any, seqs: list[tuple[int, int]], bs: int, dev: str, gen: Any, probe: bool = False):
        fp8, nkv, d = torch.float8_e4m3fn, dan.NKV, dan.D
        self.seqs, self.bs = seqs, bs
        totals = [q + c for q, c in seqs]
        blocks = [-(-n // bs) for n in totals]
        pool = sum(blocks) + 2
        cache = torch.zeros(pool, 2, bs, nkv, d, dtype=torch.uint8, device=dev)
        perm = torch.randperm(pool, generator=gen, device=dev)
        self.table = torch.zeros(len(seqs), max(blocks), dtype=torch.int32, device=dev)
        self.k_ref, self.v_ref, off = [], [], 0
        for i, n in enumerate(totals):
            pages = perm[off: off + blocks[i]]
            off += blocks[i]
            self.table[i, : blocks[i]] = pages.to(torch.int32)
            pos = torch.arange(n, device=dev)
            page, slot = pages[pos // bs], pos % bs
            k8 = torch.randn(n, nkv, d, generator=gen, device=dev).to(fp8)
            if probe:  # one-hot V: column key % 128 -> uniform attention returns key counts per residue
                v = torch.zeros(n, nkv, d, device=dev)
                v[pos, :, pos % d] = 1.0
                v8 = v.to(fp8)
            else:
                v8 = torch.randn(n, nkv, d, generator=gen, device=dev).to(fp8)
            cache[page, 0, slot] = k8.view(torch.uint8)
            cache[page, 1, slot] = v8.view(torch.uint8)
            self.k_ref.append(k8.float())
            self.v_ref.append(v8.float())
        self.k, self.v = cache.view(fp8).unbind(1)
        total_q = sum(q for q, _ in seqs)
        q = torch.zeros(total_q, dan.NQ, d, device=dev) if probe else torch.randn(total_q, dan.NQ, d, generator=gen, device=dev)
        self.q8 = q.to(fp8)
        self.qsl = torch.tensor([0, *torch.tensor([s for s, _ in seqs]).cumsum(0).tolist()], dtype=torch.int32, device=dev)
        self.seq_lens = torch.tensor(totals, dtype=torch.int32, device=dev)
        self.one = torch.ones(1, dtype=torch.float32, device=dev)
        self.total_q = total_q

    def out(self, torch: Any) -> Any:
        return torch.empty(self.total_q, dan.NQ, dan.D, dtype=torch.bfloat16, device=self.q8.device)

    def flash(self, out: Any, window: int, **kw: Any) -> Any:
        return fp.flash_prefill_attention(self.q8, self.k, self.v, out, self.table, self.seq_lens, self.qsl,
                                          softmax_scale=dan.D ** -0.5, sliding_window=window, q_scale=self.one,
                                          k_scale=self.one, v_scale=self.one, **kw)

    def triton_meta(self, out: Any, window: int) -> dict:
        return dict(q=self.q8, k=self.k, v=self.v, out=out, cu_seqlens_q=self.qsl,
                    max_seqlen_q=max(q for q, _ in self.seqs), seqused_k=self.seq_lens,
                    max_seqlen_k=max(q + c for q, c in self.seqs), softmax_scale=dan.D ** -0.5, causal=True,
                    window_size=(window - 1, 0) if window else (-1, -1), block_table=self.table, softcap=0.0,
                    q_descale=self.one, k_descale=self.one, v_descale=self.one)

    def reference(self, torch: Any, window: int, rows_per_seq: int) -> tuple[Any, Any]:
        """(global row indices, FP32 reference [rows, NQ, D]) on sampled rows of every request."""
        idx, refs, start = [], [], 0
        for i, (q_len, ctx) in enumerate(self.seqs):
            rows = torch.linspace(0, q_len - 1, rows_per_seq, device=self.q8.device).long()
            rows = torch.unique(torch.cat([rows, torch.tensor([0, 1, 2, 7, 8, q_len - 1], device=rows.device)
                                           .clamp(max=q_len - 1)]))
            q = self.q8[start: start + q_len].float()
            refs.append(dan.attn_reference(torch, q, self.k_ref[i], self.v_ref[i], rows, ctx, window, dan.D ** -0.5))
            idx.append(rows + start)
            start += q_len
        return torch.cat(idx), torch.cat(refs)


def _metrics(torch: Any, got: Any, ref: Any) -> dict:
    return {"cos": round(dan.cos(torch, got.float(), ref.float()), 6),
            "max_abs": round((got.float() - ref.float()).abs().max().item(), 6)}


def _env(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import torch

    for k, v in PRODUCTION_ENV.items():
        os.environ.setdefault(k, v)
    if args.lib:
        os.environ["SPARK_ERGO_FLASH_PREFILL_LIB"] = str(args.lib)
    from vllm.v1.attention.ops import triton_unified_attention as tua

    from spark_ergo.vllm_plugin import triton_attn_sm121 as ta

    return torch, tua, ta


def _no_fallback(*_a: Any, **_k: Any) -> Any:
    raise RuntimeError("triton_attn_sm121 fell back to stock vLLM for this shape")


def _triton(ta: Any, tua: Any, meta: dict, modes: frozenset, ctx: int | None) -> Any:
    if not modes:
        return ta._sm121_fast_unified_attention(_no_fallback, **meta)
    with plc.attn_prefill_mode(tua, modes, ctx_fn=lambda _rows: ctx):
        return ta._sm121_fast_unified_attention(_no_fallback, **meta)


def run_check(args: argparse.Namespace) -> int:
    torch, tua, ta = _env(args)
    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    slots = fp.cta_slots(torch.device(dev).index or 0, 2, "fp8")
    emit({"suite": "occupancy", **{f"s{s}_{m}": fp._lib(str(fp.lib_path())).spark_ergo_flash_prefill_fp8_sm121_occupancy(
        s, fp.P_MODES[m]) for s in (2, 3) for m in fp.P_MODES}, "slots_s2_fp8": slots})
    failures = 0

    def gate(row: dict, ok: bool) -> None:
        nonlocal failures
        row["pass"] = bool(ok)
        failures += not ok
        emit(row)

    rev_split = frozenset({"reverse", "splitkv2"})
    for ctx in args.ctx:
        for window in (0, SW):
            for layout in ("single", "packed"):
                seqs = [(args.tokens, ctx)] if layout == "single" else packed_seqs(args.tokens, ctx)
                for bs in args.block_sizes:
                    b = Batch(torch, seqs, bs, dev, gen)
                    rows, ref = b.reference(torch, window, args.ref_rows)
                    base = {"suite": "check", "ctx": ctx, "window": window, "layout": layout, "block_size": bs,
                            "seqs": seqs}
                    tri = None
                    if bs >= 64:  # triton_attn_sm121 keeps FP8 KV on stock vLLM below block_size 64
                        try:
                            tri = b.out(torch)
                            _triton(ta, tua, b.triton_meta(tri, window), rev_split if layout == "single" else frozenset(),
                                    ctx if layout == "single" else None)
                            torch.cuda.synchronize()
                            emit({**base, "cand": "triton_rev_splitkv2", "vs_ref": _metrics(torch, tri[rows], ref)})
                        except Exception as exc:  # report, then gate the kernel on its absolute limits
                            emit({**base, "cand": "triton_rev_splitkv2", "error": f"{type(exc).__name__}: {exc}"[:300]})
                            tri = None
                    auto = fp.plan_splits(args.tokens, ctx, window, dan.NKV, slots) if layout == "single" else 1
                    for p_mode in ("fp8", "fp8x2"):
                        for splits in sorted({1, auto, 3}):
                            out = b.out(torch)
                            b.flash(out, window, splits=splits, p_mode=p_mode)
                            torch.cuda.synchronize()
                            row = {**base, "cand": f"flash_{p_mode}_s{splits}", "vs_ref": _metrics(torch, out[rows], ref)}
                            if tri is not None:
                                row["vs_triton"] = _metrics(torch, out, tri)
                            m = row["vs_ref"]
                            gate(row, m["cos"] >= args.min_cos and m["max_abs"] < args.max_abs if p_mode == "fp8x2"
                                 else m["cos"] >= args.fp8_min_cos)

    # Mask probe: Q = 0 -> every allowed key gets P = 240 exactly; one-hot V -> outputs are key-count fractions.
    for window in (0, SW, 100):
        for seqs in ([(300, 0)], [(300, 700)], [(77, 0), (300, 1500), (5, 64), (129, 33)]):
            for bs in sorted({16, 64, *args.block_sizes}):
                b = Batch(torch, seqs, bs, dev, gen, probe=True)
                start, refs = 0, []
                for i, (q_len, ctx) in enumerate(seqs):
                    rows = torch.arange(q_len, device=dev)
                    refs.append(dan.attn_reference(torch, b.q8[start: start + q_len].float(), b.k_ref[i], b.v_ref[i],
                                                   rows, ctx, window, dan.D ** -0.5))
                    start += q_len
                ref = torch.cat(refs)
                for p_mode in ("fp8", "fp8x2"):
                    for splits in (1, 3):
                        out = b.out(torch)
                        b.flash(out, window, splits=splits, p_mode=p_mode)
                        torch.cuda.synchronize()
                        err = ((out.float() - ref).abs() - ref.abs() * 2.0 ** -8).max().item()
                        gate({"suite": "probe", "window": window, "seqs": seqs, "block_size": bs, "p_mode": p_mode,
                              "splits": splits, "excess_err": err, "max_abs": (out.float() - ref).abs().max().item()},
                             err <= 1e-6)
    emit({"suite": "check_summary", "failures": failures})
    return 1 if failures else 0


def run_bench(args: argparse.Namespace) -> int:
    torch, tua, ta = _env(args)
    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    t = args.tokens
    for ctx in args.ctx:
        for window in (0, SW):
            if window and ctx not in args.local_ctx:
                continue
            b = Batch(torch, [(t, ctx)], args.kv_block_size, dev, gen)
            slots = fp.cta_slots(torch.device(dev).index or 0, 2, "fp8")
            auto = fp.plan_splits(t, ctx, window, dan.NKV, slots) if (window == 0 and ctx >= plc.SPLITKV_MIN_CTX) else 1
            outs: dict[str, Any] = {}

            def tri(modes: frozenset, name: str) -> Any:
                outs[name] = b.out(torch)
                meta = b.triton_meta(outs[name], window)
                return lambda: _triton(ta, tua, meta, modes, ctx)

            def fl(name: str, **kw: Any) -> Any:
                outs[name] = b.out(torch)
                return lambda: b.flash(outs[name], window, **kw)

            fns = {"triton_forward": tri(frozenset(), "triton_forward"),
                   "triton_rev_splitkv2": tri(frozenset({"reverse", "splitkv2"}), "triton_rev_splitkv2"),
                   f"flash_fp8_auto_s{auto}": fl("flash_fp8_auto", splits=auto)}
            for s in (1, 2, 4) if window == 0 and ctx else (1,):
                fns[f"flash_fp8_s{s}"] = fl(f"flash_fp8_s{s}", splits=s)
            fns[f"flash_fp8_stages3_s{auto}"] = fl("flash_fp8_stages3", splits=auto, stages=3)
            fns[f"flash_fp8x2_s{auto}"] = fl("flash_fp8x2", splits=auto, p_mode="fp8x2")
            timing = dan.interleaved(torch, fns, args.repeats, args.iters)
            base = timing.get("triton_rev_splitkv2", {}).get("median_us")
            work = flops(t, ctx, window)
            emit({"suite": "bench", "tokens": t, "ctx": ctx, "window": window, "block_size": args.kv_block_size,
                  "auto_splits": auto, "slots": slots, "timing": timing,
                  "gain_vs_triton_rev_splitkv2": {n: round(1 - v["median_us"] / base, 4)
                                                  for n, v in timing.items() if base and "median_us" in v},
                  "tflops": {n: round(work / v["median_us"] / 1e6, 1) for n, v in timing.items() if "median_us" in v}})
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "check", "bench", "all"))
    ap.add_argument("--lib", type=Path, default=fp.lib_path())
    ap.add_argument("--allow-spill", action="store_true", help="build: exit 0 even when ptxas reports a spill")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--tokens", type=int, default=2736)
    ap.add_argument("--ctx", type=int, nargs="+", default=[0, 16384, 38000, 76000, 100000])
    ap.add_argument("--local-ctx", type=int, nargs="+", default=[0, 16384], help="bench: ctx points for window 512")
    ap.add_argument("--block-sizes", type=int, nargs="+", default=[64, 16], help="check: KV block sizes")
    ap.add_argument("--kv-block-size", type=int, default=64, help="bench: KV block size")
    ap.add_argument("--ref-rows", type=int, default=24, help="check: sampled reference rows per request")
    ap.add_argument("--min-cos", type=float, default=0.9999)
    ap.add_argument("--max-abs", type=float, default=0.015)
    ap.add_argument("--fp8-min-cos", type=float, default=0.9995, help="single-term FP8 P floor (theory ~0.99965)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--json-out", type=Path)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.json_out:  # tee every emitted row
        sink = args.json_out.open("w", encoding="utf-8")
        global emit
        plain = emit

        def emit(row: dict) -> None:  # type: ignore[no-redef]
            plain(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()

    rc = 0
    if args.cmd in ("build", "all"):
        rc = run_build(args)
        if rc:
            return rc
    if args.cmd in ("check", "all"):
        rc = run_check(args)
    if args.cmd in ("bench", "all"):
        rc = run_bench(args) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
