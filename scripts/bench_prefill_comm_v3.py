#!/usr/bin/env python3
"""Build, prove, parity-check, time and accuracy-study the prefill comm v3 kernels.

  build   nvcc -> /tmp/libprefill_comm_v3.so; ptxas registers / spills per kernel; exits 3 on any spill
  arith   exact-emulation proof of the call-free arithmetic (--exhaustive: all 2^23 mantissas, parallel)
  study   pure-Python 3-hop ring accuracy: nvfp4b16e8 / nvfp4b32 / nvfp4b16 / fp8b128, transcoded and homogeneous
  nsub    MoE ring launch counts and message sizes for n_sub = 1, 2, 4 at one micro-chunk size
  gpu     bitwise parity vs the reference codec, v2 vs v3 bytes and timings, BF16-scale combine, pack_scaled,
          GPU-scale 3-hop accuracy. v2 timings need /tmp/libprefill_comm_v2.so (bench_prefill_comm_v2.py build).
  all     build + arith + gpu + study

One JSON object per line (`emit`), so runs can be diffed and archived under experiments/.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_prefill_comm_v2 import _emit_stats, _ergo_like_torch, _time, emit  # noqa: E402

from spark_ergo.vllm_plugin import prefill_comm_v3 as pc  # noqa: E402

SRC = ROOT / "spark_ergo" / "csrc" / "prefill_comm_kernels_v3.cu"
DEFAULT_LIB = Path("/tmp/libprefill_comm_v3.so")
HIDDEN = 8192
SINK = 2094
TOP_K = 8
ODD_DIVISORS = (3, 5, 7, 15, 21, 31)  # odd parts of 6, 240, 2688, 31 and of hidden = 1024 * (1..8)


# ------------------------------------------------------------------------------------------- build

def build(out: Path, arch: str, min_blocks: int | None, hw_e2m1: int = 1) -> bool:
    arch_flag = (
        f"-gencode=arch=compute_{arch[3:]},code={arch}" if arch.startswith("sm_") else f"-arch={arch}"
    )
    cmd = ["nvcc", "-O3", "-std=c++17", arch_flag, "--expt-relaxed-constexpr", "-Xcompiler=-fPIC", "-shared",
           "-Xptxas=-v", "-lineinfo", f"-DSPARK_ERGO_HW_E2M1={hw_e2m1}", "-o", str(out), str(SRC)]
    if min_blocks is not None:
        cmd.insert(-3, f"-DPCV3_ROWOP_MIN_BLOCKS={min_blocks}")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stats, kernel, spill, stack = [], None, (0, 0), 0
    for line in proc.stderr.splitlines():
        m = re.search(r"Compiling entry function '(\S+)'", line)
        if m:
            kernel, spill, stack = m.group(1), (0, 0), 0
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and kernel:
            stack, spill = int(m.group(1)), (int(m.group(2)), int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m and kernel:
            stats.append({"kernel": kernel, "registers": int(m.group(1)), "stack": stack,
                          "spill_stores": spill[0], "spill_loads": spill[1]})
            kernel = None
    # Any spill line anywhere (subroutines included) counts.
    any_spill = any(int(a) + int(b) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",
                                                          proc.stderr))
    emit("build", cmd=" ".join(cmd), returncode=proc.returncode, seconds=round(time.time() - t0, 1),
         kernels=len(stats), max_registers=max((s["registers"] for s in stats), default=None),
         any_spill=any_spill, any_stack=any(s["stack"] for s in stats))
    for s in stats:
        emit("ptxas", **s)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    _sass_calls(out)
    return any_spill


def _sass_calls(lib: Path) -> None:
    """Count CALL instructions per kernel in the SASS (the v3 encoders aim for none outside NVFP4B16 / FP8B128)."""
    try:
        proc = subprocess.run(["cuobjdump", "-sass", str(lib)], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        emit("sass_calls", skipped=str(exc))
        return
    counts, fn = {}, None
    for line in proc.stdout.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            fn = m.group(1)
            counts.setdefault(fn, 0)
        elif fn and re.search(r"\bCALL\.", line):
            counts[fn] += 1
    emit("sass_calls", kernels_with_calls=sorted(k for k, v in counts.items() if v),
         total_kernels=len(counts))


# -------------------------------------------------------------------------------------------- arith

def _div_chunk(args):
    d, lo, hi = args
    return d, lo, pc.check_div_markstein(d, range(lo, hi))


def arith(exhaustive: bool, samples: int, seed: int) -> None:
    emit("arith_rcp_f16", mantissas=1024, failures=pc.check_rcp_f16())
    lit = {d: float.hex(pc.RCP[d]) for d in pc.RCP}
    emit("arith_rcp_literals", **{str(d): v for d, v in lit.items()})
    lo, hi = 1 << 23, 1 << 24
    if exhaustive:
        from multiprocessing import Pool

        n = 64
        jobs = [(d, lo + (hi - lo) * i // n, lo + (hi - lo) * (i + 1) // n) for d in ODD_DIVISORS for i in range(n)]
        bad = {d: [] for d in ODD_DIVISORS}
        with Pool() as pool:
            for d, _, fails in pool.imap_unordered(_div_chunk, jobs):
                bad[d] += fails
        for d in ODD_DIVISORS:
            emit("arith_div_markstein", odd_divisor=d, mantissas=hi - lo, failures=sorted(bad[d])[:20])
    else:
        rng = random.Random(seed)
        ms = [lo, hi - 1] + [rng.randrange(lo, hi) for _ in range(samples)]
        for d in ODD_DIVISORS:
            emit("arith_div_markstein", odd_divisor=d, mantissas=len(ms), failures=pc.check_div_markstein(d, ms))


# ------------------------------------------------------------------------------- CPU accuracy study

MOE_CASES = (  # (name, local, wire, outliers?)
    ("v1_fp8_ring", pc.FP8B128, pc.FP8B128, False),
    ("a6b_tx_nvfp4b16+ol", pc.FP8B128, pc.NVFP4B16, True),
    ("tx_nvfp4b32+ol", pc.FP8B128, pc.NVFP4B32, True),
    ("homog_nvfp4b32+ol", pc.NVFP4B32, pc.NVFP4B32, True),
    ("tx_nvfp4b16e8+ol", pc.FP8B128, pc.NVFP4B16E8, True),
    ("homog_nvfp4b16e8+ol", pc.NVFP4B16E8, pc.NVFP4B16E8, True),
    ("tx_nvfp4b16", pc.FP8B128, pc.NVFP4B16, False),
    ("tx_nvfp4b32", pc.FP8B128, pc.NVFP4B32, False),
    ("homog_nvfp4b32", pc.NVFP4B32, pc.NVFP4B32, False),
    ("homog_nvfp4b16e8", pc.NVFP4B16E8, pc.NVFP4B16E8, False),
)


def study(rows: int, hidden: int, seed: int) -> None:
    """MoE 3-hop ring error per (local pack, wire) on Ergo-like rows, exact kernel arithmetic, with and without the
    sink channel. `local_fp8_floor` = v1 epilogue quantization of every partial with an exact FP32 reduction."""
    for label, sink in (("sink", SINK if SINK < hidden else None), ("no_sink", None)):
        data = pc.ergo_like_rows(rows, hidden, seed=seed, sink=sink)
        refs = [[pc.f32(sum(p[i] for p in parts)) for i in range(hidden)] for parts in data]
        skip = (sink,) if sink is not None else ()
        stats = []
        for parts, ref in zip(data, refs):
            locs = [pc.ref_decode_row(pc.FP8B128, pc.ref_encode_row(pc.FP8B128, p), hidden) for p in parts]
            stats.append(pc.error_stats(ref, [pc.f32(sum(l[i] for l in locs)) for i in range(hidden)], skip))
        _emit_stats("study", "local_fp8_floor", label, stats)
        for name, local, wire, use_ol in MOE_CASES:
            if use_ol and sink is None:
                continue
            outl = (sink,) if use_ol else ()
            stats = [pc.error_stats(ref, pc.ref_ring_shard(parts, wire, local, outl), skip)
                     for parts, ref in zip(data, refs)]
            _emit_stats("study", name, label, stats)


# --------------------------------------------------------------------------------------------- nsub

def nsub(tokens: int, micro_chunk: int, moe_layers: int) -> None:
    """Launch counts and message sizes; times come from the 4-Spark trace, not from here."""
    t_pad = -(-micro_chunk // 8) * 8
    n_mc = -(-tokens // micro_chunk) * moe_layers
    for name, wire, staged in (("a6b_nvfp4b16+ol", pc.NVFP4B16, True), ("homog_nvfp4b16e8+ol", pc.NVFP4B16E8, False),
                               ("homog_nvfp4b32+ol", pc.NVFP4B32, False)):
        rb = pc.row_bytes(wire, HIDDEN, 1)
        for n in (1, 2, 4):
            s = pc.ring_schedule(t_pad, TOP_K, rb, n, staged)
            emit("nsub", case=name, micro_chunk=t_pad, micro_chunks=n_mc, row_bytes=rb, **s,
                 total_sendrecv=s["sendrecv_per_mc"] * n_mc, total_adds=s["adds_per_mc"] * n_mc,
                 total_combines=s["combines_per_mc"] * n_mc, total_transcodes=s["transcodes_per_mc"] * n_mc)


# -------------------------------------------------------------------------------------------- GPU

def _ref_bytes(torch, fmt, rows, outliers=()):
    return torch.tensor([list(pc.ref_encode_row(fmt, r, outliers)) for r in rows], dtype=torch.uint8)


def _dec(fmt, t, hidden, outliers=()):
    return [pc.ref_decode_row(fmt, bytes(r.tolist()), hidden, outliers) for r in t]


def _parity(torch, dev) -> None:
    """Bitwise: CUDA pack / in-place add / transcode / mixed add / unpack / scaled pack == the reference codec."""
    rows, hidden = 3, 1024
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn((rows, hidden), generator=g) * torch.logspace(-3, 2, hidden)[torch.randperm(hidden, generator=g)]
    x[1, 77] = 3000.0
    x[2, :128] = 0.0
    xb = x.bfloat16()
    yb = (torch.randn((rows, hidden), generator=g) * 3).bfloat16()
    xs, ys = xb.float().tolist(), yb.float().tolist()
    v1 = _ref_bytes(torch, pc.FP8B128, ys)
    dec_v1 = _dec(pc.FP8B128, v1, hidden)
    for name, fmt in pc.FORMATS.items():
        for outl in ((), (77, 500)):
            if outl and not pc.has_sideband(fmt, 1):
                continue
            ref_x, ref_y = _ref_bytes(torch, fmt, xs, outl), _ref_bytes(torch, fmt, ys, outl)
            got = torch.empty_like(ref_x, device=dev)
            pc.pack_bf16(xb.to(dev), got, fmt, outliers=outl)
            pack_ok = torch.equal(got.cpu(), ref_x)
            dx, dy = _dec(fmt, ref_x, hidden, outl), _dec(fmt, ref_y, hidden, outl)
            out = ref_x.to(dev)
            pc.ring_add(out, out, ref_y.to(dev), hidden, fmt, outliers=outl)  # in place
            add_ok = torch.equal(out.cpu(), _ref_bytes(torch, fmt, [pc.ref_add(a, b) for a, b in zip(dx, dy)], outl))
            un = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
            pc.unpack_bf16(un, ref_x.to(dev), hidden, fmt, outliers=outl)
            unpack_ok = torch.equal(un.cpu(), torch.tensor(dx).bfloat16())
            mixed_ok = True
            if fmt != pc.FP8B128:
                tx = torch.empty_like(got)
                pc.ring_add(tx, v1.to(dev), None, hidden, fmt, pc.FP8B128, outliers=outl)
                mixed_ok = torch.equal(tx.cpu(), _ref_bytes(torch, fmt, dec_v1, outl))
                pc.ring_add(tx, v1.to(dev), ref_x.to(dev), hidden, fmt, pc.FP8B128, outliers=outl)
                mixed_ok &= torch.equal(tx.cpu(), _ref_bytes(torch, fmt, [pc.ref_add(a, b) for a, b in zip(dec_v1, dx)], outl))
            scaled_ok = None
            if fmt in (pc.FP8B128, pc.FP8B128H, pc.NVFP4B16E8, pc.NVFP4B32):
                x_scale = torch.rand(rows, generator=g) * 4 + 0.01
                w_scale = torch.rand(hidden, generator=g) * 2 + 0.01
                sp = torch.empty_like(got)
                pc.pack_scaled_bf16(xb.to(dev), x_scale.to(dev), w_scale.to(dev), sp, fmt, outliers=outl)
                ws_l = w_scale.tolist()
                want = [pc.ref_scaled_values(r, float(s), ws_l) for r, s in zip(xs, x_scale.tolist())]
                scaled_ok = torch.equal(sp.cpu(), _ref_bytes(torch, fmt, want, outl))
                pc.pack_scaled_bf16(xb.to(dev), x_scale[:1].to(dev), w_scale[:1].to(dev), sp, fmt, outliers=outl)
                want = [pc.ref_scaled_values(r, float(x_scale[0]), float(w_scale[0])) for r in xs]
                scaled_ok &= torch.equal(sp.cpu(), _ref_bytes(torch, fmt, want, outl))
            emit("parity", fmt=name, outliers=list(outl), pack=pack_ok, inplace_add=add_ok, unpack=unpack_ok,
                 transcode_and_mixed_add=mixed_ok, pack_scaled=scaled_ok)


def _rand_pack(torch, dev, fmt, rows, slots, hidden, seed, outliers=()):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.empty((rows, slots, pc.row_bytes(fmt, hidden, len(outliers))), dtype=torch.uint8, device=dev)
    pc.pack_bf16(torch.randn((rows * slots, hidden), generator=g).bfloat16().to(dev), t.view(rows * slots, -1), fmt,
                 outliers=outliers)
    return t


def _combine_args(torch, dev, rows, hidden, experts=256, seed=2):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, experts, (rows, TOP_K), generator=g, dtype=torch.int32).to(dev)
    w = torch.rand((rows, TOP_K), generator=g).to(dev)
    es = (1 + 0.1 * torch.randn((experts, hidden), generator=g)).to(dev)  # FP32, not BF16-exact (as Ergo's)
    ss = (1 + 0.1 * torch.randn((hidden,), generator=g)).to(dev)
    return ids, w, es, ss


def _v2_vs_v3(torch, dev, iters: int) -> None:
    """Identical bytes where the math is the same, and v2 vs v3 time at the trace's shapes (n_sub = 4, 2, 1)."""
    from spark_ergo.vllm_plugin import prefill_comm_v2 as v2

    try:
        v2._lib()
    except RuntimeError as exc:
        emit("v2_vs_v3", skipped=str(exc))
        return
    hidden, slots, ol = HIDDEN, TOP_K + 1, (SINK,)
    x = torch.randn((4096, hidden), device=dev).bfloat16()
    for fmt in (pc.FP8B128, pc.FP8B128H, pc.INT6B64, pc.NVFP4B16):
        o = () if fmt == pc.FP8B128 else ol
        b2 = torch.empty((4096, pc.row_bytes(fmt, hidden, len(o))), dtype=torch.uint8, device=dev)
        b3 = torch.empty_like(b2)
        v2.pack_bf16(x, b2, fmt, outliers=o)
        pc.pack_bf16(x, b3, fmt, outliers=o)
        a2, a3 = b2.clone(), b3.clone()
        v2.ring_add(a2, a2, b2, hidden, fmt, outliers=o)
        pc.ring_add(a3, a3, b3, hidden, fmt, outliers=o)
        emit("v2_vs_v3_bytes", fmt=pc.FORMAT_NAMES[fmt], pack_identical=torch.equal(b2, b3),
             add_identical=torch.equal(a2, a3))
    for c_rows in (86, 171, 342):  # c_half / n_sub for mc = 2736 (c_half = 342)
        n = c_rows * slots
        v1loc = _rand_pack(torch, dev, pc.FP8B128, c_rows, slots, hidden, 3)
        w16 = _rand_pack(torch, dev, pc.NVFP4B16, c_rows, slots, hidden, 4, ol)
        w32 = _rand_pack(torch, dev, pc.NVFP4B32, c_rows, slots, hidden, 5, ol)
        loc32 = _rand_pack(torch, dev, pc.NVFP4B32, c_rows, slots, hidden, 6, ol)
        we8 = _rand_pack(torch, dev, pc.NVFP4B16E8, c_rows, slots, hidden, 7, ol)
        loce8 = _rand_pack(torch, dev, pc.NVFP4B16E8, c_rows, slots, hidden, 8, ol)
        st16, st32 = torch.empty_like(w16), torch.empty_like(w32)
        t = {
            "v2_tx_0_3": _time(lambda: v2.ring_add(st16, v1loc, None, hidden, pc.NVFP4B16, pc.FP8B128, outliers=ol), iters),
            "v2_mixed_add_0_3_3": _time(lambda: v2.ring_add(st16, v1loc, w16, hidden, pc.NVFP4B16, pc.FP8B128, outliers=ol), iters),
            "v3_mixed_add_0_3_3": _time(lambda: pc.ring_add(st16, v1loc, w16, hidden, pc.NVFP4B16, pc.FP8B128, outliers=ol), iters),
            "v3_mixed_add_0_5_5": _time(lambda: pc.ring_add(st32, v1loc, w32, hidden, pc.NVFP4B32, pc.FP8B128, outliers=ol), iters),
            "v3_inplace_add_5_5_5": _time(lambda: pc.ring_add(loc32, loc32, w32, hidden, pc.NVFP4B32, outliers=ol), iters),
            "v3_inplace_add_4_4_4": _time(lambda: pc.ring_add(loce8, loce8, we8, hidden, pc.NVFP4B16E8, outliers=ol), iters),
        }
        ids, w, es, ss = _combine_args(torch, dev, c_rows, hidden)
        es16, ss16, _ = pc.norm_scale_pair(es, ss, "force")
        agp = torch.empty((c_rows, pc.row_bytes(pc.FP8B128H, hidden, 1)), dtype=torch.uint8, device=dev)
        t["v2_combine_0_3_f32_1"] = _time(lambda: v2.final_rmsnorm_combine_v2(
            None, v1loc, w16, es, ss, ids, w, c_rows, 1e-6, hidden, pc.FP8B128, pc.NVFP4B16, agp, pc.FP8B128H, ol), iters)
        t["v3_combine_0_3_f32_1"] = _time(lambda: pc.final_rmsnorm_combine_v3(
            None, v1loc, w16, es, ss, ids, w, c_rows, 1e-6, hidden, pc.FP8B128, pc.NVFP4B16, agp, pc.FP8B128H, ol), iters)
        t["v3_combine_0_3_bf16_1"] = _time(lambda: pc.final_rmsnorm_combine_v3(
            None, v1loc, w16, es16, ss16, ids, w, c_rows, 1e-6, hidden, pc.FP8B128, pc.NVFP4B16, agp, pc.FP8B128H, ol,
            True), iters)
        t["v3_combine_5_5_bf16_1"] = _time(lambda: pc.final_rmsnorm_combine_v3(
            None, loc32, w32, es16, ss16, ids, w, c_rows, 1e-6, hidden, pc.NVFP4B32, pc.NVFP4B32, agp, pc.FP8B128H, ol,
            True), iters)
        t["v3_combine_4_4_bf16_1"] = _time(lambda: pc.final_rmsnorm_combine_v3(
            None, loce8, we8, es16, ss16, ids, w, c_rows, 1e-6, hidden, pc.NVFP4B16E8, pc.NVFP4B16E8, agp,
            pc.FP8B128H, ol, True), iters)
        a2 = torch.empty((c_rows, hidden), dtype=torch.bfloat16, device=dev)
        a3 = torch.empty_like(a2)
        v2.final_rmsnorm_combine_v2(a2, v1loc, w16, es, ss, ids, w, c_rows, 1e-6, hidden, pc.FP8B128, pc.NVFP4B16,
                                    outliers=ol)
        pc.final_rmsnorm_combine_v3(a3, v1loc, w16, es, ss, ids, w, c_rows, 1e-6, hidden, pc.FP8B128, pc.NVFP4B16,
                                    outliers=ol)
        emit("v2_vs_v3_ring", sub_rows=c_rows, row_slots=n, combine_identical_to_v2=torch.equal(a2, a3),
             **{k: round(v, 4) for k, v in t.items()})
    # Per-call shapes of s=16 / s=17 (one 189-call op = one micro-chunk of 2736 rows).
    rows = 2736
    x = torch.randn((rows, hidden), device=dev).bfloat16()
    xs, wsc = torch.rand(rows, device=dev) + 0.5, torch.rand(hidden, device=dev) + 0.5
    p0_2 = torch.empty((rows, slots, pc.row_bytes(pc.FP8B128, hidden)), dtype=torch.uint8, device=dev)
    p0_3 = torch.empty((rows, slots, pc.row_bytes(pc.NVFP4B32, hidden, 1)), dtype=torch.uint8, device=dev)
    p0_e8 = torch.empty((rows, slots, pc.row_bytes(pc.NVFP4B16E8, hidden, 1)), dtype=torch.uint8, device=dev)
    wo = torch.empty((rows, pc.row_bytes(pc.FP8B128H, hidden, 1)), dtype=torch.uint8, device=dev)
    wo2 = torch.empty_like(wo)
    v2.pack_bf16(x, wo, pc.FP8B128H, outliers=ol)
    un = torch.empty_like(x)
    t = {
        "v2_pack_8_0_slot0": _time(lambda: v2.pack_bf16(x, p0_2, pc.FP8B128, 0), iters),
        "v3_pack_8_0_slot0": _time(lambda: pc.pack_bf16(x, p0_2, pc.FP8B128, 0), iters),
        "v3_pack_8_5_slot0": _time(lambda: pc.pack_bf16(x, p0_3, pc.NVFP4B32, 0, ol), iters),
        "v3_pack_scaled_9_5_slot0": _time(lambda: pc.pack_scaled_bf16(x, xs, wsc, p0_3, pc.NVFP4B32, 0, ol), iters),
        "v3_pack_8_4_slot0": _time(lambda: pc.pack_bf16(x, p0_e8, pc.NVFP4B16E8, 0, ol), iters),
        "v3_pack_scaled_9_4_slot0": _time(lambda: pc.pack_scaled_bf16(x, xs, wsc, p0_e8, pc.NVFP4B16E8, 0, ol), iters),
        "v2_wo_pack_8_1": _time(lambda: v2.pack_bf16(x, wo2, pc.FP8B128H, outliers=ol), iters),
        "v3_wo_pack_8_1": _time(lambda: pc.pack_bf16(x, wo2, pc.FP8B128H, outliers=ol), iters),
        "v3_wo_pack_scaled_9_1": _time(lambda: pc.pack_scaled_bf16(x, xs, wsc, wo2, pc.FP8B128H, outliers=ol), iters),
        "v2_wo_inplace_add_1_1_1": _time(lambda: v2.ring_add(wo2, wo2, wo, hidden, pc.FP8B128H, outliers=ol), iters),
        "v3_wo_inplace_add_1_1_1": _time(lambda: pc.ring_add(wo2, wo2, wo, hidden, pc.FP8B128H, outliers=ol), iters),
        "v2_ag_unpack_1_8_removed_by_zero_unpack": _time(lambda: v2.unpack_bf16(un, wo, hidden, pc.FP8B128H, outliers=ol), iters),
    }
    emit("v2_vs_v3_rows", rows=rows, **{k: round(v, 4) for k, v in t.items()})


def _gpu_ring_accuracy(torch, dev, rows: int, partials=None) -> None:
    """3-hop MoE ring with the CUDA kernels: (local, wire) pairs as in MOE_CASES, homogeneous adds in place."""
    hidden = HIDDEN
    cases = [(s, _ergo_like_torch(torch, rows, hidden, 4, 3, s, dev)) for s in (True, False)]
    if partials is not None:  # real captured TP partials [4, rows, hidden]
        cases = [(True, torch.load(partials, map_location="cpu").float().to(dev))]
    for sink, parts in cases:
        n = parts.shape[1]
        ref = parts.bfloat16().float().sum(0)
        keep = torch.ones(hidden, dtype=torch.bool, device=dev)
        if sink:
            keep[SINK] = False
        for name, local, wire, use_ol in MOE_CASES:
            if use_ol and not sink:
                continue
            outl = (SINK,) if use_ol else ()
            lo_ol = outl if pc.has_sideband(local, len(outl)) else ()
            locs = torch.empty((4, n, pc.row_bytes(local, hidden, len(lo_ol))), dtype=torch.uint8, device=dev)
            for r in range(4):
                pc.pack_bf16(parts[r].bfloat16(), locs[r], local, outliers=lo_ol)
            if local == wire:
                send = locs[0].clone()
                for k in (1, 2):
                    dst = locs[k].clone()
                    pc.ring_add(dst, dst, send, hidden, wire, outliers=outl)
                    send = dst
            else:
                send = torch.empty((n, pc.row_bytes(wire, hidden, len(outl))), dtype=torch.uint8, device=dev)
                tmp = torch.empty_like(send)
                pc.ring_add(send, locs[0], None, hidden, wire, local, outliers=outl)
                for k in (1, 2):
                    pc.ring_add(tmp, locs[k], send, hidden, wire, local, outliers=outl)
                    send, tmp = tmp, send
            out = torch.empty((n, hidden), dtype=torch.bfloat16, device=dev)
            pc.unpack_bf16(out, locs[3], hidden, local, send, wire, outliers=outl)
            err = out.float() - ref
            rel = err.norm(dim=-1) / ref.norm(dim=-1)
            rel_ex = err[:, keep].norm(dim=-1) / ref[:, keep].norm(dim=-1)
            cos = torch.nn.functional.cosine_similarity(out.float(), ref, dim=-1)
            emit("gpu_ring_accuracy", case=name, sink=sink, rows=n, rel_l2_mean=round(rel.mean().item(), 6),
                 rel_l2_max=round(rel.max().item(), 6), rel_l2_ex_sink_mean=round(rel_ex.mean().item(), 6),
                 cosine_min=round(cos.min().item(), 8),
                 snr_db=round((10 * torch.log10(ref.pow(2).sum() / err.pow(2).sum())).item(), 2))


def gpu(args) -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("gpu mode needs CUDA")
    os.environ.setdefault("SPARK_ERGO_PREFILL_COMM_V3_LIB", str(args.lib))
    dev = torch.device("cuda", 0)
    emit("device", name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
         sms=torch.cuda.get_device_properties(0).multi_processor_count, lib=str(pc.library_path()))
    lib = pc._lib()
    for f in list(pc.FORMATS.values()) + [pc.BF16]:
        for n in (0, 1):
            assert lib.pcv3_row_bytes(f, HIDDEN, n) == pc.row_bytes(f, HIDDEN, n), (f, n)
    _parity(torch, dev)
    _v2_vs_v3(torch, dev, args.iters)
    _gpu_ring_accuracy(torch, dev, args.accuracy_rows, args.partials)


# ---------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("build", "arith", "study", "nsub", "gpu", "all"))
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--arch", default="sm_121a")
    ap.add_argument("--min-blocks", type=int, help="build: -DPCV3_ROWOP_MIN_BLOCKS (default 2 in the source)")
    ap.add_argument("--hw-e2m1", type=int, choices=(0, 1), default=1,
                    help="build: -DSPARK_ERGO_HW_E2M1 (1 = hardware cvt .e2m1x2, as the Dockerfile builds)")
    ap.add_argument("--allow-spill", action="store_true", help="build: exit 0 even if ptxas reports a spill")
    ap.add_argument("--exhaustive", action="store_true", help="arith: every FP32 mantissa (parallel, minutes)")
    ap.add_argument("--samples", type=int, default=20000, help="arith: random mantissas per divisor")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--rows", type=int, default=4, help="study: rows per data set (pure Python, ~2 s/row/case)")
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=8178, help="nsub: prompt tokens (trace: 8178)")
    ap.add_argument("--micro-chunk", type=int, default=2736, help="nsub: MoE micro-chunk (trace: 2736)")
    ap.add_argument("--moe-layers", type=int, default=63, help="nsub: MoE layers (trace: 189 micro-chunks / 3)")
    ap.add_argument("--accuracy-rows", type=int, default=512)
    ap.add_argument("--partials", type=Path, help="gpu: torch.save'd [4, rows, hidden] real TP partials")
    args = ap.parse_args()
    spilled = False
    if args.mode in ("build", "all"):
        spilled = build(args.lib, args.arch, args.min_blocks, args.hw_e2m1)
    if args.mode in ("arith", "all"):
        arith(args.exhaustive, args.samples, args.seed)
    if args.mode in ("gpu", "all"):
        gpu(args)
    if args.mode in ("study", "all"):
        study(args.rows, args.hidden, args.seed)
    if args.mode == "nsub":
        nsub(args.tokens, args.micro_chunk, args.moe_layers)
    if spilled and not args.allow_spill:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
