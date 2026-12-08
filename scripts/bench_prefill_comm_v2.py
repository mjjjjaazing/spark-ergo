#!/usr/bin/env python3
"""Build, parity-check, time and accuracy-study the prefill comm v2 kernels.

  build   nvcc -> /tmp/libprefill_comm_v2.so, prints ptxas registers / spills per kernel
  study   pure-Python 3-hop ring accuracy per wire format on Ergo-like rows (no torch / GPU needed)
  gpu     bitwise parity vs the reference codec, v1 vs v2 timings, per-format timings, GPU-scale 3-hop accuracy
  sweep   prints the one-factor-at-a-time NCCL env matrix for the 4-Spark run
  all     build + gpu + study

Output is one JSON object per line (`emit`), so runs can be diffed and archived under experiments/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spark_ergo.vllm_plugin import prefill_comm_v2 as pc  # noqa: E402

SRC = ROOT / "spark_ergo" / "csrc" / "prefill_comm_kernels.cu"
DEFAULT_LIB = Path("/tmp/libprefill_comm_v2.so")
HIDDEN = 8192
SINK = 2094
WIRES = ("fp8b128", "fp8b128h", "int6b64", "nvfp4b16")


def emit(kind: str, **fields) -> None:
    print(json.dumps({"kind": kind, **fields}, sort_keys=True), flush=True)


# ------------------------------------------------------------------------------------------- build

def build(out: Path, arch: str) -> None:
    cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--expt-relaxed-constexpr", "-Xcompiler=-fPIC", "-shared",
        "-Xptxas=-v", "-lineinfo", "-o", str(out), str(SRC),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stats = []
    kernel, spill = None, (None, None)
    for line in proc.stderr.splitlines():
        m = re.search(r"Compiling entry function '(\S+)'", line)
        if m:
            kernel, spill = m.group(1), (None, None)
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            spill = (int(m.group(1)), int(m.group(2)))
        m = re.search(r"Used (\d+) registers", line)
        if m and kernel:
            stats.append({"kernel": kernel, "registers": int(m.group(1)), "spill_stores": spill[0],
                          "spill_loads": spill[1]})
            kernel = None
    emit("build", cmd=" ".join(cmd), returncode=proc.returncode, seconds=round(time.time() - t0, 1),
         kernels=len(stats), max_registers=max((s["registers"] for s in stats), default=None),
         any_spill=any((s["spill_stores"] or 0) + (s["spill_loads"] or 0) for s in stats))
    for s in stats:
        emit("ptxas", **s)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)


# ------------------------------------------------------------------------------- CPU accuracy study

def study(rows: int, hidden: int, seed: int) -> None:
    """3-hop ring error per wire format, pure Python (exact kernel arithmetic), with and without the sink."""
    ol = (SINK,)
    for label, sink in (("sink", SINK), ("no_sink", None)):
        data = pc.ergo_like_rows(rows, hidden, seed=seed, sink=sink if sink is None or sink < hidden else None)
        refs = [[pc.f32(sum(p[i] for p in parts)) for i in range(hidden)] for parts in data]
        skip = (SINK,) if sink is not None and SINK < hidden else ()
        cases = [("moe_local_only", None, ())]
        cases += [(f"moe_ring_{w}", pc.FORMATS[w], ()) for w in WIRES]
        cases += [(f"moe_ring_{w}+ol", pc.FORMATS[w], ol) for w in WIRES[1:]] if skip else []
        for name, wire, outl in cases:
            stats = []
            for parts, ref in zip(data, refs):
                if wire is None:  # status-quo floor: v1 epilogue quantization of every partial, exact FP32 reduction
                    locs = [pc.ref_decode_row(pc.FP8B128, pc.ref_encode_row(pc.FP8B128, p), hidden) for p in parts]
                    got = [pc.f32(sum(l[i] for l in locs)) for i in range(hidden)]
                else:
                    got = pc.ref_ring_shard(parts, wire, pc.FP8B128, outl)
                stats.append(pc.error_stats(ref, got, skip))
            _emit_stats("study", name, label, stats)
        # wo AllReduce: local = wire (packed from bf16), owner re-encodes for the AllGather.
        bf_parts = [[[pc.bf16(x) for x in p] for p in parts] for parts in data]
        bf_refs = [[pc.f32(sum(p[i] for p in parts)) for i in range(hidden)] for parts in bf_parts]
        for name, wire, outl in [("wo_ar_bf16_nccl", None, ())] + [
            (f"wo_ar_{w}", pc.FORMATS[w], ()) for w in WIRES[:3]
        ] + ([("wo_ar_fp8b128h+ol", pc.FP8B128H, ol), ("wo_ar_int6b64+ol", pc.INT6B64, ol)] if skip else []):
            stats = []
            for parts, ref in zip(bf_parts, bf_refs):
                if wire is None:  # NCCL bf16 ring: FP32 add, BF16 store per hop
                    acc = parts[0]
                    for p in parts[1:]:
                        acc = [pc.bf16(a + b) for a, b in zip(acc, p)]
                    got = acc
                else:
                    got = pc.ref_ring_shard(parts, wire, wire, outl, final_wire=True)
                stats.append(pc.error_stats(ref, got, skip))
            _emit_stats("study", name, label, stats)
        # MoE AllGather: one re-encode of the bf16 combined output.
        for name, wire, outl in [(f"moe_ag_{w}", pc.FORMATS[w], ()) for w in WIRES[:2]] + (
            [("moe_ag_fp8b128h+ol", pc.FP8B128H, ol)] if skip else []
        ):
            stats = []
            for ref in bf_refs:
                o = [pc.bf16(v) for v in ref]
                got = [pc.bf16(v) for v in pc.ref_decode_row(wire, pc.ref_encode_row(wire, o, outl), hidden, outl)]
                stats.append(pc.error_stats(o, got, skip))
            _emit_stats("study", name, label, stats)


def _emit_stats(kind: str, name: str, label: str, stats: list[dict]) -> None:
    emit(kind, case=name, data=label, rows=len(stats),
         rel_l2_mean=round(statistics.fmean(s["rel_l2"] for s in stats), 6),
         rel_l2_max=round(max(s["rel_l2"] for s in stats), 6),
         rel_l2_ex_sink_mean=round(statistics.fmean(s["rel_l2_ex"] for s in stats), 6),
         cosine_min=round(min(s["cosine"] for s in stats), 8),
         max_err_over_peak=round(max(s["max_err_over_peak"] for s in stats), 6))


# -------------------------------------------------------------------------------------------- GPU

def _time(fn, iters: int = 50, warmup: int = 5) -> float:
    import torch

    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def _ergo_like_torch(torch, rows: int, hidden: int, ranks: int, seed: int, sink: bool, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    gains = torch.ones(hidden)
    idx = torch.randperm(hidden, generator=g)[:8]
    gains[idx] = 12.0 * (0.8 + 0.8 * torch.rand(8, generator=g))
    z = torch.randn((ranks, rows, hidden), generator=g)
    chi = torch.distributions.Gamma(1.5, 0.5).sample((ranks, rows, hidden))
    parts = 0.5 * gains * z / (chi / 3.0).sqrt() / ranks ** 0.5
    if sink:
        parts[:, :, SINK] = 180.0 * 0.5 * 0.6745 / ranks * (1 + 0.05 * torch.randn((ranks, rows), generator=g))
    return parts.float().to(device)


def gpu(args) -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("gpu mode needs CUDA")
    os.environ.setdefault("SPARK_ERGO_PREFILL_COMM_V2_LIB", str(args.lib))
    dev = torch.device("cuda", 0)
    emit("device", name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
         sms=torch.cuda.get_device_properties(0).multi_processor_count, lib=str(pc.library_path()))
    lib = pc._lib()
    for f in list(pc.FORMATS.values()) + [pc.BF16]:
        for n in (0, 1):
            assert lib.pcv2_row_bytes(f, HIDDEN, n) == pc.row_bytes(f, HIDDEN, n), (f, n)
    _parity(torch, dev)
    try:
        _v1_vs_v2(torch, dev, args.iters)
    except RuntimeError as exc:  # libgrouped_prefill_fp8.so not next to grouped_prefill.py
        emit("v1_vs_v2", skipped=str(exc))
    _formats(torch, dev, args.iters)
    _gpu_ring_accuracy(torch, dev, args.accuracy_rows, args.partials)


def _ref_bytes(torch, fmt, x, outliers=()):
    return torch.tensor([list(pc.ref_encode_row(fmt, row, outliers)) for row in x.tolist()], dtype=torch.uint8)


def _parity(torch, dev) -> None:
    """Bitwise: CUDA pack / add / transcode / unpack == the pure-Python reference codec."""
    rows, hidden = 3, 1024
    g = torch.Generator(device="cpu").manual_seed(1)
    x = (torch.randn((rows, hidden), generator=g) * torch.logspace(-3, 2, hidden)[torch.randperm(hidden, generator=g)])
    x[1, 77] = 3000.0
    x[2, :128] = 0.0
    xb = x.bfloat16()
    for name, fmt in pc.FORMATS.items():
        for outl in ((), (77, 500)):
            if outl and fmt == pc.FP8B128:
                continue
            rb = pc.row_bytes(fmt, hidden, len(outl))
            got = torch.empty((rows, rb), dtype=torch.uint8, device=dev)
            pc.pack_bf16(xb.to(dev), got, fmt, outliers=outl)
            ref = _ref_bytes(torch, fmt, xb.float(), outl)
            pack_ok = torch.equal(got.cpu(), ref)
            # add: a + b, both packed by the reference
            yb = (torch.randn((rows, hidden), generator=g) * 3).bfloat16()
            ref_b = _ref_bytes(torch, fmt, yb.float(), outl)
            out = torch.empty_like(got)
            pc.ring_add(out, ref.to(dev), ref_b.to(dev), hidden, fmt, outliers=outl)
            ref_sum = torch.tensor([list(pc.ref_encode_row(fmt, pc.ref_add(
                pc.ref_decode_row(fmt, bytes(a.tolist()), hidden, outl),
                pc.ref_decode_row(fmt, bytes(b.tolist()), hidden, outl)), outl)) for a, b in zip(ref, ref_b)],
                dtype=torch.uint8)
            add_ok = torch.equal(out.cpu(), ref_sum)
            # unpack
            un = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
            pc.unpack_bf16(un, ref.to(dev), hidden, fmt, outliers=outl)
            ref_un = torch.tensor([pc.ref_decode_row(fmt, bytes(r.tolist()), hidden, outl) for r in ref]).bfloat16()
            unpack_ok = torch.equal(un.cpu(), ref_un)
            # mixed add / transcode from v1 local
            mixed_ok = True
            if fmt != pc.FP8B128:
                v1 = _ref_bytes(torch, pc.FP8B128, yb.float())
                tx = torch.empty_like(got)
                pc.ring_add(tx, v1.to(dev), None, hidden, fmt, pc.FP8B128, outliers=outl)
                ref_tx = torch.tensor([list(pc.ref_encode_row(fmt, pc.ref_decode_row(pc.FP8B128, bytes(a.tolist()), hidden), outl))
                                       for a in v1], dtype=torch.uint8)
                mx = torch.empty_like(got)
                pc.ring_add(mx, v1.to(dev), ref.to(dev), hidden, fmt, pc.FP8B128, outliers=outl)
                ref_mx = torch.tensor([list(pc.ref_encode_row(fmt, pc.ref_add(
                    pc.ref_decode_row(pc.FP8B128, bytes(a.tolist()), hidden),
                    pc.ref_decode_row(fmt, bytes(b.tolist()), hidden, outl)), outl)) for a, b in zip(v1, ref)],
                    dtype=torch.uint8)
                mixed_ok = torch.equal(tx.cpu(), ref_tx) and torch.equal(mx.cpu(), ref_mx)
            emit("parity", fmt=name, outliers=list(outl), pack=pack_ok, add=add_ok, unpack=unpack_ok,
                 transcode_and_mixed_add=mixed_ok)


def _combine_inputs(torch, dev, rows, hidden, top_k=8, experts=256, seed=2):
    from spark_ergo.vllm_plugin import grouped_prefill as gp

    g = torch.Generator(device="cpu").manual_seed(seed)
    rb = gp.fp8_b128_row_bytes(hidden)
    vals = torch.randn((2, rows * (top_k + 1), hidden), generator=g).bfloat16().to(dev)
    a = torch.empty((rows, top_k + 1, rb), dtype=torch.uint8, device=dev)
    b = torch.empty_like(a)
    for t, v in ((a, vals[0]), (b, vals[1])):
        pc.pack_bf16(v, t.view(rows * (top_k + 1), rb), pc.FP8B128)
    ids = torch.randint(0, experts, (rows, top_k), generator=g, dtype=torch.int32).to(dev)
    w = torch.rand((rows, top_k), generator=g).to(dev)
    es = (1 + 0.1 * torch.randn((experts, hidden), generator=g)).bfloat16().float().to(dev)
    ss = (1 + 0.1 * torch.randn((hidden,), generator=g)).bfloat16().float().to(dev)
    return a, b, es, ss, ids, w


def _v1_vs_v2(torch, dev, iters: int) -> None:
    """Production shapes from the T=8192 trace: one add / combine call = 128 rows x 9 slots, one pack = 4096 rows."""
    from spark_ergo.vllm_plugin import grouped_prefill as gp

    hidden, rows, slots = HIDDEN, 128, 9
    rb = gp.fp8_b128_row_bytes(hidden)
    a, b, es, ss, ids, w = _combine_inputs(torch, dev, rows, hidden)
    dst1, dst2 = a.clone(), a.clone()
    gp.fp8_b128_add_inplace(dst1, b, hidden)
    pc.ring_add(dst2, dst2, b, hidden, pc.FP8B128)
    same = (dst1 == dst2).float().mean().item()
    bytes_add = 3 * rows * slots * rb
    t1 = _time(lambda: gp.fp8_b128_add_inplace(dst1, b, hidden), iters)
    t2 = _time(lambda: pc.ring_add(dst2, dst2, b, hidden, pc.FP8B128), iters)
    emit("v1_vs_v2", op="fp8_b128_add_inplace", rows=rows * slots, v1_ms=round(t1, 4), v2_ms=round(t2, 4),
         speedup=round(t1 / t2, 2), v2_gbps=round(bytes_add / t2 / 1e6, 1), identical_byte_fraction=round(same, 6))

    o1 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    o2 = torch.empty_like(o1)
    gp.fp8_b128_final_rmsnorm_combine(o1, a, b, es, ss, ids, w, rows, 1e-6)
    pc.final_rmsnorm_combine_v2(o2, a, b, es, ss, ids, w, rows, 1e-6, hidden)
    diff = (o1.float() - o2.float()).abs()
    ulp = (o1.float().abs().clamp_min(1e-30).log2().floor() - 7).exp2()
    t1 = _time(lambda: gp.fp8_b128_final_rmsnorm_combine(o1, a, b, es, ss, ids, w, rows, 1e-6), iters)
    t2 = _time(lambda: pc.final_rmsnorm_combine_v2(o2, a, b, es, ss, ids, w, rows, 1e-6, hidden), iters)
    es16, ss16 = es.bfloat16(), ss.bfloat16()
    t3 = _time(lambda: pc.final_rmsnorm_combine_v2(o2, a, b, es16, ss16, ids, w, rows, 1e-6, hidden,
                                                    scale_bf16=True), iters)
    agp = torch.empty((rows, pc.row_bytes(pc.FP8B128H, hidden)), dtype=torch.uint8, device=dev)
    t4 = _time(lambda: pc.final_rmsnorm_combine_v2(None, a, b, es, ss, ids, w, rows, 1e-6, hidden,
                                                    out_pack=agp, fmt_out=pc.FP8B128H), iters)
    emit("v1_vs_v2", op="fp8_b128_final_rmsnorm_combine", rows=rows, v1_ms=round(t1, 4), v2_ms=round(t2, 4),
         v2_bf16_scale_ms=round(t3, 4), v2_fused_fp8_ag_pack_ms=round(t4, 4), speedup=round(t1 / t2, 2),
         identical_fraction=round((diff == 0).float().mean().item(), 6),
         max_diff_bf16_ulps=round((diff / ulp).max().item(), 3))

    x = torch.randn((4096, hidden), device=dev).bfloat16()
    p1 = torch.empty((4096, 1, rb), dtype=torch.uint8, device=dev)
    p2 = torch.empty_like(p1)
    gp.pack_bf16_to_fp8_b128(x, p1)
    pc.pack_bf16(x, p2, pc.FP8B128)
    t1 = _time(lambda: gp.pack_bf16_to_fp8_b128(x, p1), iters)
    t2 = _time(lambda: pc.pack_bf16(x, p2, pc.FP8B128), iters)
    emit("v1_vs_v2", op="pack_bf16_to_fp8_b128", rows=4096, v1_ms=round(t1, 4), v2_ms=round(t2, 4),
         speedup=round(t1 / t2, 2), identical_byte_fraction=round((p1 == p2).float().mean().item(), 6))


def _formats(torch, dev, iters: int) -> None:
    """Per-format kernel time at one ring sub-chunk (128 rows x 9 slots) and one wo AR chunk (4096 rows)."""
    hidden, rows, slots = HIDDEN, 128, 9
    a, b, es, ss, ids, w = _combine_inputs(torch, dev, rows, hidden)
    x = torch.randn((4096, hidden), device=dev).bfloat16()
    for name, fmt in pc.FORMATS.items():
        rb = pc.row_bytes(fmt, hidden)
        wire = torch.empty((rows, slots, rb), dtype=torch.uint8, device=dev)
        stage = torch.empty_like(wire)
        if fmt == pc.FP8B128:  # the v1 wire needs no transcode
            wire.copy_(a)
            t_tx = 0.0
        else:
            pc.ring_add(wire, a, None, hidden, fmt, pc.FP8B128)
            t_tx = _time(lambda: pc.ring_add(stage, a, None, hidden, fmt, pc.FP8B128), iters)
        t_mix = _time(lambda: pc.ring_add(stage, a, wire, hidden, fmt, pc.FP8B128), iters)
        o = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        t_cmb = _time(lambda: pc.final_rmsnorm_combine_v2(o, a, wire, es, ss, ids, w, rows, 1e-6, hidden,
                                                           pc.FP8B128, fmt), iters)
        big = torch.empty((4096, rb), dtype=torch.uint8, device=dev)
        t_pack = _time(lambda: pc.pack_bf16(x, big, fmt), iters)
        un = torch.empty_like(x)
        t_un = _time(lambda: pc.unpack_bf16(un, big, hidden, fmt), iters)
        emit("format_timing", fmt=name, row_bytes=rb, wire_ratio_vs_v1=round(rb / pc.row_bytes(pc.FP8B128, hidden), 4),
             transcode_ms=round(t_tx, 4), mixed_add_ms=round(t_mix, 4), final_combine_ms=round(t_cmb, 4),
             pack_4096_ms=round(t_pack, 4), unpack_4096_ms=round(t_un, 4))


def _gpu_ring_accuracy(torch, dev, rows: int, partials=None) -> None:
    """3-hop ring with the CUDA kernels on `rows` Ergo-like rows (MoE path: v1 local packs, wire hops)."""
    hidden = HIDDEN
    cases = [(s, _ergo_like_torch(torch, rows, hidden, 4, 3, s, dev)) for s in (True, False)]
    if partials is not None:  # real captured TP partials [4, rows, hidden]: decide formats on these, not on t(3)
        cases = [(True, torch.load(partials, map_location="cpu").float().to(dev))]
    for sink, parts in cases:
        rows = parts.shape[1]
        rb1 = pc.row_bytes(pc.FP8B128, hidden)
        locs = torch.empty((4, rows, rb1), dtype=torch.uint8, device=dev)
        for r in range(4):
            pc.pack_bf16(parts[r].bfloat16(), locs[r], pc.FP8B128)  # bf16 in: same as the epilogue to 1 rounding
        ref = parts.bfloat16().float().sum(0)
        for name, fmt in pc.FORMATS.items():
            for outl in ((), (SINK,)):
                if outl and (fmt == pc.FP8B128 or not sink):
                    continue
                rb = pc.row_bytes(fmt, hidden, len(outl))
                send = torch.empty((rows, rb), dtype=torch.uint8, device=dev)
                tmp = torch.empty_like(send)
                if fmt == pc.FP8B128:
                    send.copy_(locs[0])
                else:
                    pc.ring_add(send, locs[0], None, hidden, fmt, pc.FP8B128, outliers=outl)
                for k in (1, 2):
                    pc.ring_add(tmp, locs[k], send, hidden, fmt, pc.FP8B128, outliers=outl)
                    send, tmp = tmp, send
                out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
                pc.unpack_bf16(out, locs[3], hidden, pc.FP8B128, send, fmt, outliers=outl)
                err = (out.float() - ref)
                keep = torch.ones(hidden, dtype=torch.bool, device=dev)
                if sink:
                    keep[SINK] = False
                rel = err.norm(dim=-1) / ref.norm(dim=-1)
                rel_ex = err[:, keep].norm(dim=-1) / ref[:, keep].norm(dim=-1)
                cos = torch.nn.functional.cosine_similarity(out.float(), ref, dim=-1)
                emit("gpu_ring_accuracy", fmt=name, outliers=list(outl), sink=sink, rows=rows,
                     rel_l2_mean=round(rel.mean().item(), 6), rel_l2_max=round(rel.max().item(), 6),
                     rel_l2_ex_sink_mean=round(rel_ex.mean().item(), 6), cosine_min=round(cos.min().item(), 8),
                     snr_db=round((10 * torch.log10(ref.pow(2).sum() / err.pow(2).sum())).item(), 2))


# ---------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("build", "study", "gpu", "sweep", "all"))
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--arch", default="sm_121a")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--rows", type=int, default=4, help="study: rows per data set (pure Python, ~1 s/row/format)")
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accuracy-rows", type=int, default=512)
    ap.add_argument("--partials", type=Path, help="gpu: torch.save'd [4, rows, hidden] real TP partials")
    args = ap.parse_args()
    if args.mode in ("build", "all"):
        build(args.lib, args.arch)
    if args.mode in ("gpu", "all"):
        gpu(args)
    if args.mode in ("study", "all"):
        study(args.rows, args.hidden, args.seed)
    if args.mode == "sweep":
        for i, run in enumerate(pc.nccl_sweep_matrix()):
            emit("nccl_sweep", run=i, env=run)


if __name__ == "__main__":
    main()
