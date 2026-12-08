#!/usr/bin/env python3
"""Measure installed EXL3 kernels in isolation on a single CUDA device.

Bandwidth is logical packed-weight traffic divided by elapsed time. It is not
DRAM-counter bandwidth. Duplicate expert reads can hit cache.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
import json
import os
from statistics import median

import torch

from spark_ergo.vllm_plugin.kernels import (
    build_mgemm_ptr_tables,
    exl3_ergo_tp_moe_partial,
    get_exl3_ext,
)

ROWS = (1, 5, 6, 9, 10, 12, 20, 24, 40, 48)
DENSE = {
    "wqkv": (8192, 2560, 5),
    "wo": (2048, 8192, 5),
    "shared_up": (8192, 2048, 5),
    "shared_down": (2048, 8192, 5),
    "dense0_up": (8192, 8192, 5),
    "dense0_down": (8192, 8192, 5),
    "lm_head": (8192, 65536, 6),
    "draft_qkv": (8192, 2560, 4),
    "fc_replicated": (40960, 8192, 6),
    "fc_sharded": (40960, 2048, 6),
}
EXT = None


def weights(k: int, n: int, bits: int, experts: int | None = None) -> tuple[torch.Tensor, ...]:
    lead = () if experts is None else (experts,)
    trellis = torch.randint(-32768, 32768, (*lead, k // 16, n // 16, 16 * bits),
                            device="cuda", dtype=torch.int16)
    suh = (torch.rand((*lead, k), device="cuda") * 0.5 + 0.5).half()
    svh = (torch.rand((*lead, n), device="cuda") * 0.5 + 0.5).half()
    return trellis, suh, svh


def sample(op: Callable, iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        op()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / iterations


def capture(op: Callable) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op()
    return graph


def compare(reference, actual):
    finite = bool(actual.isfinite().all() and reference.isfinite().all())
    delta = (actual.float() - reference.float()).abs()
    return {
        "finite": finite,
        "exact": bool(torch.equal(reference, actual)),
        "max_abs": float(delta.max()) if finite else None,
        "max_relative_to_peak": float(delta.max() / reference.float().abs().max()) if finite else None,
    }


def profile(candidates, reference, packed_bytes, iterations, repeats):
    gold = candidates[reference][0]().clone()
    eager, graphed, checks = {}, {}, {}
    for name, (op, can_capture) in candidates.items():
        try:
            y = op()
        except RuntimeError as err:
            if "not eligible for the GEMV kernel" not in str(err):
                raise
            checks[name] = {"status": "ineligible"}
            continue
        checks[name] = compare(gold, y)
        eager[name] = (op, [])
        if can_capture:
            eager_output = y.clone()
            try:
                graph = capture(op)
                graph.replay()
                checks[name]["graph_exact"] = bool(torch.equal(eager_output, op.output))
                graphed[name] = (graph.replay, [])
            except RuntimeError as err:
                if "captur" not in str(err).lower():
                    raise
                checks[name]["graph_error"] = str(err).splitlines()[0]
    for paths in (eager, graphed):
        for repeat in range(repeats):
            ordered = list(paths.values())
            offset = repeat % len(ordered) if ordered else 0
            for op, times in ordered[offset:] + ordered[:offset]:
                times.append(sample(op, iterations))
    for name, result in checks.items():
        for label, paths in (("eager", eager), ("graph", graphed)):
            if name in paths:
                times = paths[name][1]
                mid = median(times)
                result[label] = {"us": mid, "samples_us": times,
                                 "packed_GB_s": packed_bytes / mid / 1000}
    return checks


def tracked(op):
    def run():
        run.output = op()
        return run.output
    return run


def dense_ops(x, wt):
    trellis, suh, svh = wt
    m, k = x.shape
    n = svh.numel()
    modes = [-1, 0] + [mode for mode in range(1, EXT.exl3_gemm_num_kernel_shapes() + 1)
                       if EXT.exl3_gemm_shape_compat(mode, m, k, n, trellis.shape[-1] // 16)]

    def gemm(mode, sms=0):
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        scratch = torch.empty_like(x)

        def run():
            EXT.exl3_gemm(x, trellis, out, suh, scratch, svh, mode, False, True, sms)
            return out
        return run

    def gemv():
        EXT.exl3_gemv(x, trellis, v_out, suh, v_scratch, svh, False, True)
        return v_out

    candidates = {str(mode): (tracked(gemm(mode)), True) for mode in modes}
    candidates["heuristic"] = (tracked(gemm(0, EXT.g_get_num_sms(x.device.index))), True)
    if m <= 8:
        v_out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        v_scratch = torch.empty_like(x)
        candidates["gemv"] = (tracked(gemv), True)
    return candidates


def dense(args):
    for name, (k, n, bits) in DENSE.items():
        if args.shape and args.shape != name:
            continue
        wt = weights(k, n, bits)
        for m in args.rows or (*ROWS, 18, 36, 72, 80):
            x = (torch.randn((m, k), device="cuda") * 0.05).half()
            candidates = dense_ops(x, wt)
            if args.cold_mode is not None:
                # Run in a fresh process for each mode and shape. Reference only
                # after capture so it cannot prime the autotuning cache.
                op = candidates[str(args.cold_mode)][0]
                if args.prime_fixed:
                    # Initialize extension device buffers without populating
                    # the autotuner entry for this shape.
                    candidates["1"][0]()
                torch.cuda.synchronize()
                graph = capture(op)
                graph.replay()
                captured = op.output.clone()
                expected = candidates["-1"][0]().clone()
                result = compare(expected, captured)
            else:
                result = profile(candidates, "-1", sum(t.nbytes for t in wt),
                                 args.iterations, args.repeats)
            emit({"suite": "dense", "shape": name, "m": m, "kernels": result})


def grouped_gemm(x, ids, up, down, experts, mode):
    rows, top_k = ids.shape
    ordering = ids.flatten().argsort(stable=True)
    counts = torch.bincount(ids.flatten(), minlength=experts).tolist()
    inputs = x.index_select(0, ordering // top_k)
    output = torch.empty_like(inputs)
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        a = inputs.narrow(0, start, count).half()
        up_wt = tuple(part[expert] for part in up)
        down_wt = tuple(part[expert] for part in down)
        c_up = torch.empty((count, up_wt[2].numel()), dtype=torch.half, device=x.device)
        c_down = torch.empty_like(a)
        EXT.exl3_gemm(a, up_wt[0], c_up, up_wt[1], torch.empty_like(a),
                      up_wt[2], mode, False, True, 0)
        act = c_up.float().relu().square()
        scale = (act.amax(dim=-1, keepdim=True) / 16).clamp(min=1)
        a_down = (act / scale).half()
        EXT.exl3_gemm(a_down, down_wt[0], c_down, down_wt[1], torch.empty_like(a_down),
                      down_wt[2], mode, False, True, 0)
        output[ordering.narrow(0, start, count)] = (c_down.float() * scale).to(x.dtype)
        start += count
    return output.reshape(rows, top_k, x.shape[-1])


def fused_ops(x, ids, up_ptrs, down_ptrs, experts, ku, kd, inter):
    rows, top_k = ids.shape
    slots = rows * top_k
    hidden = x.shape[-1]
    gpu = x.device
    out = torch.empty((rows, hidden), dtype=torch.float32, device=gpu)
    scratch = torch.empty((slots, hidden), dtype=torch.float32, device=gpu)
    route_weights = torch.ones(slots, dtype=torch.half, device=gpu)
    x_half = x.half()
    bins = torch.full((slots,), 1, dtype=torch.long, device=gpu)
    concurrency = EXT.exl3_moe_max_concurrency(x.device.index)
    temp = [torch.empty((concurrency, rows, width), device=gpu, dtype=torch.half)
            for width in (hidden, hidden, inter, inter)]
    bit_tables = [torch.full((experts,), 2 * value, dtype=torch.int32, device=gpu)
                  for value in (ku, ku, kd)]
    args = (*up_ptrs, *up_ptrs, *down_ptrs, False, True, False, True, False, True,
            0.0, 0.0, -1)

    def fused(mixed):
        eid = ids.view(-1)
        order = eid.argsort(stable=True)
        count = torch.zeros(experts + 1, dtype=torch.long, device=gpu)
        count.scatter_add_(0, eid, bins)
        base = count.cumsum(0) - count
        token_sorted = order // top_k
        if mixed:
            EXT.exl3_moe_mixedk(x_half, out, count, token_sorted, route_weights, *temp,
                               2, *bit_tables, *args, scratch, base, 1, rows, 16, max(ku, kd))
        else:
            EXT.exl3_moe(x_half, out, count, token_sorted, route_weights, *temp,
                         2, ku, ku, kd, *args, scratch, base, 1, rows, 16)
        partials = torch.empty_like(scratch)
        partials.index_copy_(0, order, scratch)
        return partials.to(x.dtype).view(rows, top_k, hidden)

    candidates = {"moe": (tracked(partial(fused, False)), True),
                  "moe_mixedk": (tracked(partial(fused, True)), True)}
    if slots <= 256:
        coop_out = torch.empty((slots, hidden), dtype=torch.float32, device=gpu)
        coop_scratch = [torch.empty((slots, width), device=gpu, dtype=dtype)
                        for width, dtype in ((hidden, torch.half), (hidden, torch.half),
                                             (inter, torch.half), (inter, torch.half),
                                             (inter, torch.half), (hidden, torch.float32))]
        ctr = torch.zeros(slots * (inter // 128) + slots * (hidden // 128) + 2 * slots + 3,
                          device=gpu, dtype=torch.int32)

        def coop():
            # Give each route its own output row so the kernel cannot sum
            # experts before the caller can apply Ergo’s per-expert RMSNorm.
            routed = x.half().repeat_interleave(top_k, dim=0)
            EXT.exl3_moe_coop(routed, ids.view(slots, 1), route_weights.view(slots, 1),
                             0, experts,
                             hidden, *up_ptrs, *up_ptrs, *down_ptrs, None, None, None,
                             ku, ku, kd, False, True, 2, 0.0, False, *coop_scratch,
                             ctr, coop_out, None, None)
            return coop_out.to(x.dtype).view(rows, top_k, hidden)

        candidates["moe_coop"] = (tracked(coop), True)
    return candidates


def moe(args):
    experts, top_k, hidden, inter = 256, 8, 8192, 1024
    for ku, kd in ((3, 3), (2, 3)):
        up = weights(hidden, inter, ku, experts)
        down = weights(inter, hidden, kd, experts)
        up_ptrs = build_mgemm_ptr_tables(*up)
        down_ptrs = build_mgemm_ptr_tables(*down)
        weight_bytes = sum(t.nbytes for t in (*up, *down)) // experts
        for m in args.rows or ROWS:
            x = (torch.randn((m, hidden), device="cuda") * 0.05).bfloat16()
            for distribution in ("uniform", "zipf"):
                probs = torch.ones(experts, device="cuda")
                if distribution == "zipf":
                    probs /= torch.arange(1, experts + 1, device="cuda").float().pow(1.2)
                ids = torch.multinomial(probs.expand(m, -1).contiguous(), top_k)
                os.environ["SPARK_ERGO_TP_MOE_MGEMM_MAX_TOKENS"] = str(m)
                current = partial(exl3_ergo_tp_moe_partial, x, ids, *up, *down,
                                  up_ptrs=up_ptrs, down_ptrs=down_ptrs)
                candidates = {"mgemm": (tracked(current), True),
                              "grouped": (tracked(partial(grouped_gemm, x, ids, up, down,
                                                          experts, 1)), False)}
                candidates.update(fused_ops(x, ids, up_ptrs, down_ptrs, experts, ku, kd, inter))
                if args.moe_kernels:
                    candidates = {name: op for name, op in candidates.items()
                                  if name == "mgemm" or name in args.moe_kernels}
                active = ids.unique().numel()
                # One ideal packed load per participating expert, for every path.
                result = profile(candidates, "mgemm", active * weight_bytes,
                                 args.iterations, args.repeats)
                if m * top_k > 256:
                    result["moe_coop"] = {"status": "extension supports at most 256 slots"}
                emit({"suite": "moe", "m": m, "up_bits": ku, "down_bits": kd,
                      "routing": distribution, "active_experts": active, "kernels": result})


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("dense", "moe"))
    parser.add_argument("--shape", choices=DENSE)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--cold-mode", type=int)
    parser.add_argument("--prime-fixed", action="store_true")
    parser.add_argument("--moe-kernels", nargs="+")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.iterations, args.repeats, *(args.rows or ROWS)) < 1:
        parser.error("row counts, iterations, and repeats must be positive")
    global EXT
    EXT = get_exl3_ext()
    torch.manual_seed(427)
    emit({"device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
          "seed": 427, "iterations": args.iterations, "repeats": args.repeats})
    (dense if args.suite == "dense" else moe)(args)


if __name__ == "__main__":
    main()
