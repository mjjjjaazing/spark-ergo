#!/usr/bin/env python3
"""Compare M7 mixed-K and grouped SM121 prefill on rank-local Ergo layer 5."""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from safetensors import safe_open

from bench_exl3_kernels import emit, sample
from spark_ergo.vllm_plugin.grouped_prefill import _load_grouped_prefill
from spark_ergo.vllm_plugin.kernels import (
    build_mgemm_ptr_tables,
    build_mixedk_bit_tables,
    exl3_ergo_tp_moe_partial,
    get_exl3_ext,
    prepare_safe_moe_up_svh,
)

LAYER = "layers.5.feed_forward"
OUTLIER = 206
EXPERTS = 256


def projection(handle, name):
    return tuple(
        torch.stack([handle.get_tensor(f"{LAYER}.{name}.{e}.{part}") for e in range(EXPERTS)]).cuda()
        for part in ("trellis", "suh", "svh")
    )


def parity(reference, candidate, ids):
    # Chunk the FP32 comparisons so the 4096-row audit does not allocate
    # several extra copies of the [rows, top_k, hidden] output.
    route_errors = []
    exact = True
    for a, b in zip(reference.split(64), candidate.split(64)):
        a, b = a.float(), b.float()
        exact &= torch.equal(a, b)
        peak = a.norm(dim=-1).clamp_min(1e-8)
        route_errors.append((a - b).norm(dim=-1) / peak)
    errors = torch.cat(route_errors)
    finite = bool(errors.isfinite().all())
    outlier = ids == OUTLIER
    return {
        "finite": finite,
        "bit_exact": exact,
        "padding_exact_zero": bool((candidate[ids < 0] == 0).all()),
        "outlier_routes": int(outlier.sum()),
        "max_route_relative_l2": float(errors.max()) if finite else None,
        "outlier_max_route_relative_l2": float(errors[outlier].max()) if finite else None,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer-file", type=Path, required=True, help="TP4 rank-local layer-005.safetensors")
    parser.add_argument("--rows", type=int, nargs="+", default=(512, 1024, 2048, 4096))
    parser.add_argument("--routing-fixture", type=Path, help="Optional safetensors containing x and topk_ids")
    parser.add_argument("--codebook", choices=("mul1", "mcg"), default="mul1")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-route-relative-l2", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.rows) < 128 or min(args.iterations, args.repeats) < 1:
        parser.error("requires at least 128 rows and positive iterations and repeats")
    if args.max_route_relative_l2 <= 0:
        parser.error("--max-route-relative-l2 must be positive")
    if torch.cuda.get_device_capability() != (12, 1):
        parser.error("requires an SM121 CUDA device")
    _load_grouped_prefill()
    torch.manual_seed(427)
    with safe_open(args.layer_file, framework="pt", device="cpu") as layer:
        up, down = projection(layer, "up_proj"), projection(layer, "down_proj")
        if up[2].shape != (EXPERTS, 1024) or down[2].shape != (EXPERTS, 8192):
            parser.error("requires a TP4 rank-local layer 5 with 256 experts and I_local=1024")
        gate = layer.get_tensor(f"{LAYER}.gate_kernel").cuda()
        bias = layer.get_tensor(f"{LAYER}.router_bias").cuda()
    outlier_absmax = float(up[2][OUTLIER].abs().max())
    ku, kd = up[0].shape[-1] // 16, down[0].shape[-1] // 16
    if not (2 <= ku <= 4 and 2 <= kd <= 4):
        parser.error("Grouped SM121 prefill requires K in [2, 4] for both projections")
    safe_svh, inverse = prepare_safe_moe_up_svh(up[2], down[1])
    if inverse is None or float(inverse[OUTLIER]) <= 1:
        parser.error("layer 5 shard does not contain the expected expert 206 scale outlier")
    kw = dict(
        up_ptrs=build_mgemm_ptr_tables(up[0], up[1], safe_svh),
        down_ptrs=build_mgemm_ptr_tables(*down),
        mixedk_bits=build_mixedk_bit_tables(up[0], ku, kd),
        up_inv_scale_sq=inverse,
        mul1=args.codebook == "mul1", mcg=args.codebook == "mcg",
    )
    max_rows = max(args.rows)
    if args.routing_fixture:
        with safe_open(args.routing_fixture, framework="pt", device="cpu") as fixture:
            x, ids = fixture.get_tensor("x").cuda(), fixture.get_tensor("topk_ids").cuda()
        if x.shape[0] < max_rows or x.shape[1:] != (8192,) or ids.shape != (x.shape[0], 8):
            parser.error("fixture needs at least max(rows) inputs of width 8192 and eight route IDs per row")
    else:
        from vllm.models.ergo.model import ergo_route

        x = torch.randn((max_rows, 8192), device="cuda", dtype=torch.bfloat16)
        _, ids = ergo_route(torch.mm(x, gate, out_dtype=torch.float32), bias, 8, 1.0)

    emit({"layer": 5, "device": torch.cuda.get_device_name(), "codebook": args.codebook,
          "up_bits": ku, "down_bits": kd, "mixedk_groups": get_exl3_ext().exl3_moe_max_concurrency(0),
          "route_source": "fixture" if args.routing_fixture else "Layer 5 router on seeded BF16 inputs",
          "outlier_absmax": outlier_absmax, "outlier_inv_scale_sq": float(inverse[OUTLIER]),
          "max_route_relative_l2": args.max_route_relative_l2,
          "iterations": args.iterations, "repeats": args.repeats})

    flag = "SPARK_ERGO_TP_MOE_GROUPED_PREFILL"
    environment = {"SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS": "8",
                   "SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS": str(max_rows),
                   "SPARK_ERGO_TP_MOE_PREFILL_MTILE": "0"}
    passed = True
    with patch.dict(os.environ, environment):
        for rows in args.rows:
            inputs, routes = x[:rows], ids[:rows]
            check_ids = routes.clone()
            check_ids[0, 0] = OUTLIER
            check_ids[0, 1:] = -1
            check = partial(exl3_ergo_tp_moe_partial, inputs, check_ids, *up, *down, **kw)
            with patch.dict(os.environ, {flag: "0"}):
                reference = check()
            with patch.dict(os.environ, {flag: "1"}):
                candidate = check()
            result = parity(reference, candidate, check_ids)
            del reference, candidate
            result["pass"] = (result["finite"] and result["padding_exact_zero"]
                              and result["max_route_relative_l2"] <= args.max_route_relative_l2)
            passed &= result["pass"]
            emit({"rows": rows, "parity": result})
            if not result["pass"]:
                continue

            op = partial(exl3_ergo_tp_moe_partial, inputs, routes, *up, *down, **kw)
            timings = {name: [] for name in ("mixedk", "grouped")}
            paths = tuple(timings)
            for setting in ("0", "1"):
                with patch.dict(os.environ, {flag: setting}):
                    op()
            torch.cuda.synchronize()
            for i in range(args.repeats):
                for name in paths if i % 2 == 0 else paths[::-1]:
                    with patch.dict(os.environ, {flag: "1" if name == "grouped" else "0"}):
                        timings[name].append(sample(op, args.iterations) / 1000)
            emit({"rows": rows, "timings_ms": timings,
                  "median_ms": {name: median(samples) for name, samples in timings.items()}})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
