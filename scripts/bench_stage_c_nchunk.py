#!/usr/bin/env python3
"""N-chunk prefill checks on one GB10 (no TP4, ring stubbed where needed). JSON lines on stdout.

  model   N-chunk crossover, break-even segment costs and the 16K memory audit from the analytical model (stdlib)
  attn    real Triton unified attention on N-chunk split vs unsplit metadata: single request (legacy, balanced N=2/3/4/5,
          long-context chunk), mixed decode+prefill batches (request-boundary and intra-request cuts), splits under
          torch.cuda sync debug mode "error"; plus one deliberately misaligned cut (informational)
  moe     grouped_prefill_fp8_tp4_pack at several chunk sizes on synthetic EXL3 weights: fits ms/segment and ms/route,
          then reruns the crossover with the measured segment cost
  memory  allocated / peak / reserved CUDA memory of the pipelined MoE (ring + all_gather stubbed) at T x mc, workspace
          bytes by name next to `memory_audit`
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
from pathlib import Path
from statistics import median
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the checkout this script sits in wins over site-packages

from spark_ergo.vllm_plugin import stage_c_nchunk as nc  # noqa: E402

H, INTER, TOP_K = 8192, 1024, 8


def emit(row: dict) -> None:
    print(json.dumps(row, allow_nan=False, default=float), flush=True)


# ---- model ------------------------------------------------------------------------------------------------------------


def run_model(args: argparse.Namespace, model: nc.CostModel = nc.MODEL, tag: str = "model") -> None:
    emit({"kind": f"{tag}.params", **dataclasses.asdict(model), "linear_ms_per_token": model.linear_ms_per_token,
          "calibrated_comm_stretch": nc.calibrate(model)})
    for row in nc.crossover_rows(model=model):
        emit({"kind": f"{tag}.crossover", **row})
    for t, a, b in ((2048, 1, 2), (4096, 2, 3), (5175, 2, 3), (8192, 2, 3), (8192, 3, 4), (8192, 2, 4),
                    (16384, 4, 5), (16384, 5, 6)):
        emit({"kind": f"{tag}.break_even", "T": t, "n_a": a, "n_b": b,
              "segment_ms_below_which_n_b_wins": nc.break_even_segment_ms(t, a, b, model)})
    for cap in (4096, nc.MODEL_CAP, 2048):
        env = {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1", "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": str(cap)}
        picks = {}
        for t in (2048, 4096, 5175, 8192, 12288, 16384):
            mc = nc.balanced_micro_chunk(t, env)
            picks[t] = [min(mc, t - lo) for lo in range(0, t, mc)]  # what _micro_chunk_plan(t, mc) cuts
        emit({"kind": f"{tag}.auto_plan", "cap": cap, "chunks": picks})
    if tag != "model":
        return
    now = nc.memory_audit(8192, 4096, drop_pending=False)["total"]
    for t in (8192, 16384):
        for mc in sorted({4096, 8192, nc.balanced_micro_chunk(t, {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1"})}):
            if mc > t:
                continue
            for drop in (False, True):
                for shared in (False, True):
                    a = nc.memory_audit(t, mc, drop_pending=drop, shared_rot=shared)
                    emit({"kind": "model.memory", "T": t, "mc": mc, "nchunk_forward": drop, "shared_rot": shared,
                          "workspaces_mib": a["workspaces"] / nc.MIB, "activations_mib": a["activations"] / nc.MIB,
                          "total_gib": a["total"] / nc.GIB, "delta_vs_today_gib": (a["total"] - now) / nc.GIB,
                          "by_name_mib": {k: v / nc.MIB for k, v in a.items() if "." in k}})


# ---- attn -------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Meta:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: object
    max_seq_len: int
    seq_lens: object
    block_table: object
    slot_mapping: object
    causal: object = True
    use_cascade: bool = False


def run_attn(args: argparse.Namespace) -> int:
    import torch
    from vllm.v1.attention.ops import triton_unified_attention as tua

    from spark_ergo.vllm_plugin.triton_attn_sm121 import _sm121_fast_unified_attention

    os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "0" if args.stock else "1"
    dev, fp8 = torch.device("cuda"), torch.float8_e4m3fn
    h_q, h_kv, d, blk = 16, 2, 128, args.block_size  # one TP4 rank of Ergo: 64/4 query heads, 8/4 KV heads
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    mixed = [(3000, 8)] * 3 + [(0, 3000), (1000, 5000)]
    cases = [
        ("single T=8192 legacy 4096+4096", [(0, 8192)], [(0, 4096), (4096, 8192)]),
        *[(f"single T=8192 balanced N={n}", [(0, 8192)], nc.balanced_bounds(8192, n)) for n in (2, 3, 4)],
        ("single T=5175 legacy 4096+1079", [(0, 5175)], [(0, 4096), (4096, 5175)]),
        *[(f"single T=5175 balanced N={n}", [(0, 5175)], nc.balanced_bounds(5175, n)) for n in (2, 3)],
        ("chunk of a long prompt ctx=30720 T=8192 N=3", [(30720, 8192)], nc.balanced_bounds(8192, 3)),
        *[(f"single T=16384 balanced N={n}", [(0, 16384)], nc.balanced_bounds(16384, n)) for n in (4, 5)],
        ("mixed 3 decode + 2 prefill, request-boundary cut", mixed, [(0, 3024), (3024, 8024)]),
        *[(f"mixed 3 decode + 2 prefill, balanced N={n}", mixed, nc.balanced_bounds(8024, n)) for n in (2, 3)],
        ("misaligned cut at 4100 (informational)", [(0, 8192)], [(0, 4100), (4100, 8192)]),
    ]
    ok = True
    for name, reqs, bounds in cases:
        lens = [c + q for c, q in reqs]
        per = max(-(-s // blk) for s in lens)
        nblocks = per * len(reqs) + 2
        table = torch.randperm(nblocks, device=dev, generator=gen)[: per * len(reqs)].view(len(reqs), per).int()
        host, slots = [0], []
        for r, (ctx, q) in enumerate(reqs):
            host.append(host[-1] + q)
            pos = torch.arange(ctx, ctx + q, device=dev)
            slots.append(table[r, pos // blk].long() * blk + pos % blk)
        t, slots = host[-1], torch.cat(slots)
        meta = Meta(t, max(q for _, q in reqs), torch.tensor(host, dtype=torch.int32, device=dev), max(lens),
                    torch.tensor(lens, dtype=torch.int32, device=dev), table, slots)
        meta.query_start_loc_cpu = torch.tensor(host, dtype=torch.int32)
        cache = (torch.randn((2, nblocks, blk, h_kv, d), device=dev, generator=gen) * 0.5).to(fp8)
        q = torch.randn((t, h_q, d), device=dev, generator=gen, dtype=torch.bfloat16) * 0.5
        kv_new = (torch.randn((2, t, h_kv, d), device=dev, generator=gen) * 0.5).to(fp8)
        ones = torch.ones((1, h_kv), dtype=torch.float32, device=dev)

        def attend(m, kc, rows, out):
            lo, hi = rows
            raw = kc.view(torch.uint8)  # the layer's KV cache update for these rows (byte copy: no fp8 index_put)
            raw[0].view(-1, h_kv, d)[m.slot_mapping] = kv_new.view(torch.uint8)[0, lo:hi]
            raw[1].view(-1, h_kv, d)[m.slot_mapping] = kv_new.view(torch.uint8)[1, lo:hi]
            n = m.seq_lens.shape[0]
            _sm121_fast_unified_attention(
                tua.unified_attention, q=q[lo:hi], k=kc[0], v=kc[1], out=out[lo:hi],
                cu_seqlens_q=m.query_start_loc, max_seqlen_q=m.max_query_len, seqused_k=m.seq_lens,
                max_seqlen_k=m.max_seq_len, softmax_scale=d ** -0.5, causal=True, window_size=window,
                block_table=m.block_table, softcap=0.0, q_descale=None,
                k_descale=ones.expand(n, h_kv), v_descale=ones.expand(n, h_kv),
            )

        informational = "informational" in name
        for window in ((-1, -1), (511, 0)):
            ref = torch.empty_like(q)
            attend(meta, cache.clone(), (0, t), ref)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            error = None
            try:
                with mock.patch.object(nc, "Q_BLOCK_ALIGN", 1) if informational else contextlib.nullcontext():
                    parts = nc.split_attn_metadata_nchunk(meta, t, bounds)
            except RuntimeError as exc:  # sync debug mode "error" raises on any GPU->CPU sync
                parts, error = None, str(exc).splitlines()[0]
            finally:
                torch.cuda.set_sync_debug_mode(0)
            synced = error is not None
            row = {"kind": "attn", "case": name, "window": window, "chunks": nc.chunk_sizes(bounds),
                   "split_ok": parts is not None, "split_synced": synced, **({"error": error} if error else {})}
            if parts is not None:
                got = torch.empty_like(q)
                kc = cache.clone()  # the new rows' slots still hold random bytes: a premature read shows up
                for m, rows in zip(parts, bounds):
                    attend(m, kc, rows, got)
                torch.cuda.synchronize()
                row.update(bit_exact=bool(torch.equal(got, ref)),
                           max_abs_diff=float((got.float() - ref.float()).abs().max()))
            row["pass"] = informational or (row["split_ok"] and not synced and row.get("bit_exact", False))
            ok &= row["pass"]
            emit(row)
    return 0 if ok else 1


# ---- moe --------------------------------------------------------------------------------------------------------------


def _synthetic_layer(experts: int, codebook: str):
    import torch

    from bench_exl3_kernels import weights
    from spark_ergo.vllm_plugin.kernels import (
        build_mgemm_ptr_tables,
        build_mixedk_bit_tables,
        prepare_safe_moe_up_svh,
    )

    up, down = weights(H, INTER, 2, experts), weights(INTER, H, 3, experts)  # Mia 2.5 bpw: 2-bit up, 3-bit down
    safe_svh, inv = prepare_safe_moe_up_svh(up[2], down[1])
    return dict(
        up_ptrs=build_mgemm_ptr_tables(up[0], up[1], safe_svh), down_ptrs=build_mgemm_ptr_tables(*down),
        bit_tables=build_mixedk_bit_tables(up[0], 2, 3), inter_size=INTER, mul1=codebook == "mul1",
        up_inv_scale_sq=inv, _keep=(up, down, safe_svh), experts=experts,
        uniform_ids=lambda rows, gen: torch.rand((rows, experts), device="cuda", generator=gen).topk(TOP_K).indices.int(),
    )


def _routing(args, layer, rows: int):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    if args.routing_fixture:
        from safetensors import safe_open

        with safe_open(args.routing_fixture, framework="pt", device="cpu") as f:
            ids = f.get_tensor("topk_ids")[:rows].cuda().int()
        if ids.shape != (rows, TOP_K) or int(ids.max()) >= layer["experts"]:
            raise SystemExit(f"--routing-fixture needs topk_ids [>= {rows}, 8] below {layer['experts']}")
        return ids
    return layer["uniform_ids"](rows, gen)


def run_moe(args: argparse.Namespace) -> int:
    import torch

    from bench_exl3_kernels import sample
    from spark_ergo.vllm_plugin import grouped_prefill as gp

    layer = _synthetic_layer(args.experts, args.codebook)
    kw = {k: v for k, v in layer.items() if k not in ("_keep", "experts", "uniform_ids")}
    ids_all = _routing(args, layer, max(args.rows))
    x_all = torch.randn((max(args.rows), H), device="cuda", dtype=torch.bfloat16)
    row_bytes = gp.fp8_b128_row_bytes(H)
    points = []
    for rows in args.rows:
        x, ids = x_all[:rows], ids_all[:rows].contiguous()
        counts = torch.bincount(ids.flatten().long(), minlength=args.experts)
        segments = int(((counts + 127) // 128).sum())
        pack = gp._workspace("pack_buf", (gp._round_up(rows, 8), TOP_K + 1, row_bytes), torch.uint8, x.device)

        def op() -> None:
            gp.grouped_prefill_fp8_tp4_pack(
                x, ids, kw["up_ptrs"], kw["down_ptrs"], kw["bit_tables"], INTER, kw["mul1"], kw["up_inv_scale_sq"], pack
            )

        op()
        torch.cuda.synchronize()
        ms = median(sample(op, args.iterations) / 1000 for _ in range(args.repeats))
        points.append((rows, segments, ms))
        emit({"kind": "moe.point", "rows": rows, "segments": segments,
              "model_segments": nc.expected_segments(rows, args.experts), "ms": ms})
    # Least squares ms = seg_ms * segments + route_ms * (8 * rows).
    sxx = sum(s * s for _, s, _ in points)
    syy = sum((8 * r) ** 2 for r, _, _ in points)
    sxy = sum(s * 8 * r for r, s, _ in points)
    bx = sum(s * m for _, s, m in points)
    by = sum(8 * r * m for r, _, m in points)
    det = sxx * syy - sxy * sxy
    seg_ms, route_ms = (bx * syy - by * sxy) / det, (sxx * by - sxy * bx) / det
    resid = max(abs(seg_ms * s + route_ms * 8 * r - m) for r, s, m in points)
    emit({"kind": "moe.fit", "segment_ms": seg_ms, "route_ms": route_ms, "max_abs_residual_ms": resid,
          "model_segment_ms": nc.MODEL.segment_ms, "experts": args.experts,
          "routing": "fixture" if args.routing_fixture else "uniform top-8"})
    if seg_ms > 0:
        measured = dataclasses.replace(nc.MODEL, segment_ms=seg_ms)
        run_model(args, dataclasses.replace(measured, comm_stretch=nc.calibrate(measured)), tag="moe.model")
    return 0


# ---- memory -----------------------------------------------------------------------------------------------------------


def run_memory(args: argparse.Namespace) -> int:
    import torch

    from spark_ergo.vllm_plugin import grouped_prefill as gp

    layer = _synthetic_layer(args.experts, args.codebook)
    dev = torch.device("cuda")
    w1 = torch.randn((H, 2048), device=dev, dtype=torch.bfloat16) * 0.02  # shared expert stand-in (TP4 local width)
    w2 = torch.randn((2048, H), device=dev, dtype=torch.bfloat16) * 0.02
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    def shared_fn(x):
        return torch.relu(x @ w1).square() @ w2

    def route_fn(x):
        ids = layer["uniform_ids"](x.shape[0], gen)
        return torch.full(ids.shape, 1.0 / TOP_K, device=dev), ids

    expert_scale = torch.ones((H,), device=dev)
    shared_scale = torch.ones((H,), device=dev)
    stubs = (
        mock.patch.object(gp, "_tp_ring", lambda group, rank, world_size: (None, 0)),
        mock.patch.object(gp, "_ring_fused_hops", lambda *a, **k: None),
        mock.patch("torch.distributed.all_gather_into_tensor", lambda out, inp, group=None: None),
    )
    for t in args.tokens:
        mcs = sorted({*args.micro_chunks, nc.balanced_micro_chunk(t, {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1"})})
        for mc in (m for m in mcs if m <= t):
            gp.clear_grouped_prefill_workspaces()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base, base_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            x = torch.randn((t, H), device=dev, dtype=torch.bfloat16)
            gp._workspace("allreduce_chunks", (t, H), torch.bfloat16, dev)  # Stage B/C wo workspace
            with stubs[0], stubs[1], stubs[2]:
                out = gp.grouped_prefill_fp8_tp4_pipelined(
                    x, shared_fn, route_fn, layer["up_ptrs"], layer["down_ptrs"], layer["bit_tables"], INTER,
                    layer["mul1"], layer["up_inv_scale_sq"], expert_scale, shared_scale, 1e-6, micro_chunk=mc,
                )
            torch.cuda.synchronize()
            ws = {}
            for (name, _, _), buf in gp._cache().items():
                if isinstance(buf, torch.Tensor):
                    ws[name] = ws.get(name, 0) + buf.numel() * buf.element_size()
            audit = nc.memory_audit(t, mc)
            emit({
                "kind": "memory", "T": t, "mc": mc, "chunks": len(range(0, t, gp._round_up(mc, 8))),
                "moe_peak_above_base_mib": (torch.cuda.max_memory_allocated() - base) / nc.MIB,
                "resident_above_base_mib": (torch.cuda.memory_allocated() - base) / nc.MIB,
                "reserved_above_base_mib": (torch.cuda.memory_reserved() - base_reserved) / nc.MIB,
                "measured_workspaces_mib": {k: v / nc.MIB for k, v in sorted(ws.items())},
                "measured_workspaces_total_mib": sum(ws.values()) / nc.MIB,
                "audit_workspaces_mib": audit["workspaces"] / nc.MIB,
                "audit_stage_c_activations_mib": audit["act.stage_c"] / nc.MIB,
                "audit_aux_hidden_mib": audit["act.aux_hidden"] / nc.MIB,
                "input_and_output_mib": (x.numel() + out.numel()) * 2 / nc.MIB,
            })
            del x, out
    gp.clear_grouped_prefill_workspaces()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("model", "attn", "moe", "memory", "all"))
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--block-size", type=int, default=64, help="KV block size (sm121 FP8 path needs >= 64)")
    parser.add_argument("--stock", action="store_true", help="stock vLLM unified attention instead of the sm121 patch")
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--codebook", choices=("mcg", "mul1"), default="mcg", help="Mia 2.5 bpw is MCG")
    parser.add_argument("--rows", type=int, nargs="+", default=(1024, 2048, 2736, 3280, 3456, 4096, 5472, 8192))
    parser.add_argument("--routing-fixture", type=Path, help="safetensors with topk_ids [rows, 8] from real prompts")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tokens", type=int, nargs="+", default=(8192, 16384))
    parser.add_argument("--micro-chunks", type=int, nargs="+", default=(4096, 8192))
    args = parser.parse_args()
    if args.command == "model":
        run_model(args)
        return 0
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        parser.error("attn/moe/memory need an SM121 (GB10) CUDA device")
    with torch.inference_mode():
        if args.command == "all":
            run_model(args)
            return max(run_attn(args), run_moe(args), run_memory(args))
        return {"attn": run_attn, "moe": run_moe, "memory": run_memory}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
