#!/usr/bin/env python3
"""Prefill RDMA ring (M20 lever 1): transport GB/s, GPU<->NIC ordering, bit-exact parity vs prefill_comm_v3 (NCCL),
and GEMM slowdown under ring traffic. One JSON object per line.

  loopback  1 rank, no torchrun: a ring of one through --loopback-hcas (both directions loop through the same
            HCA pair). Zero-copy CUDA view, both wait modes (stream mem-ops, kernel fallback), the producer /
            consumer ordering check and a GB/s sweep.
  bw        4 ranks: ordering check, then bidirectional dual-rail GB/s per rank for messages (sub-chunks) of
            128 KiB .. 8 MiB, next to NCCL P2P ring traffic of the same sizes.
  parity    4 ranks: grouped_prefill_fp8_tp4_pipelined_rdma vs _v3 and tp4_allreduce_rows_async_rdma vs _v3 on the
            same inputs; packed rows and BF16 outputs compared byte for byte. The EXL3 expert kernel is replaced by
            a deterministic FP8 fill of the pack (no weights needed); everything after it is the production path.
  gemm      4 ranks: BF16 GEMM time alone, under RDMA ring traffic and under NCCL P2P ring traffic of the same bytes.
  all       bw + parity + gemm

Inside the serving image (profile tp4-ring-exl3-250 env, i.e. SPARKNET_ROCE_PEER_HCAS / SUBNETS set):
  nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler=-fPIC -shared spark_ergo/csrc/prefill_rdma_ring.cu \
       -libverbs -lpthread -lcuda -o spark_ergo/csrc/libprefill_rdma_ring.so
  python3 scripts/bench_prefill_rdma_ring.py --mode loopback --loopback-hcas rocep1s0f1
  torchrun --nnodes 4 --nproc-per-node 1 --node-rank R --master-addr HEAD --master-port 29531 \
       scripts/bench_prefill_rdma_ring.py --mode all
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The M19 prefill wires (profile tp4-ring-exl3-250); a container started from the profile already has them.
M19_ENV = {
    "SPARK_ERGO_MOE_RING_WIRE": "nvfp4b16", "SPARK_ERGO_MOE_AG_WIRE": "fp8b128h", "SPARK_ERGO_WO_AR_WIRE": "fp8b128h",
    "SPARK_ERGO_RING_OUTLIERS": "2094", "SPARK_ERGO_RING_SCALE_BF16": "force", "SPARK_ERGO_ZERO_UNPACK_AG": "1",
    "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "3456", "SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1",
    "SPARK_ERGO_FP8_RING_SUBCHUNKS": "2", "SPARK_ERGO_RING_V3": "1",
}
SIZES = [(128 << 10) << i for i in range(7)]  # 128 KiB .. 8 MiB
MAXB = SIZES[-1]
DEPTH = 8   # receive banks per direction in flight
GROUP = 4   # iterations consumed per stream wait (double-buffered over DEPTH)


def emit(kind: str, **fields) -> None:
    print(json.dumps({"kind": kind, **fields}, sort_keys=True), flush=True)


# ------------------------------------------------------------------------------------------- raw transport

class Raw:
    """A transport-only ring (its own region / QPs / ledger) with fixed send and receive buffers."""

    def __init__(self, group, rank: int, world: int, rails, device) -> None:
        from spark_ergo.vllm_plugin import prefill_rdma_ring as rr

        self.rr, self.rank, self.world, self.device = rr, rank, world, device
        self.send = [rr.CTRL_BYTES + d * MAXB for d in (0, 1)]
        self.recv = [rr.CTRL_BYTES + 2 * MAXB + d * DEPTH * MAXB for d in (0, 1)]
        total = rr.round_up(self.recv[1] + DEPTH * MAXB, 2 << 20)
        lay = rr.Layout({}, {}, total, 0, 0, 0)
        ctx = rr.create_context(device.index or 0, rank, world, rails, lay)
        blob = rr.local_blob(ctx)
        blobs = rr._gather(blob, group) if world > 1 else [blob]
        rr.connect_and_start(ctx, blobs[(rank + 1) % world], blobs[(rank - 1) % world])
        self.ring = rr.RdmaRing(ctx, lay, device, rank)  # raises unless the region wrapped zero-copy as CUDA
        emit("raw_ring", rank=rank, world=world, rail_names=[list(r) for r in rails], region_mib=total >> 20,
             host_ptr_eq_dev_ptr=self.ring.host_ptr == self.ring.dev_ptr, **self.ring.stats())

    def pattern(self, src: int, d: int, n: int):
        import torch

        i = torch.arange(n, device=self.device, dtype=torch.int32)
        return ((i * 7 + src * 31 + d * 101) % 251).to(torch.uint8)

    def fill(self) -> None:
        for d in (0, 1):
            self.ring.view(self.send[d], MAXB).copy_(self.pattern(self.rank, d, MAXB))

    def src(self, d: int) -> int:  # who writes my direction-d receive buffers
        return (self.rank - 1) % self.world if d == 0 else (self.rank + 1) % self.world

    def enqueue(self, stream, msg: int, iters: int):
        """Queue `iters` bidirectional messages released by one gate word; returns (gate, t0, t1).

        The stream waits for the gate, then consumes GROUP iterations per wait (rx + tx of both directions) and
        frees their banks; the proxy is held back only by credits. All descriptors are posted before the
        consumer work, which is safe because they fit the descriptor ring (rr_post never blocks here)."""
        import torch

        rr, ring = self.rr, self.ring
        led = ring.led
        gate = led.new_token()
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ring.wait(stream, [gate])
        t0.record(stream)
        msgs, cons = [], []
        for i in range(iters):
            j = i % DEPTH
            for d in (0, 1):
                s = rr.slot_id(rr.KIND_MOE_RS, 0, d, j)
                u = led.use_slot(s)
                b = 2 * j + d
                bu = led.use_bank(b)
                msgs.append(rr.Msg(d, s, u, b, bu - 1, self.send[d], self.recv[d] + j * msg, msg, rr.READY_TOKEN, *gate))
                cons.append((s, u, b, bu))
        assert len(msgs) < rr.NQ
        ring.post(msgs)
        per = 2 * GROUP
        for k in range(0, len(cons), per):
            part = cons[k:k + per]
            ring.wait(stream, [w for s, u, _, _ in part for w in (rr.rx_wait(s, u), rr.tx_wait(s, u))])
            ring.write(stream, [(rr.CONSUMED_BASE + b, bu) for _, _, b, bu in part])
        t1.record(stream)
        return gate, t0, t1

    def release(self, gate) -> None:
        ctypes.c_uint32.from_address(self.ring.host_ptr + 4 * gate[0]).value = gate[1]

    def verify(self, msg: int, iters: int) -> bool:
        import torch

        ok = True
        for d in (0, 1):
            want = self.pattern(self.src(d), d, msg)
            for j in range(min(DEPTH, iters)):
                ok &= bool(torch.equal(self.ring.view(self.recv[d] + j * msg, msg), want))
        return ok

    def ordering(self, stream, sizes, iters: int) -> int:
        """GPU producer -> READY -> RDMA -> rx_done -> GPU consumer, a new value every iteration, one bank: any
        GB10 ordering hole shows up as a byte the consumer reads stale. Returns the mismatch count."""
        import torch

        rr, ring = self.rr, self.ring
        led = ring.led
        bad = torch.zeros((), dtype=torch.int64, device=self.device)

        def val(src, d, i, n):
            return (i * 37 + src * 11 + d * 5 + n) % 251

        stream.wait_stream(torch.cuda.current_stream())  # `bad` was zeroed on the current stream
        with torch.cuda.stream(stream):
            for n in sizes:
                for i in range(iters):
                    for d in (0, 1):
                        ring.view(self.send[d], n).fill_(val(self.rank, d, i, n))
                    tok = led.new_token()
                    ring.write(stream, [tok])
                    msgs, waits, cons = [], [], []
                    for d in (0, 1):
                        s = rr.slot_id(rr.KIND_WO_RS, 0, d, 0)
                        u = led.use_slot(s)
                        b = 32 + d
                        bu = led.use_bank(b)
                        msgs.append(rr.Msg(d, s, u, b, bu - 1, self.send[d], self.recv[d], n, rr.READY_TOKEN, *tok))
                        waits += [rr.rx_wait(s, u), rr.tx_wait(s, u)]
                        cons.append((rr.CONSUMED_BASE + b, bu))
                    ring.post(msgs)  # after the GPU work it depends on is queued
                    ring.wait(stream, waits)
                    for d in (0, 1):
                        bad += (ring.view(self.recv[d], n) != val(self.src(d), d, i, n)).sum()
                    ring.write(stream, cons)
        stream.synchronize()
        ring.check()
        return int(bad)

    def uma_bandwidth(self, reps: int = 20) -> None:
        """GPU copy GB/s into / out of the pinned UMA region vs plain device memory: the v3 codec kernels now read
        and write ring rows in the region, so this is their memory ceiling next to the cudaMalloc one."""
        import torch

        n = 2 * MAXB
        uma = self.ring.view(self.recv[0], n)
        a = torch.empty(n, dtype=torch.uint8, device=self.device)
        b = torch.empty_like(a)

        def gbs(dst, src):
            dst.copy_(src)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(reps):
                dst.copy_(src)
            t1.record()
            t1.synchronize()
            return round(2 * n * reps / t0.elapsed_time(t1) / 1e6, 1)  # read + write bytes

        emit("gpu_copy_gbs", rank=self.rank, mib=n >> 20, device_to_device=gbs(b, a), device_to_uma=gbs(uma, a),
             uma_to_device=gbs(a, uma))

    def sweep(self, group, stream, sizes, reps: int, budget: int = 2 << 30) -> list[dict]:
        import torch
        import torch.distributed as dist

        self.fill()
        torch.cuda.synchronize()
        out = []
        for msg in sizes:
            iters = max(GROUP, min(256, budget // (2 * msg)) // GROUP * GROUP)
            times = []
            for rep in range(reps + 1):  # rep 0 warms up
                gate, t0, t1 = self.enqueue(stream, msg, iters)
                if group is not None:
                    dist.barrier(group)
                self.release(gate)
                t1.synchronize()
                self.ring.check()
                if rep:
                    times.append(t0.elapsed_time(t1))
            ms = statistics.median(times)
            row = dict(rank=self.rank, msg_kib=msg >> 10, iters=iters, ms=round(ms, 3),
                       send_gbs=round(2 * msg * iters / ms / 1e6, 2), per_direction_gbs=round(msg * iters / ms / 1e6, 2),
                       bytes_ok=self.verify(msg, iters), rails={k: v["bytes"] for k, v in self.ring.stats()["rails"].items()})
            out.append(row)
            emit("rdma_bw", **row)
        return out


# ------------------------------------------------------------------------------------------- NCCL P2P

def nccl_ring(group, rank: int, world: int, bufs, msg: int, iters: int, stream) -> None:
    import torch
    import torch.distributed as dist

    nxt, prv = (rank + 1) % world, (rank - 1) % world
    with torch.cuda.stream(stream):
        for _ in range(iters):
            ops = [dist.P2POp(dist.isend, bufs[0][:msg], nxt, group), dist.P2POp(dist.irecv, bufs[2][:msg], prv, group),
                   dist.P2POp(dist.isend, bufs[1][:msg], prv, group), dist.P2POp(dist.irecv, bufs[3][:msg], nxt, group)]
            for r in dist.batch_isend_irecv(ops):
                r.wait()


def nccl_sweep(group, rank, world, device, stream, sizes, reps: int, budget: int = 2 << 30) -> None:
    import torch
    import torch.distributed as dist

    bufs = [torch.empty(MAXB, dtype=torch.uint8, device=device) for _ in range(4)]
    for msg in sizes:
        iters = max(GROUP, min(256, budget // (2 * msg)) // GROUP * GROUP)
        times = []
        for rep in range(reps + 1):
            dist.barrier(group)
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record(stream)
            nccl_ring(group, rank, world, bufs, msg, iters, stream)
            t1.record(stream)
            t1.synchronize()
            if rep:
                times.append(t0.elapsed_time(t1))
        ms = statistics.median(times)
        emit("nccl_p2p_bw", rank=rank, msg_kib=msg >> 10, iters=iters, ms=round(ms, 3),
             send_gbs=round(2 * msg * iters / ms / 1e6, 2), per_direction_gbs=round(msg * iters / ms / 1e6, 2))


# ------------------------------------------------------------------------------------------- GEMM slowdown

def gemm_slowdown(raw: Raw, group, cpu_group, rank, world, device, msg: int, target_ms: float) -> None:
    import torch
    import torch.distributed as dist

    a = torch.randn((8192, 8192), dtype=torch.bfloat16, device=device)
    b = torch.randn((8192, 8192), dtype=torch.bfloat16, device=device)
    c = torch.empty_like(a)
    gs, cs = torch.cuda.Stream(device), torch.cuda.Stream(device)
    gs.wait_stream(torch.cuda.current_stream())  # a, b were filled on the current stream

    def gemms(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(gs):
            e0.record(gs)
            for _ in range(n):
                torch.mm(a, b, out=c)
            e1.record(gs)
        return e0, e1

    e0, e1 = gemms(3)
    e1.synchronize()
    one = e0.elapsed_time(e1) / 3
    n = max(3, math.ceil(target_ms / one))
    e0, e1 = gemms(n)
    e1.synchronize()
    alone = e0.elapsed_time(e1)

    raw.fill()
    torch.cuda.synchronize()  # send rows written before the NIC reads them
    iters = 128  # few enough pending stream ops behind the start gate
    gate, t0, t1 = raw.enqueue(cs, msg, iters)
    raw.ring.wait(gs, [gate])  # both start at the gate
    e0, e1 = gemms(n)
    dist.barrier(cpu_group)
    raw.release(gate)
    e1.synchronize()
    t1.synchronize()
    raw.ring.check()
    with_rdma, rdma_ms = e0.elapsed_time(e1), t0.elapsed_time(t1)

    bufs = [torch.empty(MAXB, dtype=torch.uint8, device=device) for _ in range(4)]
    nccl_ring(group, rank, world, bufs, msg, 2, cs)  # P2P communicators up before timing
    cs.synchronize()
    gate = raw.ring.led.new_token()  # same start gate for NCCL and the GEMMs
    raw.ring.wait(cs, [gate])
    raw.ring.wait(gs, [gate])
    n0, n1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n0.record(cs)
    nccl_ring(group, rank, world, bufs, msg, iters, cs)
    n1.record(cs)
    e0, e1 = gemms(n)
    dist.barrier(cpu_group)
    raw.release(gate)
    e1.synchronize()
    n1.synchronize()
    with_nccl, nccl_ms = e0.elapsed_time(e1), n0.elapsed_time(n1)
    emit("gemm_slowdown", rank=rank, gemm="bf16 8192^3", gemms=n, msg_kib=msg >> 10, iters=iters,
         alone_ms=round(alone, 2), with_rdma_ms=round(with_rdma, 2), with_nccl_ms=round(with_nccl, 2),
         rdma_slowdown_pct=round(100 * (with_rdma / alone - 1), 2), nccl_slowdown_pct=round(100 * (with_nccl / alone - 1), 2),
         rdma_send_gbs=round(2 * msg * iters / rdma_ms / 1e6, 2), nccl_send_gbs=round(2 * msg * iters / nccl_ms / 1e6, 2))


# ------------------------------------------------------------------------------------------- parity vs v3

def parity(group, rank: int, device, token_counts) -> bool:
    import torch

    from spark_ergo.vllm_plugin import grouped_prefill as gp
    from spark_ergo.vllm_plugin import prefill_comm_v3 as v3
    from spark_ergo.vllm_plugin import prefill_rdma_ring as rr

    os.environ["SPARK_ERGO_RDMA_RING"] = "1"
    hidden, experts, top_k, eps = 8192, 256, 8, 1e-6
    outliers = v3.outliers_from_env(hidden)

    def fill(x, k):  # this rank's expert-k partial: deterministic, rank dependent, a wide value range
        return ((x.float() * (0.37 * k + 0.11 * rank)).sin() * (1.5 + k) + x.float() * 0.01 * rank).bfloat16()

    def fake_pack(x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
                  all_valid=True):
        rows = int(x.shape[0])
        for k in range(int(topk_ids.shape[1])):
            v3.pack_bf16(fill(x, k + 1), out_pack[:rows], v3.FP8B128, slot_idx=k + 1)

    def shared_fn(x_mc):
        return (x_mc.float() * (0.3 + 0.1 * rank)).bfloat16()

    def route_fn(x_mc):
        ids = ((x_mc[:, :top_k].float() * 977).abs().long() % experts).to(torch.int32)
        return torch.softmax(x_mc[:, top_k:2 * top_k].float(), -1), ids

    g = torch.Generator(device="cpu").manual_seed(2)
    es = (1 + 0.1 * torch.randn((experts, hidden), generator=g)).to(device)
    ss = (1 + 0.1 * torch.randn((hidden,), generator=g)).to(device)
    gp.grouped_prefill_fp8_tp4_pack = fake_pack

    def snap(res):
        torch.cuda.synchronize()
        return (res.data if isinstance(res, v3.PackedRows) else res).clone()

    def posted():
        ring = rr._STATE["ring"]
        return ring.stats()["msgs_posted"] if ring is not None else -1

    all_ok = True
    moe_cfgs = (("m19", v3.FP8B128, v3.NVFP4B16, v3.FP8B128H), ("fp8-copy", v3.FP8B128, v3.FP8B128, v3.FP8B128),
                ("homogeneous-nvfp4b16e8", v3.NVFP4B16E8, v3.NVFP4B16E8, v3.FP8B128H))
    for T in token_counts:
        x = torch.randn((T, hidden), generator=torch.Generator(device="cpu").manual_seed(T)).bfloat16().to(device)
        for name, local, wire, fmt_ag in moe_cfgs:
            for packed in (True, False):
                for rep in range(2):  # the second call reuses the other AllGather buffer and the advanced ledger
                    args = (x, shared_fn, route_fn, None, None, None, 0, False, None, es, ss, eps)
                    kw = dict(group=group, rank=rank, world_size=4, wire=wire, fmt_ag=fmt_ag, outliers=outliers,
                              local=local, return_packed=packed)
                    want = snap(v3.grouped_prefill_fp8_tp4_pipelined_v3(*args, **kw))
                    before = posted()
                    got = snap(rr.grouped_prefill_fp8_tp4_pipelined_rdma(*args, **kw))
                    used = posted() > before
                    same = bool(torch.equal(want, got))
                    all_ok &= same and used
                    emit("parity_moe", rank=rank, tokens=T, cfg=name, packed=packed, rep=rep, rdma_used=used,
                         bit_exact=same, differing_bytes=int((want.view(torch.uint8) != got.view(torch.uint8)).sum()))
        for packed in (False, True):
            for scaled in (False, True):
                ws0 = torch.randn((T, hidden), generator=torch.Generator(device="cpu").manual_seed(100 + rank))
                ws0 = ws0.bfloat16().to(device)
                xs = (torch.rand((T,), generator=torch.Generator(device="cpu").manual_seed(7)) * 4 + 0.01).to(device)
                wsc = (torch.rand((hidden,), generator=torch.Generator(device="cpu").manual_seed(8)) * 2 + 0.01).to(device)
                cut = max(1, (T * 37) // 72)
                res = {}
                for path in ("v3", "rdma"):
                    ws = ws0.clone()
                    fn = v3.tp4_allreduce_rows_async_v3 if path == "v3" else rr.tp4_allreduce_rows_async_rdma
                    outs, before = [], posted()
                    for lo, hi in ((0, cut), (cut, T)):
                        r = fn(ws, lo, hi, group, rank, 4, None, outliers, packed,
                               xs[lo:hi] if scaled else None, wsc if scaled else None)
                        ev = r[0] if packed else r
                        torch.cuda.current_stream().wait_event(ev)
                        outs.append(snap(r[1]) if packed else None)
                    res[path] = (torch.cat(outs) if packed else snap(ws), posted() > before)
                same = bool(torch.equal(res["v3"][0], res["rdma"][0]))
                all_ok &= same and res["rdma"][1]
                emit("parity_wo", rank=rank, tokens=T, packed=packed, scaled=scaled, rdma_used=res["rdma"][1],
                     bit_exact=same)
    ring = rr._STATE["ring"]
    emit("parity_summary", rank=rank, all_bit_exact_and_rdma_used=all_ok,
         ring_stats=ring.stats() if ring is not None else None)
    return all_ok


# ------------------------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("loopback", "bw", "parity", "gemm", "all"), default="all")
    ap.add_argument("--loopback-hcas", default="", help="rail HCA(s) of the 1-rank ring, e.g. rocep1s0f1[,roceP2p1s0f1]")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tokens", default="8192,1001,72", help="parity token counts")
    ap.add_argument("--gemm-ms", type=float, default=50.0, help="GEMM loop length (about the 128-message comm loop)")
    ap.add_argument("--gemm-msg-kib", type=int, default=8192)
    args = ap.parse_args()
    for k, v in M19_ENV.items():
        os.environ.setdefault(k, v)

    import torch

    from spark_ergo.vllm_plugin import prefill_rdma_ring as rr

    if args.mode == "loopback":
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        names = ([n for n in args.loopback_hcas.split(",") if n]
                 or list(rr.neighbor_hcas(int(os.environ.get("SPARK_ERGO_RANK", "0")))[0]))
        rails = ((names[0], names[-1]), (names[0], names[-1]))
        ok = True
        for mode in ("auto", "kernel"):
            if mode == "kernel":
                os.environ["SPARK_ERGO_RDMA_WAIT_MODE"] = "kernel"
            raw = Raw(None, 0, 1, rails, device)
            stream = torch.cuda.Stream(device)
            if mode == "auto":
                raw.uma_bandwidth()
            bad = raw.ordering(stream, (4 << 10, 64 << 10, 1 << 20, 4 << 20), 100)
            rows = raw.sweep(None, stream, SIZES if mode == "auto" else SIZES[::3], args.reps)
            ok &= bad == 0 and all(r["bytes_ok"] for r in rows)
            emit("loopback", requested=mode, wait_mode=raw.ring.stats()["wait_mode"], ordering_mismatches=bad,
                 bytes_ok=all(r["bytes_ok"] for r in rows), stats=raw.ring.stats())
            torch.cuda.synchronize()
            raw.ring.close()
        os.environ.pop("SPARK_ERGO_RDMA_WAIT_MODE", None)
        return 0 if ok else 1

    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 4:
        raise SystemExit("bw / parity / gemm need 4 ranks (torchrun --nnodes 4 --nproc-per-node 1)")
    group = dist.group.WORLD
    cpu_group = dist.new_group(backend="gloo")
    ok = True
    if args.mode in ("bw", "gemm", "all"):
        raw = Raw(group, rank, world, rr.neighbor_hcas(rank), device)
        stream = torch.cuda.Stream(device)
        if args.mode in ("bw", "all"):
            raw.uma_bandwidth()
            bad = raw.ordering(stream, (4 << 10, 64 << 10, 1 << 20, 4 << 20), 100)
            emit("ordering", rank=rank, mismatches=bad, wait_mode=raw.ring.stats()["wait_mode"])
            rows = raw.sweep(cpu_group, stream, SIZES, args.reps)
            nccl_sweep(group, rank, world, device, stream, SIZES, args.reps)
            ok &= bad == 0 and all(r["bytes_ok"] for r in rows)
        if args.mode in ("gemm", "all"):
            gemm_slowdown(raw, group, cpu_group, rank, world, device, args.gemm_msg_kib << 10, args.gemm_ms)
    if args.mode in ("parity", "all"):
        ok &= parity(group, rank, device, [int(t) for t in args.tokens.split(",") if t])
    dist.barrier(group)
    emit("done", rank=rank, ok=ok)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
