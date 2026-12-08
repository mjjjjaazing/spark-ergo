"""prefill_rdma_ring without torch, CUDA or ibverbs (`python3 -m unittest tests/test_prefill_rdma_ring.py`).

The core test is a 4-rank simulator: it runs the module's own plan builders and stream choreography (`run_moe_mc`,
`run_wo`, `layer_grant`) against a model of the proxy (per-slot serialization, READY tokens, bank credits, NIC
reads and writes at random times, out-of-order completions) under random interleavings, and checks every
collective's bytes on every rank, buffer guards, and deadlock freedom across MoE + wo calls that share RS banks.

CProxyOverFakeVerbs builds spark_ergo/csrc/prefill_rdma_ring.cu unmodified (host side, clang CUDA mode) against
stub CUDA / verbs headers and a fake RC NIC (in order per QP, random order across QPs, delayed send completions,
key bounds per HCA), then runs the same scenarios through the real proxy threads and the real ctypes layer.
Skipped when clang++ has no CUDA front end.
"""

from __future__ import annotations

import random
import re
import struct
import subprocess
import sys
import unittest
from collections import deque
from pathlib import Path

from spark_ergo.vllm_plugin import grouped_prefill as gp
from spark_ergo.vllm_plugin import prefill_rdma_ring as rr

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "spark_ergo" / "csrc" / "prefill_rdma_ring.cu"
M32 = 0xFFFFFFFF

# Simulated row formats: lanes 0..3 carry values (summed mod 2^32), the rest a checksum, so a torn, stale-format
# or misaligned row fails to decode. All-zero bytes decode to zeros (the pad-row rule of the real codecs).
LANES = {"local": 12, "wire": 8, "ag": 6, "wo": 8}
SALT = {"local": 11, "wire": 22, "ag": 33, "wo": 44}


def rbytes(fmt: str) -> int:
    return 4 * LANES[fmt]


def enc(fmt: str, vals) -> bytes:
    n = LANES[fmt]
    return struct.pack(f"<{n}I", *([v & M32 for v in vals] +
                                   [(vals[i % 4] * 2654435761 + 97 * i + SALT[fmt]) & M32 for i in range(4, n)]))


def dec(fmt: str, raw) -> list[int]:
    lanes = struct.unpack(f"<{LANES[fmt]}I", bytes(raw))
    if not any(lanes):
        return [0, 0, 0, 0]
    vals = list(lanes[:4])
    if bytes(raw) != enc(fmt, vals):
        raise AssertionError(f"torn or misaligned {fmt} row")
    return vals


def vadd(a, b):
    return [(x + y) & M32 for x, y in zip(a, b)]


def cyc_ge(a: int, b: int) -> bool:
    return ((a - b) & M32) < 0x80000000


def vals(*key) -> list[int]:
    h = 0
    for k in key:
        h = (h * 1000003 + k + 7) & M32
    return [(h >> (3 * lane)) % 1000 for lane in range(4)]


GUARD = b"\xA5" * 64


def sim_layout(top_k: int, t_all: int, slot_rows: int, wo_rows: int):
    """Small region: same buffer names as plan_layout, each followed by a guard band."""
    sizes = {}
    sw = (top_k + 1) * rbytes("wire")
    sizes["stage_0"] = sizes["stage_1"] = slot_rows // 8 * sw
    rs = max(slot_rows // 8 * sw, round_up(wo_rows, 8) // 8 * rbytes("wo"))
    for k in range(3):
        for d in (0, 1):
            sizes[f"rs_{k}_{d}"] = rs
    sizes["moe_ag_0"] = sizes["moe_ag_1"] = t_all * rbytes("ag")
    sizes["wo_pack"] = round_up(wo_rows, 8) * rbytes("wo")
    sizes["wo_ag_0"] = sizes["wo_ag_1"] = (t_all + 8) * rbytes("wo")
    off, cur = {}, 0
    for name, n in sizes.items():
        off[name] = cur
        cur += n + len(GUARD)
    return off, sizes, cur


def round_up(n: int, m: int) -> int:
    return -(-n // m) * m


class SimRank:
    def __init__(self, sim: "Sim", r: int, region, lay) -> None:
        self.sim, self.r = sim, r
        self.region = region
        off, sizes, _ = lay
        for name, o in off.items():
            self.region[o + sizes[name]:o + sizes[name] + len(GUARD)] = GUARD
        self.words: dict[int, int] = {}
        self.streams = {n: deque() for n in ("main", "add", "comm")}
        self.queue: list[rr.Msg] = []
        self.rx_done = [0] * rr.NSLOT
        self.tx_done = [0] * rr.NSLOT
        self.rx_complete: set[tuple[int, int]] = set()
        self.credit: dict[tuple[int, int], int] = {}
        self.fired: set[int] = set()
        self.packs: dict[int, bytearray] = {}
        self.ws: dict[int, list[int]] = {}
        self.out: dict[int, list[int]] = {}
        self.led = rr.Ledger()
        self.parity = {"moe": 0, "wo": 0}
        self.last_done: dict[int, int] = {}
        self.wo_need = 0

    def word(self, idx: int) -> int:
        return self.words.get(idx, 0)


class SimBackend:
    """The backend interface run_moe_mc / run_wo drive, queuing items on simulated streams."""

    def __init__(self, rk: SimRank, run_op) -> None:
        self.rk, self.run_op = rk, run_op

    def wait_event(self, s, ev):
        self.rk.streams[s].append(("wait_event", ev))

    def record(self, s):
        ev = self.rk.sim.new_event()
        self.rk.streams[s].append(("record", ev))
        return ev

    def wait(self, s, waits):
        if waits:
            self.rk.streams[s].append(("wait", tuple(waits)))

    def write(self, s, writes):
        if writes:
            self.rk.streams[s].append(("write", tuple(writes)))

    def step(self, s, st):
        self.wait(s, st.waits)
        for op in st.ops:
            self.rk.streams[s].append(("op", op, self.run_op))
        self.write(s, st.writes)

    def op(self, s, op):
        self.rk.streams[s].append(("op", op, self.run_op))

    def post(self, msgs):
        self.rk.sim.post(self.rk, msgs)


class Sim:
    WINDOW = 48  # the proxy only looks at the oldest pending descriptors: deadlock freedom must not need more
    CREDITS = True

    def __init__(self, seed: int, lay) -> None:
        self.rng = random.Random(seed)
        self.lay = lay
        self.ranks = [SimRank(self, r, bytearray(lay[2]), lay) for r in range(4)]
        self.inflight: list[dict] = []
        self.links = {(a, b): deque() for a in range(4) for b in ((a + 1) % 4, (a - 1) % 4)}
        self.ev = 0
        self.checks = 0

    def new_event(self) -> int:
        self.ev += 1
        return self.ev

    def post(self, rk: SimRank, msgs) -> None:
        rk.queue.extend(msgs)

    @staticmethod
    def peer(r: int, d: int) -> int:
        return (r + 1) % 4 if d == rr.CW else (r - 1) % 4

    # -- proxy model
    def postable(self, rk: SimRank, m: rr.Msg) -> bool:
        if not cyc_ge(rk.tx_done[m.slot], m.use - 1):
            return False
        ready = (rk.word(m.ready_idx) if m.ready_kind == rr.READY_TOKEN else rk.rx_done[m.ready_idx])
        return cyc_ge(ready, m.ready_val) and (not self.CREDITS or cyc_ge(rk.credit.get((m.dir, m.bank), 0), m.need))

    def item_ready(self, rk: SimRank, item) -> bool:
        if item[0] == "wait":
            return all(cyc_ge(rk.word(i), v) for i, v in item[1])
        if item[0] == "wait_event":
            return item[1] in rk.fired
        return True

    def run_item(self, rk: SimRank, item) -> None:
        kind = item[0]
        if kind == "write":
            for idx, v in item[1]:
                rk.words[idx] = v & M32
                if rr.CONSUMED_BASE <= idx < rr.CONSUMED_BASE + rr.NBANK:  # proxy forwards it to both neighbours
                    b = idx - rr.CONSUMED_BASE
                    self.links[rk.r, (rk.r + 1) % 4].append((rr.CCW, b, v))
                    self.links[rk.r, (rk.r - 1) % 4].append((rr.CW, b, v))
        elif kind == "op":
            item[2](item[1])
        elif kind == "record":
            rk.fired.add(item[1])
        elif kind == "fn":
            item[1]()

    def actions(self):
        acts = []
        for rk in self.ranks:
            for name, q in rk.streams.items():
                if q and self.item_ready(rk, q[0]):
                    acts.append(("stream", rk, name))
            for i, m in enumerate(rk.queue[:self.WINDOW]):
                if self.postable(rk, m):
                    acts.append(("post", rk, i))
        for t in self.inflight:
            if "data" not in t:
                acts.append(("read", t))
            elif not t["delivered"]:
                acts.append(("deliver", t))
            else:
                if not t["rx"]:
                    acts.append(("rx", t))
                if not t["tx"]:
                    acts.append(("tx", t))
        for link, q in self.links.items():
            if q:
                acts.append(("credit", link))
        return acts

    def do(self, act) -> None:
        kind = act[0]
        if kind == "stream":
            _, rk, name = act
            self.run_item(rk, rk.streams[name].popleft())
        elif kind == "post":
            _, rk, i = act
            m = rk.queue.pop(i)
            assert not any(t["src"] == rk.r and t["m"].slot == m.slot for t in self.inflight), "slot not serialized"
            self.inflight.append({"src": rk.r, "m": m, "delivered": False, "rx": False, "tx": False})
        elif kind == "read":  # the NIC reads the source at some point after the post
            t = act[1]
            m = t["m"]
            t["data"] = bytes(self.ranks[t["src"]].region[m.src_off:m.src_off + m.nbytes])
        elif kind == "deliver":
            t = act[1]
            m = t["m"]
            dst = self.ranks[self.peer(t["src"], m.dir)]
            dst.region[m.dst_off:m.dst_off + m.nbytes] = t["data"]
            t["delivered"] = True
        elif kind == "rx":  # the receiver's proxy sees the IMM(s); rx_done advances in use order per slot
            t = act[1]
            m = t["m"]
            dst = self.ranks[self.peer(t["src"], m.dir)]
            dst.rx_complete.add((m.slot, m.use))
            pending = sum(1 for s, _ in dst.rx_complete if s == m.slot)
            assert pending < rr.RX_WIN, "receiver use window overflow (the C proxy fails hard here)"
            while (m.slot, (dst.rx_done[m.slot] + 1) & M32) in dst.rx_complete:
                dst.rx_complete.remove((m.slot, (dst.rx_done[m.slot] + 1) & M32))
                dst.rx_done[m.slot] = (dst.rx_done[m.slot] + 1) & M32
            dst.words[rr.RX_BASE + m.slot] = dst.rx_done[m.slot]
            t["rx"] = True
        elif kind == "tx":
            t = act[1]
            m = t["m"]
            src = self.ranks[t["src"]]
            assert src.tx_done[m.slot] == (m.use - 1) & M32
            src.tx_done[m.slot] = m.use
            src.words[rr.TX_BASE + m.slot] = m.use
            t["tx"] = True
        elif kind == "credit":
            frm, to = act[1]
            d, b, v = self.links[frm, to].popleft()
            self.ranks[to].credit[d, b] = v
        if kind in ("rx", "tx") and act[1]["rx"] and act[1]["tx"]:
            self.inflight.remove(act[1])

    def run(self) -> None:
        while True:
            acts = self.actions()
            if not acts:
                busy = [(rk.r, n, q[0][:2]) for rk in self.ranks for n, q in rk.streams.items() if q]
                stuck = [(rk.r, m) for rk in self.ranks for m in rk.queue[:2]]
                if busy or stuck or self.inflight:
                    raise AssertionError(f"deadlock: streams {busy[:6]} queues {stuck[:4]}")
                break
            self.do(self.rng.choice(acts))
        off, sizes, _ = self.lay
        for rk in self.ranks:
            for name, o in off.items():
                assert rk.region[o + sizes[name]:o + sizes[name] + len(GUARD)] == GUARD, f"{name} overrun"


TOP_K = 2


def host_moe(sim: Sim, rk: SimRank, call: int, num_tokens: int, micro_chunk: int, homogeneous: bool,
             packed: bool, n_sub: int, caller_waits: bool = True):
    """The host side of grouped_prefill_fp8_tp4_pipelined_rdma, on simulated streams. `caller_waits=False`: the
    caller does not consume the result before its next call (own pack slots per call; verify returned)."""
    off = sim.lay[0]
    lf = "wire" if homogeneous else "local"
    sl, sw, sa = (TOP_K + 1) * rbytes(lf), (TOP_K + 1) * rbytes("wire"), rbytes("ag")
    plan = gp._micro_chunk_plan(num_tokens, micro_chunk, rk.r)
    be_main = SimBackend(rk, None)
    rk.parity["moe"] ^= 1
    bank = rr.BANK_MOE_AG + rk.parity["moe"]
    out_base = off[f"moe_ag_{rk.parity['moe']}"]
    grant, need = rr.layer_grant(rk.led, bank)
    if grant:
        if bank in rk.last_done:
            be_main.wait_event("main", rk.last_done[bank])
        be_main.write("main", grant)
    n_slots = min(2, len(plan))
    comm_done = []
    for idx, (lo, hi, t_pad, _valid) in enumerate(plan):
        slot = idx % n_slots
        chunk = t_pad // 4
        rows = hi - lo
        if idx >= n_slots:
            be_main.wait_event("main", comm_done[idx - n_slots])
        buf = rk.packs.setdefault(slot if caller_waits else (call, slot), bytearray(max(p[2] for p in plan) * sl))

        def compute(buf=buf, idx=idx, chunk=chunk, rows=rows, t_pad=t_pad):
            for s in range(4):
                for i in range(chunk):
                    for k in range(TOP_K + 1):
                        o = (s * chunk + i) * sl + k * rbytes(lf)
                        buf[o:o + rbytes(lf)] = (enc(lf, vals(call, idx, rk.r, s, i, k)) if s * chunk + i < rows
                                                 else bytes(rbytes(lf)))

        rk.streams["main"].append(("fn", compute))
        cd = be_main.record("main")
        mc = rr.plan_moe_call(rk.led, rk.r, t_pad, rows, n_sub, TOP_K, rbytes(lf), rbytes("wire"), sa, homogeneous,
                              off, out_base + lo * sa, bank, need)

        def run_op(op, buf=buf, lo=lo):
            def at(sp):
                return (rk.region if sp.space == rr.REGION else buf), sp.off

            ob, oo = at(op.out) if op.out else (None, 0)
            ab, ao = at(op.a)
            if op.kind == "copy":
                ob[oo:oo + op.rows * sw] = ab[ao:ao + op.rows * sl]
            elif op.kind in ("transcode", "add"):
                bb, bo = at(op.b) if op.b else (None, 0)
                for q in range(op.rows * (TOP_K + 1)):
                    v = dec(lf, ab[ao + q * rbytes(lf):ao + (q + 1) * rbytes(lf)])
                    if bb is not None:
                        v = vadd(v, dec("wire", bb[bo + q * rbytes("wire"):bo + (q + 1) * rbytes("wire")]))
                    ob[oo + q * rbytes("wire"):oo + (q + 1) * rbytes("wire")] = enc("wire", v)
            elif op.kind == "combine":
                bb, bo = at(op.b)
                for t in range(op.rows):
                    acc = [0, 0, 0, 0]
                    for k in range(TOP_K + 1):
                        qa, qb = ao + t * sl + k * rbytes(lf), bo + t * sw + k * rbytes("wire")
                        acc = vadd(acc, vadd(dec(lf, ab[qa:qa + rbytes(lf)]), dec("wire", bb[qb:qb + rbytes("wire")])))
                    ob[oo + t * sa:oo + (t + 1) * sa] = enc("ag", acc)
            elif op.kind == "unpack":
                for t in range(op.rows):
                    rk.out[lo + t] = dec("ag", ab[ao + t * sa:ao + (t + 1) * sa])
            else:
                raise AssertionError(op.kind)

        unpack = None if packed else rr.Op("unpack", rows, a=rr.Span(rr.REGION, out_base + lo * sa, sa))
        comm_done.append(rr.run_moe_mc(SimBackend(rk, run_op), mc, "add", "comm", cd, unpack))
    rk.last_done[bank] = comm_done[-1]
    if caller_waits:
        be_main.wait_event("main", comm_done[-1])

    def verify():
        for idx, (lo, hi, t_pad, _valid) in enumerate(plan):
            chunk = t_pad // 4
            for t in range(hi - lo):
                s, i = divmod(t, chunk)
                want = [0, 0, 0, 0]
                for r in range(4):
                    for k in range(TOP_K + 1):
                        want = vadd(want, vals(call, idx, r, s, i, k))
                got = (dec("ag", rk.region[out_base + (lo + t) * sa:out_base + (lo + t + 1) * sa]) if packed
                       else rk.out[lo + t])
                assert got == want, f"moe call {call} rank {rk.r} row {lo + t}: {got} != {want}"
                sim.checks += 1

    if not caller_waits:
        return verify
    rk.streams["main"].append(("fn", verify))


def host_wo(sim: Sim, rk: SimRank, call: int, lo: int, hi: int, packed: bool, n_sub: int, caller_waits: bool = True):
    """The host side of tp4_allreduce_rows_async_rdma (+ the caller reading the rows after the event)."""
    off = sim.lay[0]
    rb = rbytes("wo")

    def gemm():
        for row in range(lo, hi):
            rk.ws[row] = vals(call, rk.r, row)

    rk.streams["main"].append(("fn", gemm))
    be_main = SimBackend(rk, None)
    ready = be_main.record("main")
    grant = []
    if lo == 0:
        rk.parity["wo"] ^= 1
        grant, rk.wo_need = rr.layer_grant(rk.led, rr.BANK_WO_AG + rk.parity["wo"])
    bank = rr.BANK_WO_AG + rk.parity["wo"]
    out_base = off[f"wo_ag_{rk.parity['wo']}"]
    rows = hi - lo
    t_pad = round_up(max(rows, 1), 8)
    plan = rr.plan_wo_call(rk.led, rk.r, t_pad, rows, n_sub, rb, off, out_base + lo * rb, bank, rk.wo_need)

    def run_op(op):
        if op.kind == "wo_pack":
            p = off["wo_pack"]
            for t in range(t_pad):
                rk.region[p + t * rb:p + (t + 1) * rb] = enc("wo", rk.ws[lo + t]) if t < rows else bytes(rb)
        elif op.kind == "add":
            for t in range(op.rows):
                a = dec("wo", rk.region[op.a.off + t * rb:op.a.off + (t + 1) * rb])
                b = dec("wo", rk.region[op.b.off + t * rb:op.b.off + (t + 1) * rb])
                rk.region[op.out.off + t * rb:op.out.off + (t + 1) * rb] = enc("wo", vadd(a, b))
        elif op.kind == "unpack":
            for t in range(op.rows):
                rk.ws[lo + t] = dec("wo", rk.region[op.a.off + t * rb:op.a.off + (t + 1) * rb])
        else:
            raise AssertionError(op.kind)

    unpack = None if packed else rr.Op("unpack", rows, a=rr.Span(rr.REGION, out_base + lo * rb, rb))
    done = rr.run_wo(SimBackend(rk, run_op), plan, "comm", ready, grant, unpack)
    rk.last_done[bank] = done
    if caller_waits:
        be_main.wait_event("main", done)

    def verify():
        for row in range(lo, hi):
            want = [0, 0, 0, 0]
            for r in range(4):
                want = vadd(want, vals(call, r, row))
            got = (dec("wo", rk.region[out_base + row * rb:out_base + (row + 1) * rb]) if packed else rk.ws[row])
            assert got == want, f"wo call {call} rank {rk.r} row {row}: {got} != {want}"
            sim.checks += 1

    if not caller_waits:
        return verify
    rk.streams["main"].append(("fn", verify))


def scenario(seed: int, homogeneous: bool = False, layers: int = 3, n_sub: int = 2, make=None) -> Sim:
    """Per layer: wo AllReduce in two row chunks (a padded one), then the MoE ring over three micro-chunks (the
    last padded, smaller geometry). Packed / unpacked alternate, so both AllGather modes share the parity banks."""
    T = 72
    sim = (make or Sim)(seed, sim_layout(TOP_K, round_up(T, 8), 32, 40))
    call = 0
    for layer in range(layers):
        for lo, hi in ((0, 37), (37, T)):
            call += 1
            for rk in sim.ranks:
                host_wo(sim, rk, call, lo, hi, packed=layer % 2 == 0, n_sub=n_sub)
        call += 1
        for rk in sim.ranks:
            host_moe(sim, rk, call, T, 32, homogeneous, packed=layer % 2 == 1, n_sub=n_sub)
    sim.run()
    return sim


# --------------------------------------------- the real C proxy over a fake verbs NIC (host-only build, no GPU)

STUB_CUDA_H = r"""#pragma once
#include <stdint.h>
#include <stddef.h>
typedef int CUresult; enum { CUDA_SUCCESS = 0 };
typedef unsigned long long CUdeviceptr; typedef int CUdevice; typedef unsigned int cuuint32_t; typedef unsigned long long cuuint64_t;
typedef struct CUstream_st *CUstream;
typedef enum { CU_STREAM_MEM_OP_WAIT_VALUE_32 = 1, CU_STREAM_MEM_OP_WRITE_VALUE_32 = 2 } CUstreamBatchMemOpType;
enum { CU_STREAM_WAIT_VALUE_GEQ = 0, CU_STREAM_WAIT_VALUE_FLUSH = 1 << 30, CU_STREAM_WRITE_VALUE_DEFAULT = 0 };
typedef enum { CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98 } CUdevice_attribute;
struct CUstreamMemOpWaitValueParams_st { CUstreamBatchMemOpType operation; CUdeviceptr address; union { cuuint32_t value; cuuint64_t value64; }; unsigned int flags; CUdeviceptr alias; };
struct CUstreamMemOpWriteValueParams_st { CUstreamBatchMemOpType operation; CUdeviceptr address; union { cuuint32_t value; cuuint64_t value64; }; unsigned int flags; CUdeviceptr alias; };
typedef union { CUstreamBatchMemOpType operation; struct CUstreamMemOpWaitValueParams_st waitValue; struct CUstreamMemOpWriteValueParams_st writeValue; cuuint64_t pad[6]; } CUstreamBatchMemOpParams;
extern "C" {
CUresult cuStreamWriteValue32(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CUresult cuStreamWaitValue32(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams *, unsigned int);
CUresult cuGetErrorString(CUresult, const char **);
CUresult cuDeviceGet(CUdevice *, int);
CUresult cuDeviceGetAttribute(int *, CUdevice_attribute, CUdevice);
}
"""

STUB_CUDA_RUNTIME_H = r"""#pragma once
#include "cuda.h"
#ifdef __CUDA__
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#else
#define __global__
#define __device__
#endif
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
typedef struct CUstream_st *cudaStream_t;
typedef int cudaError_t; enum { cudaSuccess = 0 };
enum { cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaStreamNonBlocking = 1 };
enum cudaMemcpyKind { cudaMemcpyDefault = 4 };
extern "C" {
unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void * = 0);
cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);
cudaError_t cudaSetDevice(int); cudaError_t cudaFree(void *); cudaError_t cudaGetLastError(void);
const char *cudaGetErrorString(cudaError_t);
cudaError_t cudaHostAlloc(void **, size_t, unsigned); cudaError_t cudaFreeHost(void *);
cudaError_t cudaHostGetDevicePointer(void **, void *, unsigned);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned); cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaMemcpyAsync(void *, const void *, size_t, cudaMemcpyKind, cudaStream_t);
}
__device__ void __nanosleep(unsigned);
__device__ void __threadfence_system(void);
"""

STUB_VERBS_H = r"""#pragma once
#include <stdint.h>
#include <stddef.h>
struct ibv_device; struct ibv_context; struct ibv_pd; struct ibv_cq;
struct ibv_mr { uint32_t lkey, rkey; };
struct ibv_qp { uint32_t qp_num; };
union ibv_gid { uint8_t raw[16]; };
enum ibv_gid_type { IBV_GID_TYPE_IB, IBV_GID_TYPE_ROCE_V1, IBV_GID_TYPE_ROCE_V2 };
struct ibv_gid_entry { union ibv_gid gid; uint32_t gid_index, port_num, gid_type, ndev_ifindex; };
enum ibv_mtu { IBV_MTU_256 = 1, IBV_MTU_4096 = 5 };
enum ibv_port_state { IBV_PORT_DOWN = 1, IBV_PORT_ACTIVE = 4 };
struct ibv_port_attr { enum ibv_port_state state; enum ibv_mtu active_mtu; int gid_tbl_len; uint16_t lid; };
enum { IBV_ACCESS_LOCAL_WRITE = 1, IBV_ACCESS_REMOTE_WRITE = 2 };
enum ibv_qp_type { IBV_QPT_RC = 2 };
struct ibv_qp_cap { uint32_t max_send_wr, max_recv_wr, max_send_sge, max_recv_sge, max_inline_data; };
struct ibv_qp_init_attr { void *qp_context; struct ibv_cq *send_cq, *recv_cq; void *srq; struct ibv_qp_cap cap; enum ibv_qp_type qp_type; int sq_sig_all; };
enum ibv_qp_state { IBV_QPS_RESET, IBV_QPS_INIT, IBV_QPS_RTR, IBV_QPS_RTS };
struct ibv_global_route { union ibv_gid dgid; uint32_t flow_label; uint8_t sgid_index, hop_limit, traffic_class; };
struct ibv_ah_attr { struct ibv_global_route grh; uint16_t dlid; uint8_t sl, src_path_bits, static_rate, is_global, port_num; };
struct ibv_qp_attr { enum ibv_qp_state qp_state; enum ibv_mtu path_mtu; uint32_t rq_psn, sq_psn, dest_qp_num; unsigned qp_access_flags; struct ibv_ah_attr ah_attr; uint16_t pkey_index; uint8_t max_rd_atomic, max_dest_rd_atomic, min_rnr_timer, port_num, timeout, retry_cnt, rnr_retry; };
enum { IBV_QP_STATE = 1, IBV_QP_ACCESS_FLAGS = 8, IBV_QP_PKEY_INDEX = 16, IBV_QP_PORT = 32, IBV_QP_AV = 128, IBV_QP_PATH_MTU = 256, IBV_QP_TIMEOUT = 512, IBV_QP_RETRY_CNT = 1024, IBV_QP_RNR_RETRY = 2048, IBV_QP_RQ_PSN = 4096, IBV_QP_MAX_QP_RD_ATOMIC = 8192, IBV_QP_MIN_RNR_TIMER = 32768, IBV_QP_SQ_PSN = 65536, IBV_QP_MAX_DEST_RD_ATOMIC = 131072, IBV_QP_DEST_QPN = 1048576 };
struct ibv_sge { uint64_t addr; uint32_t length, lkey; };
struct ibv_recv_wr { uint64_t wr_id; struct ibv_recv_wr *next; struct ibv_sge *sg_list; int num_sge; };
enum ibv_wr_opcode { IBV_WR_RDMA_WRITE, IBV_WR_RDMA_WRITE_WITH_IMM };
enum { IBV_SEND_SIGNALED = 2, IBV_SEND_INLINE = 8 };
struct ibv_send_wr { uint64_t wr_id; struct ibv_send_wr *next; struct ibv_sge *sg_list; int num_sge; enum ibv_wr_opcode opcode; unsigned send_flags; union { uint32_t imm_data; uint32_t invalidate_rkey; }; union { struct { uint64_t remote_addr; uint32_t rkey; } rdma; } wr; };
enum ibv_wc_status { IBV_WC_SUCCESS };
enum ibv_wc_opcode { IBV_WC_SEND, IBV_WC_RDMA_WRITE, IBV_WC_RECV = 128, IBV_WC_RECV_RDMA_WITH_IMM };
struct ibv_wc { uint64_t wr_id; enum ibv_wc_status status; enum ibv_wc_opcode opcode; uint32_t vendor_err, byte_len; uint32_t imm_data; };
extern "C" {
struct ibv_device **ibv_get_device_list(int *); void ibv_free_device_list(struct ibv_device **);
const char *ibv_get_device_name(struct ibv_device *); struct ibv_context *ibv_open_device(struct ibv_device *);
int ibv_close_device(struct ibv_context *); int ibv_query_port(struct ibv_context *, uint8_t, struct ibv_port_attr *);
int ibv_query_gid_ex(struct ibv_context *, uint32_t, uint32_t, struct ibv_gid_entry *, uint32_t);
struct ibv_pd *ibv_alloc_pd(struct ibv_context *); int ibv_dealloc_pd(struct ibv_pd *);
struct ibv_mr *ibv_reg_mr(struct ibv_pd *, void *, size_t, int); int ibv_dereg_mr(struct ibv_mr *);
struct ibv_cq *ibv_create_cq(struct ibv_context *, int, void *, void *, int); int ibv_destroy_cq(struct ibv_cq *);
struct ibv_qp *ibv_create_qp(struct ibv_pd *, struct ibv_qp_init_attr *); int ibv_destroy_qp(struct ibv_qp *);
int ibv_modify_qp(struct ibv_qp *, struct ibv_qp_attr *, int);
int ibv_post_recv(struct ibv_qp *, struct ibv_recv_wr *, struct ibv_recv_wr **);
int ibv_post_send(struct ibv_qp *, struct ibv_send_wr *, struct ibv_send_wr **);
int ibv_poll_cq(struct ibv_cq *, int, struct ibv_wc *); const char *ibv_wc_status_str(enum ibv_wc_status);
}
"""

FAKE_NIC_CPP = r"""// Fake verbs NIC + CUDA runtime for host-only tests of prefill_rdma_ring.cu (no GPU, no RDMA hardware).
// RC semantics: each QP's WRs are placed in order; a background "NIC" thread picks QPs at random, so rails and
// directions interleave arbitrarily. Every WRITE checks lkey / rkey bounds; WRITE_WITH_IMM needs a posted recv.
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

struct ibv_device { char name[32]; int idx; };
struct ibv_context { int dev; };
struct ibv_pd { int dev; };
struct ibv_cq { std::deque<ibv_wc> q; };
struct fake_mr { ibv_mr pub; uint64_t addr, len; int dev; };
struct pending { ibv_send_wr wr; ibv_sge sge; uint8_t inl[16]; int is_inline; };
struct late_cqe { std::chrono::steady_clock::time_point at; ibv_wc wc; };
struct fake_qp { ibv_qp pub; ibv_cq *cq; uint32_t dest; int recvs, dev; std::deque<pending> sq; std::deque<late_cqe> late; };

// Never destroyed: the detached NIC thread runs until the process exits, past static destructors.
static std::mutex &mu = *new std::mutex;
static std::vector<fake_qp *> &qps = *new std::vector<fake_qp *>;
static std::vector<fake_mr *> &mrs = *new std::vector<fake_mr *>;
static std::once_flag nic_once;
static std::mt19937 &rng = *new std::mt19937(1);
static ibv_device devs[64];
static ibv_device *dev_list[65];
static std::atomic<uint64_t> fake_writes{0};
static unsigned cqe_delay_us = 0;  // send completions trail placement by up to this (in order per QP), like ACKs

static fake_mr *find_mr(uint32_t key, uint64_t addr, uint64_t len, int dev) {  // a key works on its own HCA only
    if (key == 0 || key > mrs.size() || mrs[key - 1] == nullptr) return nullptr;
    fake_mr *m = mrs[key - 1];
    return m->dev == dev && addr >= m->addr && addr + len <= m->addr + m->len ? m : nullptr;
}

static void nic_loop() {
    for (;;) {
        {
            std::lock_guard<std::mutex> g(mu);
            auto now = std::chrono::steady_clock::now();
            std::vector<fake_qp *> ready;
            for (fake_qp *q : qps) {
                while (q && !q->late.empty() && q->late.front().at <= now) {
                    q->cq->q.push_back(q->late.front().wc);
                    q->late.pop_front();
                }
                if (q && !q->sq.empty()) ready.push_back(q);
            }
            if (!ready.empty()) {
                fake_qp *q = ready[rng() % ready.size()];
                pending &p = q->sq.front();
                fake_qp *d = q->dest && q->dest <= qps.size() ? qps[q->dest - 1] : nullptr;
                int imm = p.wr.opcode == IBV_WR_RDMA_WRITE_WITH_IMM;
                if (d != nullptr && imm && d->recvs == 0) continue;  // RNR: retry later (rnr_retry = 7)
                uint64_t len = p.wr.num_sge ? p.sge.length : 0;
                const void *src = p.is_inline ? (const void *)p.inl : (const void *)(uintptr_t)p.sge.addr;
                int ok = d != nullptr && (len == 0 || p.is_inline || find_mr(p.sge.lkey, p.sge.addr, len, q->dev)) &&
                         (len == 0 || find_mr(p.wr.wr.rdma.rkey, p.wr.wr.rdma.remote_addr, len, d->dev));
                ibv_wc wc;
                memset(&wc, 0, sizeof(wc));
                wc.wr_id = p.wr.wr_id;
                if (!ok) {
                    wc.status = (ibv_wc_status)10;  // remote access error
                    q->cq->q.push_back(wc);
                    q->sq.pop_front();
                    continue;
                }
                if (len) memcpy((void *)(uintptr_t)p.wr.wr.rdma.remote_addr, src, len);
                fake_writes++;
                if (imm) {
                    ibv_wc r;
                    memset(&r, 0, sizeof(r));
                    r.opcode = IBV_WC_RECV_RDMA_WITH_IMM;
                    r.imm_data = p.wr.imm_data;
                    d->recvs--;
                    d->cq->q.push_back(r);
                }
                if (p.wr.send_flags & IBV_SEND_SIGNALED) {
                    wc.opcode = IBV_WC_RDMA_WRITE;
                    auto at = now + std::chrono::microseconds(cqe_delay_us ? rng() % cqe_delay_us : 0);
                    if (!q->late.empty() && q->late.back().at > at) at = q->late.back().at;
                    q->late.push_back(late_cqe{at, wc});
                }
                q->sq.pop_front();
                continue;
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

extern "C" {
void fake_nic_seed(unsigned s, unsigned delay_us) { std::lock_guard<std::mutex> g(mu); rng.seed(s); cqe_delay_us = delay_us; }
uint64_t fake_nic_writes(void) { return fake_writes.load(); }
void fake_store_release(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
uint32_t fake_load_acquire(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

ibv_device **ibv_get_device_list(int *num) {
    for (int i = 0; i < 64; i++) {
        snprintf(devs[i].name, sizeof(devs[i].name), "fake%d", i);
        devs[i].idx = i;
        dev_list[i] = &devs[i];
    }
    dev_list[64] = nullptr;
    *num = 64;
    return dev_list;
}
void ibv_free_device_list(ibv_device **) {}
const char *ibv_get_device_name(ibv_device *d) { return d->name; }
ibv_context *ibv_open_device(ibv_device *d) { return new ibv_context{d->idx}; }
int ibv_close_device(ibv_context *c) { delete c; return 0; }
int ibv_query_port(ibv_context *, uint8_t, ibv_port_attr *a) {
    memset(a, 0, sizeof(*a));
    a->state = IBV_PORT_ACTIVE;
    a->active_mtu = IBV_MTU_4096;
    a->gid_tbl_len = 2;
    return 0;
}
int ibv_query_gid_ex(ibv_context *c, uint32_t, uint32_t i, ibv_gid_entry *e, uint32_t) {
    if (i != 1) return ENODATA;
    memset(e, 0, sizeof(*e));
    e->gid.raw[10] = e->gid.raw[11] = 0xff;
    e->gid.raw[12] = 10, e->gid.raw[15] = (uint8_t)(c->dev + 1);
    e->gid_type = IBV_GID_TYPE_ROCE_V2;
    return 0;
}
ibv_pd *ibv_alloc_pd(ibv_context *c) { return new ibv_pd{c->dev}; }
int ibv_dealloc_pd(ibv_pd *p) { delete p; return 0; }
ibv_mr *ibv_reg_mr(ibv_pd *pd, void *addr, size_t len, int) {
    std::lock_guard<std::mutex> g(mu);
    fake_mr *m = new fake_mr;
    m->dev = pd->dev;
    m->pub.lkey = m->pub.rkey = (uint32_t)mrs.size() + 1;
    m->addr = (uint64_t)(uintptr_t)addr, m->len = len;
    mrs.push_back(m);
    return &m->pub;
}
int ibv_dereg_mr(ibv_mr *m) {
    std::lock_guard<std::mutex> g(mu);
    mrs[m->lkey - 1] = nullptr;
    delete (fake_mr *)m;
    return 0;
}
ibv_cq *ibv_create_cq(ibv_context *, int, void *, void *, int) { return new ibv_cq; }
int ibv_destroy_cq(ibv_cq *c) { std::lock_guard<std::mutex> g(mu); delete c; return 0; }
ibv_qp *ibv_create_qp(ibv_pd *pd, ibv_qp_init_attr *a) {
    std::call_once(nic_once, [] { std::thread(nic_loop).detach(); });
    std::lock_guard<std::mutex> g(mu);
    fake_qp *q = new fake_qp;
    q->pub.qp_num = (uint32_t)qps.size() + 1;
    q->cq = a->send_cq;
    q->dest = 0, q->recvs = 0, q->dev = pd->dev;
    qps.push_back(q);
    return &q->pub;
}
int ibv_destroy_qp(ibv_qp *q) {
    std::lock_guard<std::mutex> g(mu);
    qps[q->qp_num - 1] = nullptr;
    delete (fake_qp *)q;
    return 0;
}
int ibv_modify_qp(ibv_qp *q, ibv_qp_attr *a, int mask) {
    std::lock_guard<std::mutex> g(mu);
    if (mask & IBV_QP_DEST_QPN) ((fake_qp *)q)->dest = a->dest_qp_num;
    return 0;
}
int ibv_post_recv(ibv_qp *q, ibv_recv_wr *w, ibv_recv_wr **) {
    std::lock_guard<std::mutex> g(mu);
    for (; w; w = w->next) ((fake_qp *)q)->recvs++;
    return 0;
}
int ibv_post_send(ibv_qp *q, ibv_send_wr *w, ibv_send_wr **bad) {
    std::lock_guard<std::mutex> g(mu);
    fake_qp *f = (fake_qp *)q;
    for (; w; w = w->next) {
        pending p;
        memset(&p, 0, sizeof(p));
        p.wr = *w;
        p.wr.next = nullptr;
        if (w->num_sge) p.sge = *w->sg_list;
        if (w->send_flags & IBV_SEND_INLINE) {
            if (!w->num_sge || w->sg_list->length > sizeof(p.inl)) return *bad = w, EINVAL;
            memcpy(p.inl, (const void *)(uintptr_t)w->sg_list->addr, w->sg_list->length);
            p.is_inline = 1;
        }
        f->sq.push_back(p);
    }
    return 0;
}
int ibv_poll_cq(ibv_cq *c, int n, ibv_wc *wc) {
    std::lock_guard<std::mutex> g(mu);
    int k = 0;
    for (; k < n && !c->q.empty(); k++) {
        wc[k] = c->q.front();
        c->q.pop_front();
    }
    return k;
}
const char *ibv_wc_status_str(ibv_wc_status) { return "fake completion error"; }

cudaError_t cudaSetDevice(int) { return 0; }
cudaError_t cudaFree(void *) { return 0; }
cudaError_t cudaGetLastError(void) { return 0; }
const char *cudaGetErrorString(cudaError_t) { return "fake cuda"; }
cudaError_t cudaHostAlloc(void **p, size_t n, unsigned) { return posix_memalign(p, 4096, n) ? 2 : 0; }
cudaError_t cudaFreeHost(void *p) { free(p); return 0; }
cudaError_t cudaHostGetDevicePointer(void **d, void *h, unsigned) { *d = h; return 0; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned) { return 1; }  // no mem-ops: kernel mode
cudaError_t cudaStreamDestroy(cudaStream_t) { return 0; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, cudaMemcpyKind, cudaStream_t) { memcpy(d, s, n); return 0; }
cudaError_t cudaConfigureCall(dim3, dim3, size_t, cudaStream_t) { return 1; }
cudaError_t cudaSetupArgument(const void *, size_t, size_t) { return 1; }
cudaError_t cudaLaunch(const void *) { return 1; }
void **__cudaRegisterFatBinary(void *) { static void *h; return &h; }
void __cudaRegisterFatBinaryEnd(void **) {}
void __cudaUnregisterFatBinary(void **) {}
void __cudaRegisterFunction(void **, const char *, char *, const char *, int, void *, void *, void *, void *, int *) {}
CUresult cuStreamWriteValue32(CUstream, CUdeviceptr, cuuint32_t, unsigned int) { return 1; }
CUresult cuStreamWaitValue32(CUstream, CUdeviceptr, cuuint32_t, unsigned int) { return 1; }
CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams *, unsigned int) { return 1; }
CUresult cuGetErrorString(CUresult, const char **s) { *s = "fake"; return 0; }
CUresult cuDeviceGet(CUdevice *, int) { return 1; }
CUresult cuDeviceGetAttribute(int *, CUdevice_attribute, CUdevice) { return 1; }
}
"""


def build_fake_ring(tmp: Path) -> Path | None:
    """libprefill_rdma_ring.cu (host side, unmodified) + FAKE_NIC_CPP, or None when no clang with CUDA mode."""
    import shutil

    cxx = shutil.which("clang++")
    if cxx is None:
        return None
    (tmp / "infiniband").mkdir()
    for name, text in (("cuda.h", STUB_CUDA_H), ("cuda_runtime.h", STUB_CUDA_RUNTIME_H),
                       ("infiniband/verbs.h", STUB_VERBS_H), ("fake.cpp", FAKE_NIC_CPP)):
        (tmp / name).write_text(text)
    (tmp / "probe.cu").write_text("#include <cuda_runtime.h>\n__global__ void k() {}\n")
    cuda = [cxx, "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "--cuda-gpu-arch=sm_90",
            "-std=c++17", "-O1", "-fPIC", "-I", str(tmp)]
    if subprocess.run(cuda + ["-fsyntax-only", str(tmp / "probe.cu")], capture_output=True).returncode:
        return None  # this clang has no CUDA front end
    lib = tmp / "libfake_ring.so"
    for cmd in (cuda + ["-Wall", "-Werror", "-c", str(CU), "-o", str(tmp / "ring.o")],
                [cxx, "-std=c++17", "-O1", "-fPIC", "-I", str(tmp), "-c", str(tmp / "fake.cpp"), "-o", str(tmp / "fake.o")],
                [cxx, "-shared", str(tmp / "ring.o"), str(tmp / "fake.o"), "-o", str(lib), "-lpthread"]):
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode:
            raise AssertionError(f"{' '.join(cmd)}\n{out.stderr}")
    return lib


class CSim(Sim):
    """Sim whose proxy and NIC are the real prefill_rdma_ring.cu proxy threads over the fake NIC: streams, ops and
    verification as in Sim, but descriptors go through rr_post, waits and writes are acquire / release accesses to
    the C region's control words, and every byte moves by (fake) RDMA."""

    def __init__(self, seed: int, lay) -> None:
        import ctypes

        off, sizes, cur = lay
        off = {k: v + rr.CTRL_BYTES for k, v in off.items()}
        total = round_up(rr.CTRL_BYTES + cur, rr.ALIGN)
        self.rng = random.Random(seed)
        self.lay = (off, sizes, total)
        self.ev = 0
        self.checks = 0
        self.lib, fake = rr._lib(), CSim.fake
        fake.fake_nic_seed(seed, 3000)
        layout = rr.Layout({}, {}, total, 0, 0, 0)
        self.ctxs = [rr.create_context(0, r, 4, ((f"fake{4 * r}", f"fake{4 * r + 1}"),
                                                 (f"fake{4 * r + 2}", f"fake{4 * r + 3}")), layout,
                                       env={"SPARKNET_ROCE_TIMEOUT_MS": "5000"})
                     for r in range(4)]
        blobs = [rr.local_blob(c) for c in self.ctxs]
        for r, c in enumerate(self.ctxs):
            rr.connect_and_start(c, blobs[(r + 1) % 4], blobs[(r - 1) % 4])
        self.ranks = []
        for r, c in enumerate(self.ctxs):
            base = self.lib.rr_region(c)
            rk = SimRank(self, r, memoryview((ctypes.c_ubyte * total).from_address(base)).cast("B"), self.lay)
            rk.base = base
            self.ranks.append(rk)

    def word(self, rk: SimRank, idx: int) -> int:
        return CSim.fake.fake_load_acquire(rk.base + 4 * idx)

    def item_ready(self, rk: SimRank, item) -> bool:
        if item[0] == "wait":
            return all(cyc_ge(self.word(rk, i), v) for i, v in item[1])
        return super().item_ready(rk, item)

    def run_item(self, rk: SimRank, item) -> None:
        if item[0] == "write":
            for idx, v in item[1]:
                CSim.fake.fake_store_release(rk.base + 4 * idx, v & M32)
        else:
            super().run_item(rk, item)

    def post(self, rk: SimRank, msgs) -> None:
        arr = (rr._Desc * len(msgs))(*[rr._Desc(m.src_off, m.dst_off, m.nbytes, m.ready_kind, m.ready_idx,
                                                m.ready_val & M32, m.dir, m.slot, m.use & M32, m.bank, m.need & M32)
                                       for m in msgs])
        assert self.lib.rr_post(self.ctxs[rk.r], arr, len(msgs)) == 0, self.lib.rr_error(self.ctxs[rk.r])

    def run(self) -> None:
        import time

        try:
            last = time.monotonic()
            while True:
                acts = [(rk, n) for rk in self.ranks for n, q in rk.streams.items() if q and self.item_ready(rk, q[0])]
                if acts:
                    rk, n = self.rng.choice(acts)
                    self.run_item(rk, rk.streams[n].popleft())
                    last = time.monotonic()
                    continue
                if not any(q for rk in self.ranks for q in rk.streams.values()):
                    break
                for c in self.ctxs:
                    if self.lib.rr_failed(c):
                        raise AssertionError(f"proxy failed: {self.lib.rr_error(c).decode()}")
                if time.monotonic() - last > 10:
                    busy = [(rk.r, n, q[0][:2]) for rk in self.ranks for n, q in rk.streams.items() if q]
                    raise AssertionError(f"deadlock over the C proxy: {busy[:6]}")
                time.sleep(0.0002)
            off, sizes, _ = self.lay
            for rk in self.ranks:
                for name, o in off.items():
                    assert bytes(rk.region[o + sizes[name]:o + sizes[name] + len(GUARD)]) == GUARD, f"{name} overrun"
            for c in self.ctxs:
                st = {k: self.lib.rr_stat(c, i) for i, k in enumerate(rr.STAT_NAMES)}
                assert st["msgs_posted"] == st["msgs_completed"] > 0 and not self.lib.rr_failed(c), st
        finally:
            for c in self.ctxs:
                self.lib.rr_destroy(c)


class CProxyOverFakeVerbs(unittest.TestCase):
    """prefill_rdma_ring.cu's proxy (descriptor scan, READY / serialization / credit gating, rail striping, IMM
    counting and the receive window, tx/rx publication, credit pushes, addressing of ep[n][r] <-> peer ep[1 - n][r])
    built host-only and run against a fake RC NIC that reorders across QPs and bounds-checks every key."""

    @classmethod
    def setUpClass(cls):
        import ctypes
        import os
        import tempfile

        cls.tmp = tempfile.TemporaryDirectory()
        lib = build_fake_ring(Path(cls.tmp.name))
        if lib is None:
            raise unittest.SkipTest("needs clang++ with a CUDA front end")
        cls.old = os.environ.get("SPARK_ERGO_PREFILL_RDMA_RING_LIB")
        os.environ["SPARK_ERGO_PREFILL_RDMA_RING_LIB"] = str(lib)
        rr._lib.cache_clear()
        fake = ctypes.CDLL(str(lib))
        fake.fake_load_acquire.restype = ctypes.c_uint32
        fake.fake_load_acquire.argtypes = [ctypes.c_void_p]
        fake.fake_store_release.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        fake.fake_nic_seed.argtypes = [ctypes.c_uint, ctypes.c_uint]
        CSim.fake = fake

    @classmethod
    def tearDownClass(cls):
        import os

        if cls.old is None:
            os.environ.pop("SPARK_ERGO_PREFILL_RDMA_RING_LIB", None)
        else:
            os.environ["SPARK_ERGO_PREFILL_RDMA_RING_LIB"] = cls.old
        rr._lib.cache_clear()
        cls.tmp.cleanup()

    def test_moe_and_wo_layers_through_the_c_proxy(self):
        for seed in range(2):
            sim = scenario(500 + seed, layers=2, make=CSim)
            self.assertEqual(sim.checks, 2 * 4 * (72 + 72))

    def test_unordered_wo_then_moe_needs_the_c_credits(self):
        for seed in range(3):
            sim = CSim(600 + seed, sim_layout(TOP_K, 72, 32, 72))
            verifies = [host_wo(sim, rk, 1, 0, 72, True, 2, caller_waits=False) for rk in sim.ranks]
            verifies += [host_moe(sim, rk, 2, 72, 32, False, True, 2, caller_waits=False) for rk in sim.ranks]
            sim.run()
            for v in verifies:
                v()

    def test_loopback_rank_dual_rail_relay_and_validation(self):
        import ctypes
        import time

        lib = rr._lib()
        CSim.fake.fake_nic_seed(7, 3000)
        ctx = rr.create_context(0, 0, 1, (("fake60", "fake61"), ("fake62", "fake63")),
                                rr.Layout({}, {}, 1 << 20, 0, 0, 0), env={})
        try:
            blob = rr.local_blob(ctx)
            rr.connect_and_start(ctx, blob, blob)  # a 1-rank ring: both neighbours are me
            base = lib.rr_region(ctx)
            mv = memoryview((ctypes.c_ubyte * (1 << 20)).from_address(base)).cast("B")
            src, dst, n = rr.CTRL_BYTES, rr.CTRL_BYTES + (256 << 10), 100_000
            mv[src:src + n] = bytes(i % 251 for i in range(n))
            descs = [rr._Desc(src, dst, n, rr.READY_TOKEN, 5, 1, rr.CW, 3, 1, 0, 0),
                     rr._Desc(src, dst + 200_000, 100, rr.READY_TOKEN, 5, 1, rr.CCW, 9, 1, 1, 0),
                     rr._Desc(src, dst + 300_000, 0, rr.READY_RX, 3, 1, rr.CW, 4, 1, 2, 0),
                     # two uses of one slot ready at once: the second waits for the first's send completion
                     rr._Desc(src, dst + 400_000, 1000, rr.READY_TOKEN, 5, 1, rr.CW, 7, 1, 3, 0),
                     rr._Desc(src + 1000, dst + 401_000, 1000, rr.READY_TOKEN, 5, 1, rr.CW, 7, 2, 3, 0)]
            self.assertEqual(lib.rr_post(ctx, (rr._Desc * len(descs))(*descs), len(descs)), 0)
            time.sleep(0.02)

            def w(i):
                return CSim.fake.fake_load_acquire(base + 4 * i)

            self.assertEqual(w(rr.RX_BASE + 3), 0)  # READY word not written yet: nothing moved
            CSim.fake.fake_store_release(base + 4 * 5, 1)
            want = (1, 1, 1, 1, 1, 2, 2)
            t0 = time.monotonic()
            while tuple(w(i) for i in (rr.RX_BASE + 3, rr.RX_BASE + 9, rr.RX_BASE + 4, rr.TX_BASE + 3,
                                       rr.TX_BASE + 4, rr.RX_BASE + 7, rr.TX_BASE + 7)) != want:
                self.assertLess(time.monotonic() - t0, 5, lib.rr_error(ctx))
                time.sleep(0.001)
            self.assertEqual(bytes(mv[dst:dst + n]), bytes(mv[src:src + n]))
            self.assertEqual(bytes(mv[dst + 200_000:dst + 200_100]), bytes(mv[src:src + 100]))
            self.assertEqual(bytes(mv[dst + 400_000:dst + 402_000]), bytes(mv[src:src + 2000]))
            rails = [lib.rr_ep_stat(ctx, d, r, 0) for d in (0, 1) for r in (0, 1)]
            self.assertEqual(rails, [50048 + 2 * 512, 49952 + 2 * 488, 64, 36])  # rail_split of 100000, 1000, 100
            stats = {k: lib.rr_stat(ctx, i) for i, k in enumerate(rr.STAT_NAMES)}
            self.assertEqual((stats["imms_received"], stats["msgs_posted"], stats["msgs_completed"]), (9, 5, 5))
            bad = rr._Desc(src, 64, 16, rr.READY_TOKEN, 5, 1, rr.CW, 5, 1, 0, 0)  # would overwrite control words
            self.assertEqual(lib.rr_post(ctx, (rr._Desc * 1)(bad), 1), -1)
            self.assertFalse(lib.rr_failed(ctx))
        finally:
            lib.rr_destroy(ctx)


class RingProtocolSimulation(unittest.TestCase):
    def test_staged_moe_and_wo_random_interleavings(self):
        for seed in range(6):
            sim = scenario(seed)
            self.assertEqual(sim.checks, 3 * 4 * (72 + 72))

    def test_homogeneous_moe_and_single_subchunk(self):
        for seed in range(3):
            scenario(100 + seed, homogeneous=True, layers=2, n_sub=1)

    def test_simulator_catches_missing_send_completion_waits(self):
        """Sensitivity: without tx waits the stage rows can be rewritten under the NIC; the simulator must see it."""
        orig = rr.tx_wait
        rr.tx_wait = lambda slot, use: (rr.TX_BASE + slot, 0)
        try:
            failures = 0
            for seed in range(6):
                try:
                    scenario(200 + seed, layers=2)
                except AssertionError:
                    failures += 1
            self.assertGreater(failures, 0)
        finally:
            rr.tx_wait = orig

    def test_bank_credits_guard_unordered_back_to_back_calls(self):
        """Inside a model step every bank reuse is already causal (a sender's next write into my bank needs my
        next hop, which my in-order add / comm stream runs after my earlier add), so credits are not load-bearing
        there. They are when a MoE call follows a wo AllReduce whose result the caller did not wait for: MoE hop 0
        rides the add stream and can overtake the receiver's wo adds (comm stream) on the shared RS banks. With
        credits the bytes stay exact; without them the simulator sees the corruption."""

        def back_to_back(seed):
            sim = Sim(seed, sim_layout(TOP_K, 72, 32, 72))
            verifies = [host_wo(sim, rk, 1, 0, 72, True, 2, caller_waits=False) for rk in sim.ranks]
            verifies += [host_moe(sim, rk, 2, 72, 32, False, True, 2, caller_waits=False) for rk in sim.ranks]
            sim.run()
            for v in verifies:
                v()

        for seed in range(6):
            back_to_back(400 + seed)
        Sim.CREDITS = False
        try:
            failures = 0
            for seed in range(12):
                try:
                    back_to_back(400 + seed)
                except AssertionError:
                    failures += 1
            self.assertGreater(failures, 0)
        finally:
            Sim.CREDITS = True


class PlanShape(unittest.TestCase):
    def test_slots_banks_and_sub_bounds(self):
        ids = {rr.slot_id(kind, k, d, j) for kind in range(4) for k in range(3) for d in (0, 1)
               for j in range(rr.MAX_SUB)}
        self.assertEqual(len(ids), 4 * 6 * rr.MAX_SUB)
        self.assertLess(max(ids), rr.NSLOT)
        self.assertLess(rr.BANK_WO_AG + 1, rr.NBANK)
        self.assertEqual(rr.sub_bounds(432, 2), [0, 216, 432])
        self.assertEqual(rr.sub_bounds(1, 4), [0, 1])
        self.assertEqual(rr.sub_bounds(1000, 99)[-1], 1000)
        self.assertEqual(len(rr.sub_bounds(1000, 99)), rr.MAX_SUB + 1)

    def test_rs_shards_match_v3_ring_order(self):
        for rank in range(4):
            self.assertEqual(rr.rs_shards(rank, 2)[1], rank)  # last hop lands on the owner's shard
            for k in range(2):  # an add's output is the next hop's send
                self.assertEqual(rr.rs_shards(rank, k)[1], rr.rs_shards(rank, k + 1)[0])
                self.assertEqual(rr.rs_shards(rank, k)[3], rr.rs_shards(rank, k + 1)[2])

    def test_moe_plan_counts_and_need(self):
        led = rr.Ledger()
        off = sim_layout(8, 8192, 3456, 8192)[0]
        p1 = rr.plan_moe_call(led, 1, 3456, 3456, 2, 8, 8448, 4656, 8352, False, off, off["moe_ag_0"], 6, 0)
        self.assertEqual(len(p1.msgs), 3 * 2 * 2 * 2)  # RS + AG, 3 hops x 2 dirs x 2 sub-chunks
        self.assertEqual(len(p1.tail_waits), 3 * 2 * 2 * 2)
        rs = [m for m in p1.msgs if m.slot < rr.slot_id(rr.KIND_MOE_AG, 0, 0, 0)]
        self.assertTrue(all(m.need == 0 and m.use == 1 for m in rs))
        self.assertEqual(sum(m.nbytes for m in rs), 3 * 2 * 432 * 9 * 4656)  # hops x directions x c_half rows
        p2 = rr.plan_moe_call(led, 1, 3456, 3456, 2, 8, 8448, 4656, 8352, False, off, off["moe_ag_0"], 6, 0)
        rs2 = [m for m in p2.msgs if m.slot < rr.slot_id(rr.KIND_MOE_AG, 0, 0, 0)]
        self.assertTrue(all(m.need == 1 and m.use == 2 for m in rs2))
        ag = [m for m in p1.msgs if m not in rs]
        self.assertEqual(sum(m.nbytes for m in ag), 3 * 864 * 8352)  # every non-owned chunk, once per rank
        relays = [m for m in ag if m.ready_kind == rr.READY_RX]
        self.assertEqual(len(relays), 2 * 2 * 2)
        self.assertEqual({m.src_off for m in relays} & {m.src_off for m in ag if m.ready_kind == rr.READY_TOKEN},
                         set())

    def test_wo_plan_clips_pad_rows(self):
        led = rr.Ledger()
        off = sim_layout(8, 64, 32, 64)[0]
        rb = 32
        plan = rr.plan_wo_call(led, 3, 40, 37, 1, rb, off, off["wo_ag_0"], 8, 0)
        ag = [m for m in plan.msgs if m.slot >= rr.slot_id(rr.KIND_WO_AG, 0, 0, 0)]
        self.assertTrue(all(m.src_off + m.nbytes <= off["wo_ag_0"] + 37 * rb for m in ag))
        final = [op for st in plan.steps for op in st.ops if op.kind == "add" and op.out.off >= off["wo_ag_0"]]
        self.assertTrue(all(op.out.off + op.rows * rb <= off["wo_ag_0"] + 37 * rb for op in final))

    def test_rail_split_and_imm(self):
        for n in (0, 16, 64, 4096, 1 << 20, 4656 * 9 * 216, 18_102_528, 8352 * 1024):
            parts = rr.rail_split(n, 512 << 10)
            self.assertEqual(sum(p[2] for p in parts), n)
            self.assertEqual([p[1] for p in parts], sorted(p[1] for p in parts))
            covered = 0
            for _rail, o, ln in parts:
                self.assertEqual(o, covered)
                covered += ln
            for rail in (0, 1):
                self.assertLessEqual(sum(1 for p in parts if p[0] == rail), rr.MAX_WR)
            if n >= 128:
                self.assertEqual({p[0] for p in parts}, {0, 1})
                self.assertEqual([p for p in parts if p[0] == 1][0][1] % 64, 0)
        self.assertEqual(rr.rail_split(0, 4096), [(0, 0, 0)])
        for slot, use, n_imm in ((0, 0, 1), (255, 255, 2), (191, 1, 2), (7, rr.IMM_USE_MASK, 1)):
            self.assertEqual(rr.imm_unpack(rr.imm_pack(slot, use, n_imm)), (slot, use, n_imm))
        self.assertEqual(rr.imm_pack(3, 257, 2), (3 << 24) | (1 << 23) | 257)
        self.assertEqual(rr.imm_unpack(rr.imm_pack(3, rr.IMM_USE_MASK + 2, 1))[1], 1)  # use wraps at 2^23

    def test_ledger_wraps_without_zero_token(self):
        led = rr.Ledger()
        led.token = M32 - 1
        self.assertEqual(led.new_token()[1], M32)
        idx, val = led.new_token()
        self.assertEqual(val, 1)
        self.assertEqual(idx, rr.READY_BASE + 1)


M19_ENV = {
    "SPARK_ERGO_RDMA_RING": "1", "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "3456",
    "SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1", "SPARK_ERGO_MOE_RING_WIRE": "nvfp4b16",
    "SPARK_ERGO_MOE_AG_WIRE": "fp8b128h", "SPARK_ERGO_WO_AR_WIRE": "fp8b128h", "SPARK_ERGO_RING_OUTLIERS": "2094",
}


class LayoutAndEnv(unittest.TestCase):
    def test_m19_footprint_within_512_mib(self):
        lay = rr.plan_layout(8192, M19_ENV)
        self.assertEqual(lay.slot_rows, 3456)
        self.assertEqual(lay.size["stage_0"], 432 * 9 * 4656)
        self.assertEqual(lay.size["rs_0_0"], 432 * 9 * 4656)  # MoE bank bigger than the wo need (1024 x 8352)
        self.assertEqual(lay.size["moe_ag_0"], 8192 * 8352)
        self.assertEqual(lay.size["wo_ag_0"], 8200 * 8352)
        self.assertEqual(lay.size["wo_pack"], 8192 * 8352)
        self.assertLessEqual(lay.total, rr.region_budget_bytes(M19_ENV))
        self.assertEqual(lay.total >> 20, 466)
        offs = sorted((o, n) for n, o in lay.off.items())
        for (o1, n1), (o2, _) in zip(offs, offs[1:]):
            self.assertLessEqual(o1 + lay.size[n1], o2)
            self.assertEqual(o2 % rr.ALIGN, 0)
        self.assertGreaterEqual(offs[0][0], rr.CTRL_BYTES)

    def test_layout_without_wires_is_empty_and_mc_cap(self):
        self.assertEqual(rr.plan_layout(8192, {}).off, {})
        self.assertEqual(rr.slot_rows_cap(8192, {}), 2048)
        self.assertEqual(rr.slot_rows_cap(8192, {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1"}), 3456)
        self.assertEqual(rr.slot_rows_cap(1000, {"SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "3456"}), 1000)

    def test_neighbor_hcas_and_subnets_from_node_map(self):
        env = {"SPARKNET_ROCE_PEER_HCAS": '{"1":["rocep1s0f1","roceP2p1s0f1"],"3":["rocep1s0f0","roceP2p1s0f0"]}',
               "SPARKNET_ROCE_SUBNETS": '{"rocep1s0f1":"10.40.0.0/24","roceP2p1s0f1":"10.41.0.0/24",'
                                        '"rocep1s0f0":"10.40.3.0/24","roceP2p1s0f0":"10.41.3.0/24"}'}
        cw, ccw = rr.neighbor_hcas(0, env)
        self.assertEqual(cw, ("rocep1s0f1", "roceP2p1s0f1"))
        self.assertEqual(ccw, ("rocep1s0f0", "roceP2p1s0f0"))
        self.assertEqual(rr.hca_subnet("roceP2p1s0f1", env), ((10 << 24) | (41 << 16), 24))
        self.assertEqual(rr.hca_subnet("x", {}), (0, 0))
        with self.assertRaises(ValueError):
            rr.neighbor_hcas(0, {})
        with self.assertRaises(ValueError):
            rr.neighbor_hcas(1, env)  # needs peers 2 and 0; the map names 1 and 3
        self.assertTrue(rr.enabled({"SPARK_ERGO_RDMA_RING": "1"}))
        self.assertFalse(rr.enabled({}))


class CudaSourceContract(unittest.TestCase):
    def test_constants_match_cuda_source(self):
        src = CU.read_text()
        defs = dict(re.findall(r"^#define (RR_[A-Z0-9_]+) (\d+)\b", src, re.M))
        want = {"RR_ABI": rr.ABI, "RR_NQ": rr.NQ, "RR_N_READY": rr.N_READY, "RR_NSLOT": rr.NSLOT,
                "RR_NBANK": rr.NBANK, "RR_READY_BASE": rr.READY_BASE, "RR_RX_BASE": rr.RX_BASE,
                "RR_TX_BASE": rr.TX_BASE, "RR_CONSUMED_BASE": rr.CONSUMED_BASE, "RR_CREDIT_BASE": rr.CREDIT_BASE,
                "RR_STATUS_BASE": rr.STATUS_BASE, "RR_CTRL_BYTES": rr.CTRL_BYTES, "RR_MAX_WR": rr.MAX_WR,
                "RR_RX_WIN": rr.RX_WIN}
        self.assertEqual({k: int(defs.get(k, -1)) for k in want}, want)
        self.assertIn("IBV_WR_RDMA_WRITE_WITH_IMM", src)
        self.assertIn("cuStreamWaitValue32", src)
        self.assertIn("dmb osh", src)

    def test_import_needs_no_torch(self):
        code = ("import sys; import spark_ergo.vllm_plugin.prefill_rdma_ring as m; "
                "assert 'torch' not in sys.modules, 'torch imported'; print(m.ABI)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)


if __name__ == "__main__":
    unittest.main()
