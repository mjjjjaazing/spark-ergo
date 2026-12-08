"""Prefill RDMA ring (M20 lever 1): the TP4 prefill collectives over a zero-SM, dual-rail libibverbs RoCE ring.

Drop-ins for `prefill_comm_v3.grouped_prefill_fp8_tp4_pipelined_v3` (MoE Ring-RS + AllGather) and
`prefill_comm_v3.tp4_allreduce_rows_async_v3` (wo Ring-AllReduce). Same signatures, same stream/event contract,
same `PackedRows`, same CUDA codec kernels, so the bytes are identical to v3. What changes is the transport:

  * Ring buffers live in one pinned UMA region (`cudaHostAlloc` mapped). GPU kernels read and write it directly and
    every HCA registers it with `ibv_reg_mr` (no GPUDirect, no nvidia-peermem). The v3 kernels write their outputs
    straight into the RDMA-registered rows: stage rows, the wo pack, and the AllGather output (`PackedRows` data).
  * A proxy thread (`spark_ergo/csrc/prefill_rdma_ring.cu`) moves every byte with RDMA WRITE (+IMM on the last WR
    of each rail) into the neighbour's registered rows, striped over both CX7 rails of each `ring4` neighbour.
  * The GPU never runs a communication kernel: send readiness is a `cuStreamWriteValue32` (system-scope release),
    receive completion a `cuStreamWaitValue32` (GEQ) on counters the proxy publishes. 0 SMs during transfer.
  * Zero NCCL calls on the pipelined prefill path. BF16 MoE AllGather (no `SPARK_ERGO_MOE_AG_WIRE`) and calls that
    do not fit the region fall back to v3.

Protocol (identical sequence state on every rank, so nothing is negotiated per call):
  token   one u32 READY word per producer step; the proxy posts a message once its word reaches the token.
  slot    a message identity (kind, hop, direction, sub-chunk). rx_done[slot] / tx_done[slot] count completed uses.
          A slot's use u is posted only after the sender's use u - 1 completed, so uses never interleave.
  bank    a receive region. A sender writes use u of a bank only when the receiver's credit (its consumed[bank],
          pushed by its proxy) reached u - 1. RS banks are freed right after the add that reads them; AllGather
          banks (the `PackedRows` buffers) when the same entry point runs two layers later, as the v3 contract says.
Deadlock freedom: every message depends only on earlier messages (program order is a topological order on all
ranks), the descriptor ring always holds the oldest pending descriptors, and the host enqueues a call's GPU work
before posting its descriptors (so a full ring never waits on GPU work that is not queued yet).

Env (all opt-in):
  SPARK_ERGO_RDMA_RING=1            use this path (fail-closed to v3 when SPARKNET_ROCE_PEER_HCAS is missing or QP setup
                                    fails on any rank; every rank must set it alike)
  SPARK_ERGO_RDMA_MAX_TOKENS        largest prefill (rows) the region is sized for (default 8192)
  SPARK_ERGO_RDMA_TOP_K             routed experts per token the MoE buffers are sized for (default 8)
  SPARK_ERGO_RDMA_REGION_MB         pinned UMA budget per rank (default 512); init refuses a larger layout
  SPARK_ERGO_RDMA_SLICE_KB          RDMA WRITE size (default 512)
  SPARK_ERGO_RDMA_WAIT_MODE         stream_memop | kernel (default: probe stream mem-ops, else kernel)
  SPARK_ERGO_RDMA_PROXY_CPU         none (default), CPU list "18" / "15-19", big, or fast (second-fastest core)
  SPARK_ERGO_PREFILL_RDMA_RING_LIB  path of libprefill_rdma_ring.so
  SPARKNET_ROCE_PEER_HCAS / SPARKNET_ROCE_SUBNETS / SPARKNET_ROCE_TIMEOUT_MS are read as sparknet reads them.

Importing this module needs only the standard library; torch and the CUDA library load on first use.
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Sequence

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------- ABI (mirrors prefill_rdma_ring.cu)
ABI = 1
NQ = 4096            # descriptor ring entries
N_READY = 8192       # READY words (token ring)
NSLOT = 256
NBANK = 64
MAX_SUB = 8          # sub-chunks per hop (slot space)
READY_BASE = 0       # control words (u32 index into the region)
RX_BASE = 8192
TX_BASE = 8448
CONSUMED_BASE = 8704
CREDIT_BASE = 8768   # credit_from[dir][bank] = CREDIT_BASE + dir * NBANK + bank (written by that neighbour's NIC)
STATUS_BASE = 8896
CTRL_BYTES = 65536   # data starts here
ALIGN = 4096
MASK32 = 0xFFFFFFFF

CW, CCW = 0, 1                 # CW sends to rank + 1, CCW to rank - 1
READY_TOKEN, READY_RX = 0, 1   # descriptor ready condition: READY word, or local rx_done[slot]
REGION, PACK = 0, 1            # Span spaces: the UMA region, the device MoE pack slot
KIND_MOE_RS, KIND_MOE_AG, KIND_WO_RS, KIND_WO_AG = 0, 1, 2, 3
BANK_MOE_AG = 6                # + parity
BANK_WO_AG = 8                 # + parity
MODEL_CAP = 3456               # stage_c_nchunk.MODEL_CAP (balanced-chunk cap when no micro-chunk is set)


def bank_rs(k: int, d: int) -> int:
    """RS receive bank of hop k, direction d (shared by the MoE ring and the wo AllReduce)."""
    return 2 * k + d


def slot_id(kind: int, k: int, d: int, j: int) -> int:
    return kind * 6 * MAX_SUB + (2 * k + d) * MAX_SUB + j


def rx_wait(slot: int, use: int) -> tuple[int, int]:
    return RX_BASE + slot, use & MASK32


def tx_wait(slot: int, use: int) -> tuple[int, int]:
    return TX_BASE + slot, use & MASK32


def sub_bounds(c_half: int, n_sub: int) -> list[int]:
    n = max(1, min(int(n_sub), c_half, MAX_SUB))
    return [c_half * j // n for j in range(n + 1)]


def round_up(n: int, mult: int) -> int:
    return -(-n // mult) * mult


MAX_WR = 128  # WRs per rail per message (RR_MAX_WR)


def rail_split(nbytes: int, slice_bytes: int) -> list[tuple[int, int, int]]:
    """(rail, offset, length) of every RDMA WRITE of a message, as the proxy posts it (`post_msg`): rail 0 gets the
    first half (64-byte aligned), rail 1 the rest, each cut into WRs of `slice_bytes` (grown, 64-aligned, so a
    rail never needs more than MAX_WR). An empty message is one zero-length WRITE_WITH_IMM on rail 0. The last WR
    of each rail carries the IMM, so a message raises one or two IMM completions at the receiver."""
    if nbytes <= 0:
        return [(0, 0, 0)]
    half0 = min(nbytes, round_up(nbytes // 2, 64))
    out = []
    for rail, off, length in ((0, 0, half0), (1, half0, nbytes - half0)):
        if length:
            step = round_up(max(slice_bytes, -(-length // MAX_WR)), 64)
            out += [(rail, off + o, min(step, length - o)) for o in range(0, length, step)]
    return out


IMM_USE_MASK = 0x7FFFFF  # the IMM carries slot (8 bits), rails - 1 (1 bit) and the use's low 23 bits
RX_WIN = 16              # uses of one slot the receiver may hold pending (RR_RX_WIN); more is a fatal error


def imm_pack(slot: int, use: int, n_imm: int) -> int:
    return (slot & 0xFF) << 24 | ((n_imm - 1) & 1) << 23 | (use & IMM_USE_MASK)


def imm_unpack(imm: int) -> tuple[int, int, int]:
    return imm >> 24, imm & IMM_USE_MASK, ((imm >> 23) & 1) + 1


def rs_shards(rank: int, k: int) -> tuple[int, int, int, int]:
    """(cw_send, cw_recv, ccw_send, ccw_recv) shards of RS hop k (prefill_comm_v3's ring order)."""
    return (rank - 1 - k) % 4, (rank - 2 - k) % 4, (rank + 1 + k) % 4, (rank + 2 + k) % 4


# ---------------------------------------------------------------------------------------------- plans

class Ledger:
    """Sequence state of one rank: tokens, slot uses, bank uses. Every rank runs the same calls in the same order,
    so every rank holds the same ledger and a message's use, need and token agree without negotiation."""

    def __init__(self) -> None:
        self.token = 0
        self.slot_use = [0] * NSLOT
        self.bank_use = [0] * NBANK

    def new_token(self) -> tuple[int, int]:
        self.token = (self.token + 1) & MASK32 or 1
        return READY_BASE + self.token % N_READY, self.token

    def use_slot(self, s: int) -> int:
        self.slot_use[s] = (self.slot_use[s] + 1) & MASK32
        return self.slot_use[s]

    def use_bank(self, b: int) -> int:
        self.bank_use[b] = (self.bank_use[b] + 1) & MASK32
        return self.bank_use[b]


class Span(NamedTuple):
    space: int
    off: int     # bytes
    stride: int  # bytes per row


class Op(NamedTuple):
    kind: str           # copy | transcode | add | combine | wo_pack | unpack
    rows: int
    out: Span | None = None
    a: Span | None = None
    b: Span | None = None
    r0: int = 0         # combine: shard-local rows [r0, r1)
    r1: int = 0


class Step(NamedTuple):
    waits: tuple[tuple[int, int], ...]
    ops: tuple[Op, ...]
    writes: tuple[tuple[int, int], ...]


class Msg(NamedTuple):
    dir: int
    slot: int
    use: int
    bank: int
    need: int
    src_off: int
    dst_off: int
    nbytes: int
    ready_kind: int
    ready_idx: int
    ready_val: int


class Plan(NamedTuple):
    steps: list[Step]
    msgs: list[Msg]
    tail_waits: tuple[tuple[int, int], ...]


def plan_ag(led: Ledger, rank: int, kind: int, chunk: int, bounds: Sequence[int], stride: int, out_off: int,
            valid_rows: int, bank: int, need: int, hop0_tokens: Sequence[tuple[int, int]]):
    """3-hop bidirectional ring AllGather in place: row r of the call lives at `out_off + r * stride` on every
    rank. CW carries the first half of each rank's chunk, CCW the second. Hop 0 sends my rows once the producer
    wrote `hop0_tokens[j]`; hop h relays what hop h - 1 delivered (proxy only, no GPU). Rows >= `valid_rows` are
    not sent (pad rows can overlap the next call's rows)."""
    c_half = chunk // 2
    base = (0, c_half)
    msgs, tail, uses = [], [], {}
    for h in range(3):
        for j in range(len(bounds) - 1):
            for d in (CW, CCW):
                src = (rank - h) % 4 if d == CW else (rank + h) % 4
                g1 = min(src * chunk + base[d] + bounds[j + 1], valid_rows)
                g0 = min(src * chunk + base[d] + bounds[j], g1)
                s = slot_id(kind, h, d, j)
                u = uses[h, d, j] = led.use_slot(s)
                ready = ((READY_TOKEN, *hop0_tokens[j]) if h == 0
                         else (READY_RX, slot_id(kind, h - 1, d, j), uses[h - 1, d, j]))
                off = out_off + g0 * stride
                msgs.append(Msg(d, s, u, bank, need & MASK32, off, off, (g1 - g0) * stride, *ready))
                tail += [rx_wait(s, u), tx_wait(s, u)]
    return msgs, tuple(tail)


def plan_moe_call(led: Ledger, rank: int, t_pad: int, valid_rows: int, n_sub: int, top_k: int, rb_local: int,
                  rb_wire: int, rb_ag: int, homogeneous: bool, lay: dict[str, int], out_off: int, ag_bank: int,
                  ag_need: int) -> Plan:
    """One micro-chunk of the MoE ring (v3's `_ring_fused_hops_v3` + AllGather). Steps run on the add stream.

    The pack slot (`PACK` space, `[4, chunk, top_k + 1, rb_local]`) stays in device memory; hop 0 transcodes (or
    copies, local == wire) the outgoing rows into the UMA stage rows, each add writes `stage = wire(pack + recv)`
    for the next hop, and the last hop's combine writes the AllGather rows of this rank in place. An add may
    rewrite stage rows only after the hop's send of them completed (tx wait).
    """
    chunk = t_pad // 4
    c_half = chunk // 2
    bounds = sub_bounds(c_half, n_sub)
    nj = len(bounds) - 1
    sl, sw = (top_k + 1) * rb_local, (top_k + 1) * rb_wire
    base = (0, c_half)
    stage = (lay["stage_0"], lay["stage_1"])

    def pack(shard: int, row: int) -> Span:
        return Span(PACK, (shard * chunk + row) * sl, sl)

    tok = [[led.new_token() for _ in range(nj)] for _ in range(3)]
    ag_tok = [led.new_token() for _ in range(nj)]
    buse = [[led.use_bank(bank_rs(k, d)) for d in (CW, CCW)] for k in range(3)]
    msgs, uses = [], {}
    for k in range(3):
        for j in range(nj):
            lo, hi = bounds[j], bounds[j + 1]
            for d in (CW, CCW):
                s = slot_id(KIND_MOE_RS, k, d, j)
                u = uses[k, d, j] = led.use_slot(s)
                msgs.append(Msg(d, s, u, bank_rs(k, d), (buse[k][d] - 1) & MASK32, stage[d] + lo * sw,
                                lay[f"rs_{k}_{d}"] + lo * sw, (hi - lo) * sw, READY_TOKEN, *tok[k][j]))
    steps = []
    cw_send0, _, ccw_send0, _ = rs_shards(rank, 0)
    for j in range(nj):
        lo, hi = bounds[j], bounds[j + 1]
        ops = tuple(Op("copy" if homogeneous else "transcode", hi - lo, Span(REGION, stage[d] + lo * sw, sw),
                       pack(shard, base[d] + lo)) for d, shard in ((CW, cw_send0), (CCW, ccw_send0)))
        steps.append(Step((), ops, (tok[0][j],)))
    for k in range(3):
        _, cw_recv, _, ccw_recv = rs_shards(rank, k)
        for j in range(nj):
            lo, hi = bounds[j], bounds[j + 1]
            waits = tuple(w for d in (CW, CCW) for w in (rx_wait(slot_id(KIND_MOE_RS, k, d, j), uses[k, d, j]),
                                                         tx_wait(slot_id(KIND_MOE_RS, k, d, j), uses[k, d, j])))
            recv = {d: Span(REGION, lay[f"rs_{k}_{d}"] + lo * sw, sw) for d in (CW, CCW)}
            if k < 2:
                ops = tuple(Op("add", hi - lo, Span(REGION, stage[d] + lo * sw, sw), pack(shard, base[d] + lo),
                               recv[d]) for d, shard in ((CW, cw_recv), (CCW, ccw_recv)))
                writes = [tok[k + 1][j]]
            else:
                ops = tuple(Op("combine", hi - lo, Span(REGION, out_off + (rank * chunk + base[d] + lo) * rb_ag, rb_ag),
                               pack(rank, base[d] + lo), recv[d], base[d] + lo, base[d] + hi) for d in (CW, CCW))
                writes = [ag_tok[j]]
            if j == nj - 1:  # the bank's last reader in this call: free it for the sender
                writes += [(CONSUMED_BASE + bank_rs(k, d), buse[k][d]) for d in (CW, CCW)]
            steps.append(Step(waits, ops, tuple(writes)))
    ag_msgs, tail = plan_ag(led, rank, KIND_MOE_AG, chunk, bounds, rb_ag, out_off, valid_rows, ag_bank, ag_need,
                            ag_tok)
    return Plan(steps, msgs + ag_msgs, tail)


def plan_wo_call(led: Ledger, rank: int, t_pad: int, valid_rows: int, n_sub: int, rb: int, lay: dict[str, int],
                 out_off: int, ag_bank: int, ag_need: int) -> Plan:
    """The wo Ring-AllReduce of one row chunk (v3's `tp4_allreduce_rows_async_v3`). Steps run on the comm stream.

    The pack lives in the region (it is sent as is), adds are in place, the last hop writes this rank's reduced rows
    straight into the AllGather rows (`out_off`), clipped to `valid_rows`. RS send completions are awaited at the
    tail (in-place adds never rewrite a row in flight).
    """
    chunk = t_pad // 4
    c_half = chunk // 2
    bounds = sub_bounds(c_half, n_sub)
    nj = len(bounds) - 1
    base = (0, c_half)
    pack_off = lay["wo_pack"]

    def pk(shard: int, row: int) -> Span:
        return Span(REGION, pack_off + (shard * chunk + row) * rb, rb)

    t0 = led.new_token()
    tok = [[t0] * nj] + [[led.new_token() for _ in range(nj)] for _ in range(2)]
    ag_tok = [led.new_token() for _ in range(nj)]
    buse = [[led.use_bank(bank_rs(k, d)) for d in (CW, CCW)] for k in range(3)]
    msgs, uses, rs_tail = [], {}, []
    for k in range(3):
        cw_send, _, ccw_send, _ = rs_shards(rank, k)
        for j in range(nj):
            lo, hi = bounds[j], bounds[j + 1]
            for d, shard in ((CW, cw_send), (CCW, ccw_send)):
                s = slot_id(KIND_WO_RS, k, d, j)
                u = uses[k, d, j] = led.use_slot(s)
                msgs.append(Msg(d, s, u, bank_rs(k, d), (buse[k][d] - 1) & MASK32, pk(shard, base[d] + lo).off,
                                lay[f"rs_{k}_{d}"] + lo * rb, (hi - lo) * rb, READY_TOKEN, *tok[k][j]))
                rs_tail.append(tx_wait(s, u))
    steps = [Step((), (Op("wo_pack", t_pad),), (t0,))]
    for k in range(3):
        _, cw_recv, _, ccw_recv = rs_shards(rank, k)
        for j in range(nj):
            lo, hi = bounds[j], bounds[j + 1]
            waits = tuple(rx_wait(slot_id(KIND_WO_RS, k, d, j), uses[k, d, j]) for d in (CW, CCW))
            recv = {d: Span(REGION, lay[f"rs_{k}_{d}"] + lo * rb, rb) for d in (CW, CCW)}
            if k < 2:
                ops = tuple(Op("add", hi - lo, pk(shard, base[d] + lo), pk(shard, base[d] + lo), recv[d])
                            for d, shard in ((CW, cw_recv), (CCW, ccw_recv)))
                writes = [tok[k + 1][j]]
            else:
                ops = []
                for d in (CW, CCW):
                    g0 = rank * chunk + base[d] + lo
                    n = max(0, min(hi - lo, valid_rows - g0))
                    if n:
                        ops.append(Op("add", n, Span(REGION, out_off + g0 * rb, rb), pk(rank, base[d] + lo), recv[d]))
                ops = tuple(ops)
                writes = [ag_tok[j]]
            if j == nj - 1:
                writes += [(CONSUMED_BASE + bank_rs(k, d), buse[k][d]) for d in (CW, CCW)]
            steps.append(Step(waits, ops, tuple(writes)))
    ag_msgs, tail = plan_ag(led, rank, KIND_WO_AG, chunk, bounds, rb, out_off, valid_rows, ag_bank, ag_need, ag_tok)
    return Plan(steps, msgs + ag_msgs, tuple(rs_tail) + tail)


def layer_grant(led: Ledger, bank: int) -> tuple[list[tuple[int, int]], int]:
    """Start a new use of an AllGather bank: free the previous use (`consumed` write) and return (writes, need)."""
    prev = led.bank_use[bank]
    writes = [(CONSUMED_BASE + bank, prev)] if prev else []
    return writes, (led.use_bank(bank) - 1) & MASK32


# ------------------------------------------------------------------- stream choreography (backend-agnostic)

def run_moe_mc(be: Any, plan: Plan, add_stream: Any, comm_stream: Any, compute_done: Any, unpack_op: Op | None):
    """Queue one micro-chunk: add stream (steps), then descriptors, then the comm-stream tail. Returns the event
    that covers every read of the pack slot, every send and every AllGather row of this micro-chunk."""
    be.wait_event(add_stream, compute_done)
    for st in plan.steps:
        be.step(add_stream, st)
    be.post(plan.msgs)  # after the GPU work it depends on is queued (a full ring never waits on unqueued work)
    be.wait(comm_stream, plan.tail_waits)
    if unpack_op is not None:
        be.op(comm_stream, unpack_op)
    return be.record(comm_stream)


def run_wo(be: Any, plan: Plan, comm: Any, ready: Any, grant: Sequence[tuple[int, int]], unpack_op: Op | None):
    be.wait_event(comm, ready)
    if grant:
        be.write(comm, grant)
    for st in plan.steps:
        be.step(comm, st)
    be.post(plan.msgs)
    be.wait(comm, plan.tail_waits)
    if unpack_op is not None:
        be.op(comm, unpack_op)
    return be.record(comm)


# ------------------------------------------------------------------------------------------- layout

class Layout(NamedTuple):
    off: dict[str, int]
    size: dict[str, int]
    total: int
    max_tokens: int
    top_k: int
    slot_rows: int


def _env(env: dict[str, str] | None) -> Any:
    return os.environ if env is None else env


def enabled(env: dict[str, str] | None = None) -> bool:
    return _env(env).get("SPARK_ERGO_RDMA_RING", "0").strip() == "1"


def slot_rows_cap(max_tokens: int, env: dict[str, str] | None = None) -> int:
    """Largest MoE micro-chunk (t_pad) the stage and RS banks hold: the configured micro-chunk, at least 2048."""
    e = _env(env)
    mc = int(e.get("SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK") or 0)
    if not mc and e.get("SPARK_ERGO_PREFILL_BALANCED_CHUNKS", "0") == "1":
        mc = MODEL_CAP
    return min(round_up(max(2048, mc), 8), round_up(max_tokens, 8))


def plan_layout(hidden: int, env: dict[str, str] | None = None) -> Layout:
    """The UMA region of one rank: control words, then page-aligned buffers in a fixed order (same on all ranks).

    MoE (needs SPARK_ERGO_MOE_AG_WIRE): stage x2, RS banks x6 (shared with wo), AllGather rows x2 (layer parity).
    wo (needs SPARK_ERGO_WO_AR_WIRE): pack, AllGather rows x2. The MoE pack slots stay in device memory.
    """
    from spark_ergo.vllm_plugin import prefill_comm_v3 as v3

    e = _env(env)
    max_tokens = int(e.get("SPARK_ERGO_RDMA_MAX_TOKENS") or 8192)
    top_k = int(e.get("SPARK_ERGO_RDMA_TOP_K") or 8)
    t_all = round_up(max_tokens, 8)
    outliers = v3.outliers_from_env(hidden, e)
    n_ol = len(outliers)
    moe_wire = v3.wire_from_env("SPARK_ERGO_MOE_RING_WIRE", e)
    moe_wire = v3.FP8B128 if moe_wire is None else moe_wire
    moe_ag = v3.wire_from_env("SPARK_ERGO_MOE_AG_WIRE", e)
    wo_wire = v3.wire_from_env("SPARK_ERGO_WO_AR_WIRE", e)
    slot_rows = slot_rows_cap(max_tokens, e)
    sizes: dict[str, int] = {}
    rs_bank = 0
    if moe_ag is not None:
        sw = (top_k + 1) * v3.row_bytes(moe_wire, hidden, n_ol)
        sizes["stage_0"] = sizes["stage_1"] = slot_rows // 8 * sw
        rs_bank = slot_rows // 8 * sw
    if wo_wire is not None:
        rs_bank = max(rs_bank, t_all // 8 * v3.row_bytes(wo_wire, hidden, n_ol))
    if rs_bank:
        for k in range(3):
            for d in (CW, CCW):
                sizes[f"rs_{k}_{d}"] = rs_bank
    if moe_ag is not None:
        sizes["moe_ag_0"] = sizes["moe_ag_1"] = t_all * v3.row_bytes(moe_ag, hidden, n_ol)
    if wo_wire is not None:
        rb = v3.row_bytes(wo_wire, hidden, n_ol)
        sizes["wo_pack"] = t_all * rb
        sizes["wo_ag_0"] = sizes["wo_ag_1"] = (t_all + 8) * rb
    off, cur = {}, CTRL_BYTES
    for name, n in sizes.items():
        off[name] = cur
        cur = round_up(cur + n, ALIGN)
    return Layout(off, sizes, round_up(cur, 2 << 20), max_tokens, top_k, slot_rows)


def region_budget_bytes(env: dict[str, str] | None = None) -> int:
    return int(_env(env).get("SPARK_ERGO_RDMA_REGION_MB") or 512) << 20


def neighbor_hcas(rank: int, env: dict[str, str] | None = None) -> tuple[tuple[str, str], tuple[str, str]]:
    """((cw rail 0, cw rail 1), (ccw rail 0, ccw rail 1)) from SPARKNET_ROCE_PEER_HCAS (lane order = rail order on
    both ends of a cable, as sparknet pairs lanes). A single-HCA route runs both rails on it."""
    raw = _env(env).get("SPARKNET_ROCE_PEER_HCAS", "")
    if not raw:
        raise ValueError("SPARKNET_ROCE_PEER_HCAS is not set")
    routes = {int(k): v for k, v in json.loads(raw).items()}
    out = []
    for peer in ((rank + 1) % 4, (rank - 1) % 4):
        names = routes.get(peer)
        if not isinstance(names, list) or not 1 <= len(names) <= 2 or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"SPARKNET_ROCE_PEER_HCAS[{peer}] must list one or two HCA names, got {names!r}")
        out.append((names[0], names[-1]))
    return out[0], out[1]


def hca_subnet(name: str, env: dict[str, str] | None = None) -> tuple[int, int]:
    """(network, prefix) the HCA's source GID must lie in (SPARKNET_ROCE_SUBNETS); (0, 0) = any IPv4 RoCE v2 GID."""
    raw = _env(env).get("SPARKNET_ROCE_SUBNETS", "")
    if not raw:
        return 0, 0
    nets = json.loads(raw)
    if name not in nets:
        raise ValueError(f"SPARKNET_ROCE_SUBNETS names no subnet for {name}")
    net = ipaddress.IPv4Network(nets[name])
    return int(net.network_address), net.prefixlen


# ----------------------------------------------------------------------------------------- C library

class _Desc(ctypes.Structure):
    _fields_ = [("src_off", ctypes.c_uint64), ("dst_off", ctypes.c_uint64), ("nbytes", ctypes.c_uint64),
                ("ready_kind", ctypes.c_uint32), ("ready_idx", ctypes.c_uint32), ("ready_val", ctypes.c_uint32),
                ("dir", ctypes.c_uint32), ("slot", ctypes.c_uint32), ("use", ctypes.c_uint32),
                ("bank", ctypes.c_uint32), ("need", ctypes.c_uint32)]


def library_path() -> Path:
    env = os.environ.get("SPARK_ERGO_PREFILL_RDMA_RING_LIB")
    if env:
        return Path(env)
    local = Path(__file__).resolve().parents[1] / "csrc" / "libprefill_rdma_ring.so"
    return local if local.exists() else Path("/tmp/libprefill_rdma_ring.so")


@lru_cache(maxsize=1)
def _lib():
    path = library_path()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"prefill RDMA ring needs the SM121 build: {path}") from exc
    p, u32, u64, i32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    cs = ctypes.c_char_p
    lib.rr_abi.restype = i32
    lib.rr_ctrl_layout.argtypes = [ctypes.POINTER(u64), i32]
    lib.rr_ctrl_layout.restype = i32
    lib.rr_create.argtypes = [i32, i32, i32, ctypes.POINTER(cs), ctypes.POINTER(u32), ctypes.POINTER(i32), u64, u32,
                              u32, ctypes.c_char_p, i32]
    lib.rr_create.restype = p
    lib.rr_blob_bytes.restype = u64
    lib.rr_local_blob.argtypes = [p, ctypes.c_char_p, u64]
    lib.rr_local_blob.restype = i32
    lib.rr_connect.argtypes = [p, ctypes.c_char_p, ctypes.c_char_p, u64]
    lib.rr_connect.restype = i32
    lib.rr_start.argtypes = [p]
    lib.rr_start.restype = i32
    lib.rr_post.argtypes = [p, ctypes.POINTER(_Desc), i32]
    lib.rr_post.restype = i32
    lib.rr_wait.argtypes = [p, p, i32, ctypes.POINTER(u32), ctypes.POINTER(u32)]
    lib.rr_wait.restype = i32
    lib.rr_write.argtypes = [p, p, i32, ctypes.POINTER(u32), ctypes.POINTER(u32)]
    lib.rr_write.restype = i32
    lib.rr_memcpy.argtypes = [p, u64, p, u64, p]
    lib.rr_memcpy.restype = i32
    for name in ("rr_region", "rr_device_region"):
        getattr(lib, name).argtypes = [p]
        getattr(lib, name).restype = u64
    lib.rr_region_bytes.argtypes = [p]
    lib.rr_region_bytes.restype = u64
    lib.rr_failed.argtypes = [p]
    lib.rr_failed.restype = i32
    lib.rr_error.argtypes = [p]
    lib.rr_error.restype = cs
    lib.rr_wait_mode.argtypes = [p]
    lib.rr_wait_mode.restype = i32
    lib.rr_stat.argtypes = [p, i32]
    lib.rr_stat.restype = u64
    lib.rr_ep_stat.argtypes = [p, i32, i32, i32]
    lib.rr_ep_stat.restype = u64
    lib.rr_destroy.argtypes = [p]
    lib.rr_destroy.restype = None
    if lib.rr_abi() != ABI:
        raise RuntimeError(f"libprefill_rdma_ring ABI {lib.rr_abi()} != {ABI}")
    got = (ctypes.c_uint64 * 10)()
    lib.rr_ctrl_layout(got, 10)
    want = (NQ, N_READY, NSLOT, NBANK, READY_BASE, RX_BASE, TX_BASE, CONSUMED_BASE, CREDIT_BASE, CTRL_BYTES)
    if tuple(got) != want:
        raise RuntimeError(f"libprefill_rdma_ring control layout {tuple(got)} != {want}")
    return lib


STAT_NAMES = ("msgs_posted", "msgs_completed", "imms_received", "credits_sent", "bytes_posted", "wrs_posted",
              "proxy_cpu_plus1", "stall_credit", "stall_sq", "wait_mode")


class _CAI:
    """`__cuda_array_interface__` of the UMA region, so torch wraps it as a CUDA tensor without a copy."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False),
                                         "version": 3, "strides": None, "stream": None}


class RdmaRing:
    """One rank's transport: C context, UMA region (host pointer == device pointer on GB10), ledger and layout."""

    def __init__(self, ctx: int, layout: Layout, device: Any, rank: int) -> None:
        import torch

        self.lib = _lib()
        self.ctx = ctx
        self.layout = layout
        self.device = torch.device(device)
        self.rank = rank
        self.led = Ledger()
        self.parity = {"moe": 0, "wo": 0}
        self.wo_need = 0
        self.last_done: dict[int, Any] = {}
        self.host_ptr = int(self.lib.rr_region(ctx))
        self.dev_ptr = int(self.lib.rr_device_region(ctx))
        nbytes = int(self.lib.rr_region_bytes(ctx))
        with torch.cuda.device(self.device):
            self.u8 = torch.as_tensor(_CAI(self.dev_ptr, nbytes), device=self.device)
        if not self.u8.is_cuda or self.u8.data_ptr() != self.dev_ptr or self.u8.numel() != nbytes:
            raise RuntimeError("UMA region did not wrap zero-copy as a CUDA tensor")

    # -- transport
    def check(self) -> None:
        if self.lib.rr_failed(self.ctx):
            raise RuntimeError(f"prefill RDMA ring failed: {self.lib.rr_error(self.ctx).decode()}")

    def view(self, off: int, nbytes: int):
        return self.u8[off:off + nbytes]

    def flip(self, kind: str) -> int:
        self.parity[kind] ^= 1
        return self.parity[kind]

    def _words(self, items: Sequence[tuple[int, int]]):
        n = len(items)
        return n, (ctypes.c_uint32 * n)(*[w for w, _ in items]), (ctypes.c_uint32 * n)(*[v & MASK32 for _, v in items])

    def wait(self, stream: Any, waits: Sequence[tuple[int, int]]) -> None:
        if waits:
            n, idx, val = self._words(waits)
            if self.lib.rr_wait(self.ctx, ctypes.c_void_p(stream.cuda_stream), n, idx, val):
                raise RuntimeError(f"rr_wait: {self.lib.rr_error(self.ctx).decode()}")

    def write(self, stream: Any, writes: Sequence[tuple[int, int]]) -> None:
        if writes:
            n, idx, val = self._words(writes)
            if self.lib.rr_write(self.ctx, ctypes.c_void_p(stream.cuda_stream), n, idx, val):
                raise RuntimeError(f"rr_write: {self.lib.rr_error(self.ctx).decode()}")

    def post(self, msgs: Sequence[Msg]) -> None:
        if not msgs:
            return
        arr = (_Desc * len(msgs))(*[_Desc(m.src_off, m.dst_off, m.nbytes, m.ready_kind, m.ready_idx,
                                          m.ready_val & MASK32, m.dir, m.slot, m.use & MASK32, m.bank,
                                          m.need & MASK32) for m in msgs])
        if self.lib.rr_post(self.ctx, arr, len(msgs)):
            raise RuntimeError(f"rr_post: {self.lib.rr_error(self.ctx).decode()}")

    def memcpy(self, dst, src, nbytes: int, stream: Any) -> None:
        if nbytes and self.lib.rr_memcpy(ctypes.c_void_p(dst.data_ptr()), nbytes, ctypes.c_void_p(src.data_ptr()),
                                         nbytes, ctypes.c_void_p(stream.cuda_stream)):
            raise RuntimeError(f"rr_memcpy: {self.lib.rr_error(self.ctx).decode()}")

    def stats(self) -> dict[str, Any]:
        out = {name: int(self.lib.rr_stat(self.ctx, i)) for i, name in enumerate(STAT_NAMES)}
        out["wait_mode"] = ("stream_memop", "kernel")[self.lib.rr_wait_mode(self.ctx)]
        out["rails"] = {f"{('cw', 'ccw')[n]}{r}": {"bytes": int(self.lib.rr_ep_stat(self.ctx, n, r, 0)),
                                                  "gid_index": int(self.lib.rr_ep_stat(self.ctx, n, r, 1))}
                        for n in (CW, CCW) for r in (0, 1)}
        return out

    def close(self) -> None:
        """Stop the proxy and free the region. Only when no tensor view of the region is used any more."""
        if self.ctx:
            self.lib.rr_destroy(self.ctx)
            self.ctx = 0


class _Backend:
    """Executes plans: steps on CUDA streams through the ring, ops through `run_op` (the v3 kernels)."""

    def __init__(self, ring: RdmaRing, run_op) -> None:
        self.ring, self.run_op = ring, run_op

    def wait_event(self, stream, ev) -> None:
        stream.wait_event(ev)

    def record(self, stream):
        import torch

        ev = torch.cuda.Event()
        ev.record(stream)
        return ev

    def wait(self, stream, waits) -> None:
        self.ring.wait(stream, waits)

    def write(self, stream, writes) -> None:
        self.ring.write(stream, writes)

    def step(self, stream, st: Step) -> None:
        import torch

        with torch.cuda.stream(stream):
            self.ring.wait(stream, st.waits)
            for op in st.ops:
                self.run_op(op, stream)
            self.ring.write(stream, st.writes)

    def op(self, stream, op: Op) -> None:
        import torch

        with torch.cuda.stream(stream):
            self.run_op(op, stream)

    def post(self, msgs) -> None:
        self.ring.post(msgs)


# ------------------------------------------------------------------------------------------- setup

_STATE: dict[str, Any] = {"ring": None, "off": False}
_INIT_LOCK = threading.Lock()


def _exchange_group(group: Any) -> Any:
    """A CPU (gloo) group for the setup handshake when vLLM's TP group is in use, else the given group."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if group is None or group is tp.device_group:
            return tp.cpu_group
    except Exception:  # noqa: BLE001 - no vLLM (bench, tests): use what the caller passed
        pass
    return group


def _gather(obj: Any, group: Any) -> list[Any]:
    import torch.distributed as dist

    out: list[Any] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(out, obj, group=group)
    return out


def create_context(device_index: int, rank: int, world: int, rails: Sequence[Sequence[str]], layout: Layout,
                   env: dict[str, str] | None = None) -> int:
    """Open the four endpoints (rails[n][r], n = CW / CCW) over a fresh UMA region of `layout.total` bytes."""
    e = _env(env)
    lib = _lib()
    names = [rails[n][r] for n in (CW, CCW) for r in (0, 1)]
    nets = [hca_subnet(name, e) for name in names]
    c_names = (ctypes.c_char_p * 4)(*[n.encode() for n in names])
    c_net = (ctypes.c_uint32 * 4)(*[n for n, _ in nets])
    c_pre = (ctypes.c_int * 4)(*[p for _, p in nets])
    err = ctypes.create_string_buffer(512)
    ctx = lib.rr_create(device_index, rank, world, c_names, c_net, c_pre, layout.total,
                        int(e.get("SPARK_ERGO_RDMA_SLICE_KB") or 512) << 10,
                        int(e.get("SPARKNET_ROCE_TIMEOUT_MS") or 30000), err, 512)
    if not ctx:
        raise RuntimeError(err.value.decode() or "rr_create failed")
    return ctx


def local_blob(ctx: int) -> bytes:
    lib = _lib()
    buf = ctypes.create_string_buffer(int(lib.rr_blob_bytes()))
    if lib.rr_local_blob(ctx, buf, len(buf)):
        raise RuntimeError("rr_local_blob failed")
    return buf.raw


def connect_and_start(ctx: int, blob_cw: bytes, blob_ccw: bytes) -> None:
    lib = _lib()
    if lib.rr_connect(ctx, blob_cw, blob_ccw, len(blob_cw)) or lib.rr_start(ctx):
        raise RuntimeError(lib.rr_error(ctx).decode())


def _init_ring(group: Any, rank: int, device: Any, hidden: int) -> RdmaRing:
    """Collective setup (every rank calls it at the same call). Any rank's failure fails all ranks alike."""
    import torch

    xgroup = _exchange_group(group)
    err, ctx, blob, lay = None, 0, b"", None
    try:
        lay = plan_layout(hidden)
        if lay.total > region_budget_bytes():
            raise RuntimeError(f"RDMA ring layout needs {lay.total >> 20} MiB > SPARK_ERGO_RDMA_REGION_MB "
                               f"({region_budget_bytes() >> 20}); sizes {lay.size}")
        if len(lay.off) == 0:
            raise RuntimeError("neither SPARK_ERGO_MOE_AG_WIRE nor SPARK_ERGO_WO_AR_WIRE is set: nothing to carry")
        dev = torch.device(device)
        ctx = create_context(dev.index if dev.index is not None else torch.cuda.current_device(), rank, 4,
                             neighbor_hcas(rank), lay)
        blob = local_blob(ctx)
    except Exception as exc:  # noqa: BLE001 - reported collectively
        err = f"{type(exc).__name__}: {exc}"
    statuses = _gather((err, blob, lay.total if lay else None, ABI), xgroup)
    failures = [f"rank {i}: {s[0]}" for i, s in enumerate(statuses) if s[0]]
    if not failures and len({(s[2], s[3]) for s in statuses}) != 1:
        failures.append(f"ranks disagree on region size / ABI: {[(s[2], s[3]) for s in statuses]}")
    if not failures:
        try:
            connect_and_start(ctx, statuses[(rank + 1) % 4][1], statuses[(rank - 1) % 4][1])
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        failures = [f"rank {i}: {v}" for i, v in enumerate(_gather(err, xgroup)) if v]
    if failures:
        if ctx:
            _lib().rr_destroy(ctx)
        raise RuntimeError("prefill RDMA ring setup failed: " + "; ".join(failures))
    ring = RdmaRing(ctx, lay, device, rank)
    if rank == 0:
        logger.info("prefill RDMA ring ready: %d MiB pinned UMA/rank, wait mode %s, buffers %s", lay.total >> 20,
                    ring.stats()["wait_mode"], {k: v >> 20 for k, v in lay.size.items()})
    return ring


def get_ring(group: Any, rank: int, device: Any, hidden: int) -> RdmaRing | None:
    """The process's ring, set up on first use; None (use v3) when disabled or setup failed anywhere."""
    if not enabled() or _STATE["off"]:
        return None
    if _STATE["ring"] is None:
        with _INIT_LOCK:
            if _STATE["ring"] is None and not _STATE["off"]:
                try:
                    _STATE["ring"] = _init_ring(group, rank, device, hidden)
                except Exception as exc:  # noqa: BLE001 - fail closed to v3
                    _STATE["off"] = True
                    logger.warning("prefill RDMA ring disabled, using prefill_comm_v3: %s", exc)
                    return None
    return _STATE["ring"]


def _capturing() -> bool:
    import torch

    return bool(torch.cuda.is_current_stream_capturing())


def _v3():
    from spark_ergo.vllm_plugin import prefill_comm_v3

    return prefill_comm_v3


# ------------------------------------------------------------------------------------ drop-in: MoE ring

def grouped_prefill_fp8_tp4_pipelined_rdma(
    x, shared_fn, route_fn, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
    expert_norm_scale, shared_norm_scale, eps: float, micro_chunk: int | None = None,
    group=None, rank: int | None = None, world_size: int | None = None, x_chunks_fn=None,
    defer_tail_wait: bool = False, wire: int | None = None, fmt_ag: int | None = None,
    outliers: tuple[int, ...] | None = None, local: int | None = None, moe_pack_fn=None,
    return_packed: bool | None = None,
):
    """Drop-in for `prefill_comm_v3.grouped_prefill_fp8_tp4_pipelined_v3` (same arguments, results, events and
    `PackedRows` lifetime) with the ring and the AllGather on the RDMA proxy. Falls back to v3 for a BF16
    AllGather, during graph capture, when the ring is off, or when the call does not fit the region."""
    import torch

    v3 = _v3()
    gp = v3._gp()

    def fallback():
        return v3.grouped_prefill_fp8_tp4_pipelined_v3(
            x, shared_fn, route_fn, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
            expert_norm_scale, shared_norm_scale, eps, micro_chunk, group, rank, world_size, x_chunks_fn,
            defer_tail_wait, wire, fmt_ag, outliers, local, moe_pack_fn, return_packed)

    group, rank = gp._tp_ring(group, rank, world_size)
    num_tokens, hidden = x.shape
    device = x.device
    wire_ = (v3.wire_from_env("SPARK_ERGO_MOE_RING_WIRE") or v3.FP8B128) if wire is None else wire
    local_ = (v3.wire_from_env("SPARK_ERGO_MOE_LOCAL_PACK") or v3.FP8B128) if local is None else local
    if local_ not in v3.LOCAL_PACKS:
        raise ValueError("MoE local pack must be fp8b128, nvfp4b16e8 or nvfp4b32")
    if local_ != v3.FP8B128 and wire_ != local_:
        raise ValueError("a 4-bit local pack runs with the same ring wire only (homogeneous, in place)")
    fmt_ag_ = (v3.wire_from_env("SPARK_ERGO_MOE_AG_WIRE") if fmt_ag is None
               else (None if fmt_ag == v3.NONE else fmt_ag))
    if fmt_ag_ not in (None, v3.FP8B128, v3.FP8B128H):
        raise ValueError("MoE AllGather wire must be bf16, fp8b128 or fp8b128h")
    packed_out = v3.zero_unpack_from_env() if return_packed is None else bool(return_packed)
    if packed_out and fmt_ag_ is None:
        raise ValueError("return_packed needs an FP8 MoE AllGather wire (SPARK_ERGO_MOE_AG_WIRE)")
    if fmt_ag_ is None or num_tokens == 0 or _capturing():
        return fallback()
    ring = get_ring(group, rank, device, hidden)
    if ring is None:
        return fallback()
    outliers_ = v3.outliers_from_env(hidden) if outliers is None else v3.validate_outliers(outliers, hidden)
    lo_ol = outliers_ if v3.has_sideband(local_, len(outliers_)) else ()
    n_ol = len(outliers_)
    lay = ring.layout
    rb_local = v3.row_bytes(local_, hidden, len(lo_ol))
    rb_wire = v3.row_bytes(wire_, hidden, n_ol)
    rb_ag = v3.row_bytes(fmt_ag_, hidden, n_ol)
    t_all = gp._round_up(num_tokens, 8)
    plan = gp._micro_chunk_plan(num_tokens, micro_chunk, rank)
    slot_rows = max(p[2] for p in plan)
    if ("moe_ag_0" not in lay.off or t_all * rb_ag > lay.size["moe_ag_0"]
            or slot_rows // 8 * (lay.top_k + 1) * rb_wire > min(lay.size["stage_0"], lay.size["rs_0_0"])):
        return fallback()  # same decision on every rank: depends on shapes and env only
    ring.check()

    parity = ring.flip("moe")
    bank = BANK_MOE_AG + parity
    out_base = lay.off[f"moe_ag_{parity}"]
    ag_rows = ring.view(out_base, t_all * rb_ag).view(t_all, rb_ag)
    out = None if packed_out else torch.empty((t_all, hidden), dtype=torch.bfloat16, device=device)
    main = torch.cuda.current_stream(device)
    grant, ag_need = layer_grant(ring.led, bank)
    if grant:
        if bank in ring.last_done:
            main.wait_event(ring.last_done[bank])
        ring.write(main, grant)

    def result(done):
        res = v3.PackedRows(ag_rows[:num_tokens], fmt_ag_, hidden, outliers_) if packed_out else out[:num_tokens]
        return (res, done) if defer_tail_wait else res

    max_slots = int(os.environ.get("SPARK_ERGO_PREFILL_PACK_SLOTS", "2") or 2)
    n_slots = min(max(2, max_slots), len(plan))
    chunk_max = slot_rows // 4
    expert_scale, shared_scale, scale_bf16 = v3.norm_scale_pair(expert_norm_scale, shared_norm_scale)
    comm_stream = gp.get_ring_comm_stream(device)
    add_stream = gp._stream("ring_add_v2", device,
                            priority=int(os.environ.get("SPARK_ERGO_RING_V2_ADD_PRIORITY", "-1")))
    compute_done = [torch.cuda.Event() for _ in range(n_slots)]
    comm_done: list[Any] = []
    ws = gp._workspace
    homogeneous = local_ == wire_

    for idx, (lo, hi, t_pad, valid_n) in enumerate(plan):
        slot = idx % n_slots
        x_mc = x[lo:hi] if x_chunks_fn is None else x_chunks_fn(idx, lo, hi)
        shared_partial = shared_fn(x_mc)
        topk_weights, topk_ids = route_fn(x_mc)
        if idx == 0:
            top_k = int(topk_ids.shape[1])
            if top_k > lay.top_k:
                raise RuntimeError(f"MoE top_k {top_k} > SPARK_ERGO_RDMA_TOP_K {lay.top_k} the region is sized for")
            # v3's workspace names and shapes: one buffer whichever path a call takes
            packs = ws("ring_v3_pack_buf", (n_slots, slot_rows, top_k + 1, rb_local), torch.uint8, device)
            ids_ws = [ws(f"ring_ids_{s}", (chunk_max, top_k), torch.int32, device) for s in range(n_slots)]
            weights_ws = [ws(f"ring_weights_{s}", (chunk_max, top_k), torch.float32, device) for s in range(n_slots)]
            scratch = (ws("ring_v3_v1_scratch", (slot_rows, top_k + 1, gp.fp8_b128_row_bytes(hidden)), torch.uint8,
                          device) if local_ != v3.FP8B128 and moe_pack_fn is None else None)
        if idx >= n_slots:
            main.wait_event(comm_done[idx - n_slots])
        rows = hi - lo
        pack = packs[slot, :t_pad]
        if t_pad != rows:
            pack[rows:].zero_()  # all-zero bytes decode to 0 in every format
        if local_ == v3.FP8B128:
            gp.grouped_prefill_fp8_tp4_pack(x_mc, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1,
                                            up_inv_scale_sq, pack)
        elif moe_pack_fn is not None:
            moe_pack_fn(x_mc, topk_ids, pack, local_, lo_ol)
        else:
            gp.grouped_prefill_fp8_tp4_pack(x_mc, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1,
                                            up_inv_scale_sq, scratch[:t_pad])
            v3.ring_add(pack[:rows], scratch[:rows], None, hidden, local_, v3.FP8B128, outliers=lo_ol)
        if isinstance(shared_partial, tuple):
            v3.pack_scaled_bf16(*shared_partial, pack, local_, slot_idx=0, outliers=lo_ol)
        else:
            v3.pack_bf16(shared_partial, pack, local_, slot_idx=0, outliers=lo_ol)
        del shared_partial
        chunk = t_pad // 4
        start = rank * chunk
        ids = ids_ws[slot][:valid_n]
        weights = weights_ws[slot][:valid_n]
        if valid_n > 0:
            ids.copy_(topk_ids[start:start + valid_n])
            weights.copy_(topk_weights[start:start + valid_n])
        compute_done[slot].record(main)

        n_sub = v3.ring_subchunks(chunk // 2)
        mc_plan = plan_moe_call(ring.led, rank, t_pad, rows, n_sub, top_k, rb_local, rb_wire, rb_ag, homogeneous,
                                lay.off, out_base + lo * rb_ag, bank, ag_need)
        pack_flat = pack.view(-1)

        def run_op(op: Op, stream, pack_flat=pack_flat, ids=ids, weights=weights, valid_n=valid_n, lo=lo, hi=hi):
            def t(sp: Span, rows: int):
                buf = ring.u8 if sp.space == REGION else pack_flat
                return buf[sp.off:sp.off + rows * sp.stride]

            if op.kind == "copy":
                ring.memcpy(t(op.out, op.rows), t(op.a, op.rows), op.rows * op.a.stride, stream)
            elif op.kind == "transcode":
                v3.ring_add(t(op.out, op.rows), t(op.a, op.rows), None, hidden, wire_, local_, outliers=outliers_)
            elif op.kind == "add":
                v3.ring_add(t(op.out, op.rows), t(op.a, op.rows), t(op.b, op.rows), hidden, wire_, local_,
                            outliers=outliers_)
            elif op.kind == "combine":
                v3.final_rmsnorm_combine_v3(
                    None, t(op.a, op.rows).view(op.rows, top_k + 1, rb_local),
                    t(op.b, op.rows).view(op.rows, top_k + 1, rb_wire), expert_scale, shared_scale,
                    ids[op.r0:], weights[op.r0:], max(0, min(op.r1, valid_n) - op.r0), eps, hidden,
                    local_, wire_, t(op.out, op.rows).view(op.rows, rb_ag), fmt_ag_, outliers_, scale_bf16)
            elif op.kind == "unpack":
                v3.unpack_bf16(out[lo:hi], t(op.a, op.rows).view(op.rows, rb_ag), hidden, fmt_ag_, outliers=outliers_)
            else:
                raise ValueError(op.kind)

        unpack = None if packed_out else Op("unpack", rows, a=Span(REGION, out_base + lo * rb_ag, rb_ag))
        comm_done.append(run_moe_mc(_Backend(ring, run_op), mc_plan, add_stream, comm_stream, compute_done[slot],
                                    unpack))
    ring.last_done[bank] = comm_done[-1]
    if not defer_tail_wait:
        main.wait_stream(comm_stream)
        main.wait_stream(add_stream)
    return result(comm_done)


# ------------------------------------------------------------------------------ drop-in: wo AllReduce

def tp4_allreduce_rows_async_rdma(ws, lo: int, hi: int, group=None, rank: int | None = None,
                                  world_size: int | None = None, wire: int | None = None,
                                  outliers: tuple[int, ...] | None = None, return_packed: bool | None = None,
                                  x_scale=None, w_scale=None):
    """Drop-in for `prefill_comm_v3.tp4_allreduce_rows_async_v3` (same arguments, returned comm-stream event or
    `(event, PackedRows)`). The ring, the AllGather and the in-place pack run on the RDMA proxy and UMA rows."""
    import torch

    v3 = _v3()
    gp = v3._gp()
    hidden = int(ws.shape[1])
    wire_ = v3.wire_from_env("SPARK_ERGO_WO_AR_WIRE") if wire is None else wire
    packed_out = v3.zero_unpack_from_env() if return_packed is None else bool(return_packed)
    scaled = x_scale is not None or w_scale is not None
    if scaled and (x_scale is None or w_scale is None):
        raise ValueError("x_scale and w_scale go together")
    if wire_ is None or ws.dtype != torch.bfloat16 or tuple(ws.stride()) != (hidden, 1) or hidden % 1024:
        if packed_out or scaled:
            raise ValueError("return_packed / x_scale need a packed wo AllReduce wire (SPARK_ERGO_WO_AR_WIRE)")
        return gp.tp4_allreduce_rows_async(ws, lo, hi, group, rank, world_size)
    outliers_ = v3.outliers_from_env(hidden) if outliers is None else v3.validate_outliers(outliers, hidden)
    group, rank = gp._tp_ring(group, rank, world_size)
    rb = v3.row_bytes(wire_, hidden, len(outliers_))
    ring = None if _capturing() else get_ring(group, rank, ws.device, hidden)
    lay = ring.layout if ring is not None else None
    rows = hi - lo
    t_pad = gp._round_up(max(rows, 1), 8)
    if (ring is None or "wo_ag_0" not in lay.off or (gp._round_up(int(ws.shape[0]), 8) + 8) * rb > lay.size["wo_ag_0"]
            or t_pad * rb > lay.size["wo_pack"] or t_pad // 8 * rb > lay.size["rs_0_0"]):
        return v3.tp4_allreduce_rows_async_v3(ws, lo, hi, group, rank, world_size, wire, outliers, return_packed,
                                              x_scale, w_scale)
    ring.check()
    device = ws.device
    main = torch.cuda.current_stream(device)
    comm = gp.get_ring_comm_stream(device)
    ready = torch.cuda.Event()
    ready.record(main)
    grant: list[tuple[int, int]] = []
    if lo == 0:  # a new layer (chunks of a layer start at row 0): one AllGather buffer per layer, two alternate
        ring.flip("wo")
        grant, ring.wo_need = layer_grant(ring.led, BANK_WO_AG + ring.parity["wo"])
    parity = ring.parity["wo"]
    bank = BANK_WO_AG + parity
    out_base = lay.off[f"wo_ag_{parity}"]
    ag_rows = ring.view(out_base, (gp._round_up(int(ws.shape[0]), 8) + 8) * rb).view(-1, rb)
    packed = v3.PackedRows(ag_rows[lo:hi], wire_, hidden, outliers_) if packed_out else None
    if rows <= 0:
        with torch.cuda.stream(comm):
            comm.wait_event(ready)
            ring.write(comm, grant)
        done = torch.cuda.Event()
        done.record(comm)
    else:
        plan = plan_wo_call(ring.led, rank, t_pad, rows, v3.ring_subchunks(t_pad // 8), rb, lay.off,
                            out_base + lo * rb, bank, ring.wo_need)
        pack = ring.view(lay.off["wo_pack"], t_pad * rb).view(t_pad, rb)

        def run_op(op: Op, stream):
            def t(sp: Span, n: int):
                return ring.u8[sp.off:sp.off + n * sp.stride]

            if op.kind == "wo_pack":
                if scaled:
                    v3.pack_scaled_bf16(ws[lo:hi], x_scale, w_scale, pack[:rows], wire_, outliers=outliers_)
                else:
                    v3.rowop(v3.BF16, v3.NONE, wire_, ws[lo:hi], 2 * hidden, None, 0, pack, rb, rows, hidden,
                             outliers_)
                if t_pad != rows:
                    pack[rows:].zero_()  # all-zero bytes decode to 0 in every format
            elif op.kind == "add":
                v3.ring_add(t(op.out, op.rows), t(op.a, op.rows), t(op.b, op.rows), hidden, wire_, outliers=outliers_)
            elif op.kind == "unpack":
                v3.unpack_bf16(ws[lo:hi], t(op.a, op.rows).view(op.rows, rb), hidden, wire_, outliers=outliers_)
            else:
                raise ValueError(op.kind)

        unpack = None if packed_out else Op("unpack", rows, a=Span(REGION, out_base + lo * rb, rb))
        done = run_wo(_Backend(ring, run_op), plan, comm, ready, grant, unpack)
    ring.last_done[bank] = done
    return (done, packed) if packed_out else done
