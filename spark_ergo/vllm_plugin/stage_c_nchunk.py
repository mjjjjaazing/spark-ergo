"""N-chunk prefill: balanced micro-chunk planner, N-way Stage B/C, multi-request attention-metadata splits, and the
analytical N-chunk cost and memory models behind their defaults.

Stdlib at import (torch only inside functions that touch tensors), so the planner, the models and the host-side split
plan run and test anywhere. Every hook into `grouped_prefill.py` / `ergo_exl3_model.py` is opt-in:

- `balanced_micro_chunk(T)` -> the `micro_chunk` `_micro_chunk_plan` uses when it gets None
  (`SPARK_ERGO_PREFILL_BALANCED_CHUNKS=1`). The MoE pipeline and the Stage B/C bounds both read that one plan.
- `wo_overlap_bounds_nchunk` = `_wo_overlap_bounds` without the `len(plan) == 2` limit.
- `stage_c_nchunk_forward` = `_stage_c_forward` for any N >= 2, plus multi-request metadata splits
  (`split_attn_metadata_nchunk`) and an earlier release of the previous layer's tail buffers.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import copy
import dataclasses
from functools import lru_cache, wraps
import importlib
import math
import os
from typing import Any

ALIGN = 16  # cut granularity: 2 * world_size (balanced ring halves) and a multiple of Q_BLOCK_ALIGN
# Rows per Triton attention q-block on prefill (sm121 BLOCK_M=64 / GQA 8; stock BLOCK_Q=2 divides it). A cut at a
# request-local multiple keeps every row in the same q-block grouping, hence the same KV tile walk and the same bits.
Q_BLOCK_ALIGN = 8
MAX_3D_QUERY_LEN = 8  # vLLM / sm121 pick the split-K (3D) kernel only when max_query_len <= 8: keep parts above it
DEFAULT_MIN_CHUNK = 1024
# Model optimum (see `crossover_rows`): chunks <= 3456 rows keep mu = c * 8 / 256 <= 108 routes per expert, inside one
# 128-row grouped-GEMM segment for ~97% of experts. 4096 sits right on the segment edge (mu = 128): ~48% of experts
# pay a second, mostly empty segment.
MODEL_CAP = 3456
AUX_LAYERS = (1, 16, 31, 46, 61)  # DSpark target_layer_ids (config/cluster.json): no tail is deferred into them


def _round_up(n: int, mult: int) -> int:
    return -(-n // mult) * mult


# ---- Lever 1: balanced adaptive micro-chunk planner ---------------------------------------------------------------


def plan_num_chunks(num_tokens: int, *, num_chunks: int = 0, cap: int = MODEL_CAP,
                    min_chunk: int = DEFAULT_MIN_CHUNK) -> int:
    """Micro-chunk count for a prefill of `num_tokens` rows: `num_chunks` when set, else ceil(T / cap) but at least
    2, then cut so every chunk keeps >= `min_chunk` rows. 1 (no split) when T < 2 * min_chunk."""
    min_chunk = max(1, min_chunk)
    if num_tokens < 2 * min_chunk:
        return 1
    n = num_chunks or max(2, -(-num_tokens // max(1, cap)))
    return max(1, min(n, num_tokens // min_chunk))


def balanced_micro_chunk(num_tokens: int, env: Any = None) -> int | None:
    """The `micro_chunk` for `_micro_chunk_plan` that cuts `num_tokens` into N nearly equal 16-aligned chunks, or
    None when `SPARK_ERGO_PREFILL_BALANCED_CHUNKS` != 1 (legacy plan).

    N = `SPARK_ERGO_PREFILL_NUM_CHUNKS` (0 = auto: ceil(T / cap), at least 2), cap = `SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK`
    (default MODEL_CAP), every chunk >= `SPARK_ERGO_PREFILL_MIN_CHUNK_TOKENS` (default 1024). E.g. T=5175 N=2 ->
    2592 (2592 + 2583), T=8192 N=3 -> 2736 (2736 + 2736 + 2720), T=8192 N=4 -> 2048."""
    env = os.environ if env is None else env
    if env.get("SPARK_ERGO_PREFILL_BALANCED_CHUNKS", "0") != "1":
        return None
    n = plan_num_chunks(
        num_tokens,
        num_chunks=int(env.get("SPARK_ERGO_PREFILL_NUM_CHUNKS") or 0),
        cap=int(env.get("SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK") or MODEL_CAP),
        min_chunk=int(env.get("SPARK_ERGO_PREFILL_MIN_CHUNK_TOKENS") or DEFAULT_MIN_CHUNK),
    )
    if n <= 1:
        return max(1, num_tokens)
    return _round_up(-(-num_tokens // n), ALIGN)


def balanced_bounds(num_tokens: int, n: int, align: int = ALIGN) -> list[tuple[int, int]]:
    """Row bounds `_micro_chunk_plan` produces for the balanced `micro_chunk` of an N-way split."""
    if n <= 1 or num_tokens <= 0:
        return [(0, num_tokens)]
    mc = _round_up(-(-num_tokens // n), align)
    return [(lo, min(lo + mc, num_tokens)) for lo in range(0, num_tokens, mc)]


# ---- Lever 1: N-chunk cost model ------------------------------------------------------------------------------------

SEGMENT_ROWS = 128  # grouped_prefill_fp8.cu: grid z = (expert, 128-row segment); each segment decodes the whole trellis


@lru_cache(maxsize=4096)
def expected_segments(rows: int, experts: int = 256, top_k: int = 8, seg_rows: int = SEGMENT_ROWS) -> float:
    """E[sum_e ceil(n_e / seg_rows)] for `rows` tokens routed uniformly: n_e ~ Poisson(rows * top_k / experts).

    The grouped FP8 MoE launches one CTA column per (expert, 128-row segment) and every segment decodes the expert's
    full EXL3 trellis, so this (not the chunk count) is what an extra micro-chunk re-pays. At c >= 1024 rows every
    expert is hit in every chunk (P(miss) = e^-32), so each chunk costs at least `experts` segments."""
    mu = rows * top_k / experts
    if mu <= 0:
        return 0.0
    total = 0.0
    log_mu = math.log(mu)
    for n in range(1, int(mu + 14 * math.sqrt(mu) + 60)):
        total += math.exp(n * log_mu - mu - math.lgamma(n + 1)) * -(-n // seg_rows)
    return experts * total


@dataclasses.dataclass(frozen=True)
class CostModel:
    """Per-MoE-layer prefill costs (ms) from the Wave-0 T=8192 4-Spark trace (64 layers, wall 6,754.7 ms, Stage C on).

    Per token unless noted; comm values are comm-stream busy, so they already include overlap contention.
    `comm_stretch` maps busy time to critical-path time (the ring's comm stream also waits on its add stream between
    hops); `calibrate()` sets it so `simulate_prefill` reproduces the trace's exposed 1,335.9 ms at T=8192, N=2."""

    attn_ms_per_token: float = 24.4 / 8192  # M17 README: half-0 attention block (norm+wqkv+attn+wo) ~12.2 ms/L
    ring_ms_per_token: float = (3144.9 + 385.3) / 63 / 8192  # Wave-0: comm.moe_ring + comm.moe_ag
    wo_ar_ms_per_token: float = 1067.2 / 63 / 8192  # Wave-0: comm.wo_ar
    # Two-point fit of the M10 kernel (T=2048 11.63, T=8192 32.99 ms/L) to segments + routes predicts 18.59 ms/L at
    # T=4096 (measured 18.37 pre-M13); scaled to M14's measured 16.41 ms/L at T=4096: 30.76 us/segment.
    segment_ms: float = 0.030762
    main_ms_per_layer: float = (6754.7 - 1335.9) / 64  # Wave-0 main-stream busy per layer at T=8192, N=2 (4096 x 2)
    ref_tokens: int = 8192
    ref_chunk: int = 4096
    comm_stretch: float = 1.1166  # calibrate() -> 1.1166

    @property
    def linear_ms_per_token(self) -> float:
        """Everything on main that scales with rows (shared expert, router, sort, rotate, MMA rows, norms, contention)."""
        segs = self.ref_tokens // self.ref_chunk * self.segment_ms * expected_segments(self.ref_chunk)
        return (self.main_ms_per_layer - self.attn_ms_per_token * self.ref_tokens - segs) / self.ref_tokens

    def moe_ms(self, rows: int) -> float:
        return self.segment_ms * expected_segments(rows) + self.linear_ms_per_token * rows


MODEL = CostModel()
WAVE0_EXPOSED_MS = 1335.9


def simulate_prefill(chunks: list[int], model: CostModel = MODEL, *, stage_c: bool = True, order: str = "phase",
                     slots: int = 2, aux_layers: tuple[int, ...] = AUX_LAYERS, num_layers: int = 64) -> dict:
    """Two-stream event model of one prefill forward over the MoE layers 1..num_layers-1 with micro-chunk sizes
    `chunks`, mirroring `_stage_c_forward` + `grouped_prefill_fp8_tp4_pipelined`:

      main, per chunk h:  wait prev-layer done[h]; attention + wo GEMM          (order="phase", the current code)
      main, per chunk h:  wait wo_done[h] and done[h - slots]; MoE compute
      comm FIFO:          wo AllReduce_h after its GEMM; Ring-FP8-RS_h + AllGather_h after MoE_h

    A layer joins its last ring instead of deferring it when the next layer is an aux layer or the last one.
    order="interleaved" runs attention_h then MoE_h per chunk (AllReduce_{h+1} queues behind ring_h on the FIFO).
    stage_c=False or one chunk = Stage A: wo AllReduce synchronous on main, every layer joins its ring.
    Returns ms over the MoE layers: wall, main_busy, exposed (= wall - main_busy), and segments."""
    m, stretch = model, model.comm_stretch
    n = len(chunks)
    overlap = stage_c and n >= 2
    t_main = t_comm = busy = segments = 0.0
    prev_done: list[float] | None = None
    for layer in range(1, num_layers):
        if prev_done is None:
            t_main = max(t_main, t_comm)
        wo_done: list[float] = []
        done: list[float] = []

        def attention(h: int) -> None:
            nonlocal t_main, t_comm, busy
            if prev_done is not None:
                t_main = max(t_main, prev_done[h])
            d = m.attn_ms_per_token * chunks[h]
            t_main += d
            busy += d
            ar = m.wo_ar_ms_per_token * chunks[h] * stretch
            if overlap:
                t_comm = max(t_comm, t_main) + ar
                wo_done.append(t_comm)
            else:  # upstream RowParallelLinear: synchronous AllReduce
                t_main = t_comm = max(t_comm, t_main) + ar
                wo_done.append(t_main)

        def moe(h: int) -> None:
            nonlocal t_main, t_comm, busy, segments
            t_main = max(t_main, wo_done[h])
            if h >= slots:
                t_main = max(t_main, done[h - slots])
            segments += expected_segments(chunks[h])
            d = m.moe_ms(chunks[h])
            t_main += d
            busy += d
            t_comm = max(t_comm, t_main) + m.ring_ms_per_token * chunks[h] * stretch
            done.append(t_comm)

        if not overlap or order == "phase":
            for h in range(n):
                attention(h)
            for h in range(n):
                moe(h)
        else:
            for h in range(n):
                attention(h)
                moe(h)
        nxt = layer + 1
        if overlap and nxt < num_layers and nxt not in aux_layers:
            prev_done = done
        else:
            t_main = max(t_main, done[-1])
            prev_done = None
    return {"wall": t_main, "main_busy": busy, "exposed": t_main - busy, "segments": segments}


def calibrate(model: CostModel = MODEL, exposed_ms: float = WAVE0_EXPOSED_MS) -> float:
    """`comm_stretch` for which `simulate_prefill` of the Wave-0 shape (T=8192, 4096 x 2, Stage C) exposes `exposed_ms`."""
    lo, hi = 0.5, 4.0
    for _ in range(60):
        mid = (lo + hi) / 2
        m = dataclasses.replace(model, comm_stretch=mid)
        if simulate_prefill([model.ref_chunk] * (model.ref_tokens // model.ref_chunk), m)["exposed"] < exposed_ms:
            lo = mid
        else:
            hi = mid
    return lo


def chunk_sizes(bounds: list[tuple[int, int]]) -> list[int]:
    return [hi - lo for lo, hi in bounds]


def crossover_rows(tokens=(2048, 4096, 5175, 8192, 12288, 16384), ns=(1, 2, 3, 4, 5, 6),
                   model: CostModel = MODEL, slots: int = 2) -> list[dict]:
    """Model rows per (T, N) for balanced chunks, plus the legacy `mc=4096` plan as the current code runs it (Stage C
    only when it has exactly 2 chunks)."""
    rows = []
    for t in tokens:
        legacy = [min(4096, t - lo) for lo in range(0, t, 4096)]
        cands = [("legacy-4096", legacy, len(legacy) == 2)]
        cands += [(f"N={n}", chunk_sizes(balanced_bounds(t, n)), n >= 2) for n in ns]
        for name, chunks, stage_c in cands:
            if name != "N=1" and len(chunks) >= 2 and min(chunks) < 512:
                continue
            r = simulate_prefill(chunks, model, stage_c=stage_c, slots=slots)
            rows.append({"T": t, "plan": name, "chunks": chunks, "stage_c": stage_c and len(chunks) >= 2,
                         "wall_ms": r["wall"], "exposed_ms": r["exposed"], "main_busy_ms": r["main_busy"],
                         "segments_per_layer": r["segments"] / 63, "tok_s": 1000 * t / r["wall"]})
    return rows


def break_even_segment_ms(num_tokens: int, n_a: int, n_b: int, model: CostModel = MODEL) -> float | None:
    """In-situ per-segment cost at which balanced N=n_a and N=n_b have equal modeled wall (n_b wins below it)."""

    def gap(seg_ms: float) -> float:
        m = dataclasses.replace(model, segment_ms=seg_ms)
        a = simulate_prefill(chunk_sizes(balanced_bounds(num_tokens, n_a)), m)["wall"]
        b = simulate_prefill(chunk_sizes(balanced_bounds(num_tokens, n_b)), m)["wall"]
        return b - a

    lo, hi = 0.0, 0.2
    if (gap(lo) > 0) == (gap(hi) > 0):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if (gap(mid) > 0) == (gap(lo) > 0):
            lo = mid
        else:
            hi = mid
    return lo


# ---- Lever 4: per-rank memory audit ----------------------------------------------------------------------------------

MIB = 1 << 20
GIB = 1 << 30


def memory_audit(num_tokens: int, micro_chunk: int, *, shared_rot: bool = False, drop_pending: bool = True,
                 n_slots: int = 2, hidden: int = 8192, top_k: int = 8, inter_local: int = 1024,
                 aux_layers: int = len(AUX_LAYERS)) -> dict[str, int]:
    """Per-rank bytes of every prefill buffer whose size depends on T or the micro-chunk (TP4 Ergo shapes).

    Workspaces are grow-only TLS `_workspace` buffers: once a T-sized prefill ran they stay resident. Activations are
    the Stage C peak at the end of a deferring layer's MoE: residual in (fp32), attention input (bf16), mid residual
    (fp32), MoE output (bf16), the deferred residual (fp32) and next input (bf16); `drop_pending=False` adds the
    previous layer's MoE output + mid residual that `_stage_c_forward` keeps referenced through the MoE. Plus the
    `aux_layers` bf16 hidden states held for DSpark. The caching allocator keeps that peak reserved.
    `shared_rot`: one rotated FP8 input row per token instead of per route (needs one `up_suh` shared by all experts).
    Not counted (T-independent or not visible here): weights, KV pool, NCCL/cuBLAS workspaces, CUDA graphs, DSpark's
    own buffers."""
    t = num_tokens
    c = min(t, micro_chunk)
    n = len(range(0, t, _round_up(micro_chunk, 8))) if t else 0
    slots = min(n_slots, n)
    t_pad = _round_up(c, 8)
    row_bytes = hidden + hidden // 128 * 4
    routes = c * (1 if shared_rot else top_k)
    bf16, fp32 = 2 * t * hidden, 4 * t * hidden
    out = {
        "ws.pack_buf": slots * t_pad * (top_k + 1) * row_bytes,
        "ws.ring_combined": slots * (t_pad // 4) * hidden * 2,
        "ws.ring_recv": 2 * (t_pad // 8) * (top_k + 1) * row_bytes,
        "ws.ring_ids_weights": slots * (t_pad // 4) * top_k * 8,
        "ws.rot_fp8": routes * hidden,
        "ws.up_scales": routes * 4,
        "ws.act_fp8": c * top_k * inter_local,
        "ws.down_scales": c * top_k * (inter_local // 128) * 4,
        "ws.wo_allreduce": bf16,
        "act.stage_c": 3 * fp32 + 3 * bf16 + (0 if drop_pending else fp32 + bf16),
        "act.aux_hidden": aux_layers * bf16,
    }
    out["workspaces"] = sum(v for k, v in out.items() if k.startswith("ws."))
    out["activations"] = out["act.stage_c"] + out["act.aux_hidden"]
    out["total"] = out["workspaces"] + out["activations"]
    return out


# ---- Lever 3: multi-request / mixed-batch metadata split -------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PartSpec:
    """One micro-chunk `[lo, hi)` of a packed batch: requests `r0..r1` (indices into `query_start_loc`), its longest
    piece, and `trim` = rows of request r1 after `hi` (its piece attends `trim` fewer keys)."""

    lo: int
    hi: int
    r0: int
    r1: int
    max_query_len: int
    trim: int


def plan_metadata_split(host_qsl: tuple[int, ...], bounds: list[tuple[int, int]]) -> list[PartSpec] | None:
    """Host-side plan for cutting a packed batch (`host_qsl` = [0, q0, q0+q1, ..., T]) at `bounds`; None (fail closed
    to Stage B) unless every cut keeps the attention bit-identical:

    - a cut inside request r sits at a request-local multiple of Q_BLOCK_ALIGN (same q-block grouping, so the same
      KV tile walk per row; a cut on a request boundary is always fine);
    - every part keeps max_query_len > MAX_3D_QUERY_LEN, so it runs the same 2D kernel as the unsplit prefill.

    Causal equivalence: request r has context c_r = s_r - q_r. Unsplit row i (0 <= i < q_r) attends keys
    [0, c_r + i]. In the part holding rows [a, b) of r, seq_len' = s_r - (q_r - b) and q' = b - a, so local row
    i - a attends [0, seq_len' - q' + (i - a)] = [0, c_r + i]: the same keys, written by earlier parts (KV of rows
    < a) or by this part's own cache update (rows a..i), since parts run in order on one stream."""
    if len(host_qsl) < 2 or host_qsl[0] != 0 or any(b < a for a, b in zip(host_qsl, host_qsl[1:])):
        return None
    if not bounds or bounds[0][0] != 0 or bounds[-1][1] != host_qsl[-1]:
        return None
    if any(lo >= hi for lo, hi in bounds) or any(a[1] != b[0] for a, b in zip(bounds, bounds[1:])):
        return None
    specs = []
    for lo, hi in bounds:
        r0 = bisect_right(host_qsl, lo) - 1  # request holding row lo
        r1 = bisect_left(host_qsl, hi) - 1  # request holding row hi - 1
        if (lo - host_qsl[r0]) % Q_BLOCK_ALIGN:
            return None
        longest = max(min(host_qsl[r + 1], hi) - max(host_qsl[r], lo) for r in range(r0, r1 + 1))
        if longest <= MAX_3D_QUERY_LEN:
            return None
        specs.append(PartSpec(lo, hi, r0, r1, longest, host_qsl[r1 + 1] - hi))
    return specs


_UNSPLITTABLE = ("mm_prefix_range", "mm_prefix_range_tensor", "rswa_prefix_lens", "scheduler_metadata",
                 "prefix_scheduler_metadata")


def _host_query_start_loc(m: Any, num_tokens: int) -> tuple[int, ...] | None:
    """Host copy of `m.query_start_loc` with no GPU sync: [0, T] for one request, else the scheduler's CPU tensor
    stashed as `query_start_loc_cpu` (`install_host_qsl_stash`); None when neither is known."""
    if tuple(m.query_start_loc.shape) == (2,):
        return (0, num_tokens)
    host = getattr(m, "query_start_loc_cpu", None)
    if host is None or getattr(host, "is_cuda", False):  # never read a device tensor back
        return None
    host = tuple(int(v) for v in (host.tolist() if hasattr(host, "tolist") else host))
    if len(host) != m.query_start_loc.shape[0] or host[0] != 0 or host[-1] != num_tokens:
        return None
    return host


def _split_one_nchunk(m: Any, num_tokens: int, bounds: list[tuple[int, int]]) -> list[Any] | None:
    """Triton attention metadata of a causal prefill batch (one or many requests, prefill and decode rows packed)
    cut into the rows of `bounds`, run one after the other on one stream; None unless the cut is exact. No GPU sync:
    new `query_start_loc` / `seq_lens` come from device slices plus host-known offsets."""
    try:
        qsl, seq_lens, slots, table = m.query_start_loc, m.seq_lens, m.slot_mapping, m.block_table
        ok = (
            dataclasses.is_dataclass(m) and not isinstance(m, type)
            and type(m.num_actual_tokens) is int and m.num_actual_tokens == num_tokens
            and type(m.max_query_len) is int and type(m.max_seq_len) is int and m.max_seq_len >= 1
            and qsl.ndim == 1 and qsl.shape[0] >= 2 and tuple(seq_lens.shape) == (qsl.shape[0] - 1,)
            and table.shape[0] >= qsl.shape[0] - 1
            and (slots is None or (slots.ndim == 1 and slots.shape[0] >= num_tokens))
            and getattr(m, "causal", True) is True
            and getattr(m, "use_cascade", False) is False
            and all(getattr(m, name, None) is None for name in _UNSPLITTABLE)
        )
        host = _host_query_start_loc(m, num_tokens) if ok else None
    except AttributeError:
        return None
    if host is None or m.max_query_len != max(b - a for a, b in zip(host, host[1:])):
        return None
    specs = plan_metadata_split(host, bounds)
    if specs is None:
        return None
    import torch

    num_reqs = len(host) - 1
    parts = []
    for s in specs:
        p = copy.copy(m)
        p.num_actual_tokens = s.hi - s.lo
        p.max_query_len = s.max_query_len
        p.query_start_loc = (qsl[s.r0:s.r1 + 2] - s.lo).clamp(min=0, max=s.hi - s.lo)
        lens = seq_lens[s.r0:s.r1 + 1]
        if s.trim:
            lens = lens - s.trim if s.r0 == s.r1 else torch.cat([lens[:-1], lens[-1:] - s.trim])
        p.seq_lens = lens
        p.max_seq_len = m.max_seq_len - s.trim if s.r0 == s.r1 else m.max_seq_len  # an upper bound is allowed
        p.block_table = table if (s.r0, s.r1 + 1) == (0, num_reqs) else table[s.r0:s.r1 + 1]
        if slots is not None:
            p.slot_mapping = slots[s.lo:s.hi]
        if hasattr(m, "num_reqs"):
            p.num_reqs = s.r1 - s.r0 + 1
        if getattr(m, "query_start_loc_cpu", None) is not None:
            p.query_start_loc_cpu = tuple(min(max(v - s.lo, 0), s.hi - s.lo) for v in host[s.r0:s.r1 + 2])
        parts.append(p)
    return parts


def split_attn_metadata_nchunk(meta: Any, num_tokens: int, bounds: list[tuple[int, int]]) -> list[Any] | None:
    """`forward_context.attn_metadata` (one object, or a dict of them per layer) for each micro-chunk, or None unless
    every distinct metadata object splits exactly (each is split once; layer names are kept)."""
    values = list(meta.values()) if isinstance(meta, dict) else [meta]
    parts: dict[int, list[Any]] = {}
    for m in values:
        if id(m) not in parts:
            split = _split_one_nchunk(m, num_tokens, bounds)
            if split is None:
                return None
            parts[id(m)] = split
    if not parts:
        return None
    if isinstance(meta, dict):
        return [{name: parts[id(m)][h] for name, m in meta.items()} for h in range(len(bounds))]
    return parts[id(meta)]


def split_slot_mapping_nchunk(slot_mapping: Any, num_tokens: int, bounds: list[tuple[int, int]]) -> list[Any] | None:
    """`forward_context.slot_mapping` (`dict[str, Tensor | None]` or None) as zero-copy row views per micro-chunk;
    None when unsupported."""
    if slot_mapping is None:
        return [None] * len(bounds)
    if not isinstance(slot_mapping, dict):
        return None
    views: dict[int, list[Any]] = {}
    for v in slot_mapping.values():
        if v is None or id(v) in views:
            continue
        if getattr(v, "ndim", None) != 1 or v.shape[0] < num_tokens:
            return None
        views[id(v)] = [v[lo:hi] for lo, hi in bounds]
    return [{k: None if v is None else views[id(v)][h] for k, v in slot_mapping.items()} for h in range(len(bounds))]


def install_host_qsl_stash(builder_cls: Any = None) -> bool:
    """Wrap `TritonAttentionMetadataBuilder.build` so each built metadata carries the scheduler's host
    `query_start_loc_cpu` (already a CPU tensor in `CommonAttentionMetadata`: no copy, no sync). Lets the N-chunk
    split cut multi-request batches; without it they stay on Stage B."""
    if builder_cls is None:
        try:
            from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder as builder_cls
        except ImportError:
            return False
    build = builder_cls.build
    if getattr(build, "_spark_ergo_host_qsl", False):
        return True

    @wraps(build)
    def stash_build(self: Any, *args: Any, **kwargs: Any) -> Any:
        meta = build(self, *args, **kwargs)
        common = kwargs.get("common_attn_metadata", args[1] if len(args) > 1 else None)
        host = getattr(common, "query_start_loc_cpu", None)
        if host is not None and dataclasses.is_dataclass(meta):
            meta.query_start_loc_cpu = host
        return meta

    stash_build._spark_ergo_host_qsl = True
    builder_cls.build = stash_build
    return True


# ---- Lever 2: N-chunk Stage B / Stage C ------------------------------------------------------------------------------


def _em() -> Any:
    return importlib.import_module("spark_ergo.vllm_plugin.ergo_exl3_model")


def wo_overlap_bounds_nchunk(block: Any, x: Any) -> list[tuple[int, int]] | None:
    """`_wo_overlap_bounds` for any number (>= 2) of pipelined MoE micro-chunks. The bounds come from the same
    `_micro_chunk_plan(T, None, ...)` call the MoE pipeline makes, so both always agree."""
    wo = block.attention.wo
    if (
        os.environ.get("SPARK_ERGO_PREFILL_WO_OVERLAP", "1") != "1"
        or wo.bias is not None
        or not getattr(wo, "reduce_results", True)
        or not getattr(wo, "input_is_parallel", True)
        or not block.feed_forward._use_pipelined_prefill(x)
    ):
        return None
    from spark_ergo.vllm_plugin.grouped_prefill import _micro_chunk_plan

    plan = _micro_chunk_plan(x.shape[0], None, 0)
    return [(lo, hi) for lo, hi, _, _ in plan] if len(plan) >= 2 else None


def stage_c_plan_nchunk(block: Any, x: Any, state: dict) -> Any:
    """`(bounds, forward_context, attn_metadata, part_metadata, slot_mapping, part_slots)` when N-chunk Stage C applies
    to `block` on `x`, else None. The split is made once per forward context (cached in `state["split_n"]`)."""
    if os.environ.get("SPARK_ERGO_PREFILL_STAGE_C", "1") != "1":
        return None
    bounds = wo_overlap_bounds_nchunk(block, x)
    if bounds is None:
        return None
    fc = _em()._forward_context()
    meta = getattr(fc, "attn_metadata", None)
    if meta is None:
        return None
    slot_mapping = getattr(fc, "slot_mapping", None)
    key = (x.shape[0], tuple(bounds))
    cached = state.get("split_n")
    if cached is None or cached[0] is not fc or cached[1] is not meta or cached[2] is not slot_mapping or cached[3] != key:
        parts = split_attn_metadata_nchunk(meta, x.shape[0], bounds)
        part_slots = split_slot_mapping_nchunk(slot_mapping, x.shape[0], bounds) if parts is not None else None
        if parts is not None and part_slots is None and not state.get("slot_mapping_noted"):
            state["slot_mapping_noted"] = True
            print(f"[spark-ergo] prefill Stage C off: unsupported forward_context.slot_mapping "
                  f"({type(slot_mapping).__name__})", flush=True)
        cached = state["split_n"] = (fc, meta, slot_mapping, key, parts, part_slots)
    if cached[4] is None or cached[5] is None:
        return None
    return bounds, fc, meta, cached[4], slot_mapping, cached[5]


def stage_c_nchunk_forward(
    block: Any, forward: Any, rn_op: Any, state: dict, index: int,
    positions: Any, residual: Any, attention_input: Any, next_norm: Any,
) -> tuple[Any, Any]:
    """`_stage_c_forward` for N >= 2 micro-chunks (drop-in: same partial arguments, same `state`).

    Per chunk h in order: finish the previous layer's post-FFN norm on rows h (waits its `done[h]`),
    then this layer's attention on rows h with part-h metadata, its wo GEMM and the wo AllReduce queued on
    the comm stream. With N chunks only the last ring (1/N of the rows) is still on the wire when main reaches it, and
    chunks 0..N-2 of attention hide it. Then the N-chunk pipelined MoE (attention-phase-then-MoE-phase: AllReduces are
    queued ahead of the rings on the single FIFO comm stream). Aux / fallback handling as in
    `_stage_c_forward`. The previous layer's tail buffers are released right after the attention loop (main has
    waited all its `done` events), not at return, which lowers the per-layer activation peak by 6 * T * H bytes."""
    import torch

    em = _em()
    from spark_ergo.vllm_plugin.grouped_prefill import (
        get_ring_comm_stream,
        linear_apply_into,
        tp4_allreduce_rows_async,
    )

    device = attention_input.device
    main = torch.cuda.current_stream(device)
    pend = state["pending"]
    if pend is not None and pend.residual is not residual:
        main.wait_event(pend.done[-1])  # left behind by a forward that raised
        pend = state["pending"] = None
    plan = stage_c_plan_nchunk(block, attention_input, state)
    if pend is not None and (plan is None or len(plan[0]) != len(pend.bounds)):
        for h in range(len(pend.bounds)):
            em._finish_pending_rows(rn_op, pend, h)
        pend = state["pending"] = None
    if plan is None:
        return em._wo_overlap_forward(
            block, forward, rn_op, positions, residual, attention_input, next_norm, layer_id=index
        )

    bounds, fc, meta, parts, slot_mapping, part_slots = plan
    num_tokens = attention_input.shape[0]
    if not state.get("stage_c_nchunk_logged"):
        state["stage_c_nchunk_logged"] = True
        print(f"[spark-ergo] prefill Stage C N-chunk active (T={num_tokens}, chunks={chunk_sizes(bounds)})", flush=True)
    wo = block.attention.wo
    use_packed_wo = (
        os.environ.get("SPARK_ERGO_RING_V3", "0") == "1"
        and os.environ.get("SPARK_ERGO_ZERO_UNPACK_AG", "0") == "1"
        and os.environ.get("SPARK_ERGO_FUSED_RESIDUAL_NORM_V2", "0") == "1"
        and os.environ.get("SPARK_ERGO_WO_AR_WIRE", "").strip().lower() in ("fp8b128", "fp8b128h")
    )
    post_ffn_fp8_only = (
        os.environ.get("SPARK_ERGO_POST_FFN_FP8_ONLY", "0") == "1"
        and os.environ.get("SPARK_ERGO_FUSED_RESIDUAL_NORM_V2", "0") == "1"
        and os.environ.get("SPARK_ERGO_FUSED_NORM_QUANT_CHAIN", "0") == "1"
        and hasattr(getattr(block.attention, "wqkv", None), "weight_scale")
    )
    if pend is None:
        main.wait_stream(get_ring_comm_stream(device))  # earlier comm users of the wo workspace are done
    ws: list[Any] = [None]
    done: list[Any] = []
    wo_packed: list[Any] = []
    for h, (lo, hi) in enumerate(bounds):
        if pend is not None:
            em._finish_pending_rows(rn_op, pend, h, want_bf16=(not post_ffn_fp8_only or (hi - lo) < 256))

        def wo_forward(x: Any, lo: int = lo, hi: int = hi) -> Any:
            ws[0] = linear_apply_into(wo, x, num_tokens, lo, ws[0])
            res = tp4_allreduce_rows_async(ws[0], lo, hi, allow_packed=use_packed_wo)
            if isinstance(res, tuple):
                ev, packed = res
                done.append(ev)
                wo_packed.append(packed)
            else:
                done.append(res)
            return ws[0][lo:hi]

        fc.attn_metadata = parts[h]
        if slot_mapping is not None:
            fc.slot_mapping = part_slots[h]
        try:
            em._attention_with_split_wo(block, positions[lo:hi], attention_input[lo:hi], wo_forward)
        finally:
            fc.attn_metadata = meta
            if slot_mapping is not None:
                fc.slot_mapping = slot_mapping
    pend = state["pending"] = None  # main waited every done[h]: the previous MoE output + mid residual can go now
    nxt = index + 1
    defer = (
        nxt in state["wrapped"]
        and nxt not in tuple(getattr(state["model"], "aux_hidden_state_layers", None) or ())
        and stage_c_plan_nchunk(state["layers"][nxt], attention_input, state) is not None
    )
    new, next_input, state["pending"] = em._moe_and_post_ffn_norm(
        block, rn_op, residual, attention_input, ws[0], done, bounds, next_norm, defer,
        layer_id=index, wo_packed=(wo_packed if wo_packed else None),
    )
    return new, next_input
