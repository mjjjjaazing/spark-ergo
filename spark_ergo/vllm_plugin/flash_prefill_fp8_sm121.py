"""Dedicated sm_121a FP8-Q x FP8 paged-KV prefill attention (`csrc/flash_prefill_fp8_sm121.cu`) for TP4 Ergo on GB10.

Replaces the 2D prefill launches of vLLM's Triton `kernel_unified_attention` (what `triton_attn_sm121` and
`prefill_long_ctx.PrefillAttnProxy` launch): causal, optional sliding window (vLLM `SLIDING_WINDOW` convention,
0 = global), packed multi-request batches, FP8 Q with per-tensor q / k / v scales, GQA 8, head_dim 128, any
power-of-two KV block size. Both GEMMs run on FP8 tensor cores (Triton's P @ V does not), q-blocks are dispatched
longest-prefix first, and global layers at ctx >= 16K split the KV walk with an in-kernel merge (no second launch).

Stdlib at import; torch / vLLM only inside functions.

  SPARK_ERGO_FLASH_PREFILL_FP8=1          `install_from_env()` puts `FlashPrefillProxy` in front of
                                          `tua.kernel_unified_attention`; call it after `install_prefill_cleanups`
  SPARK_ERGO_FLASH_PREFILL_P=fp8|fp8x2    P quantization: fp8 (one E4M3 term, like Triton's FP8 P) or fp8x2 (hi + lo
                                          E4M3 terms, one extra MMA per PV step, ~16x smaller P error)
  SPARK_ERGO_FLASH_PREFILL_SPLITS=auto|N  KV splits for global layers (auto: wave model at ctx >= 16K)
  SPARK_ERGO_FLASH_PREFILL_STAGES=2|3     cp.async stages (2: 32 KiB SMEM, 3 CTAs/SM; 3: 48 KiB, 2 CTAs/SM)
  SPARK_ERGO_FLASH_PREFILL_LIB=path       library override (default csrc/libflash_prefill_fp8_sm121.so)
"""

from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path
from typing import Any, Callable

from spark_ergo.vllm_plugin import prefill_long_ctx as plc

HEAD_DIM = 128
GQA = 8
BLOCK_Q = 8  # query tokens per CTA
BLOCK_M = BLOCK_Q * GQA  # 64 MMA rows
BLOCK_N = 64  # keys per tile
MAX_SPLITS = 8  # kernel limit
AUTO_MAX_SPLITS = 4  # planner limit: partials are splits x 32 KiB per (q-block, KV head), 90 MB at T=2736, S=4
P_MODES = {"fp8": 0, "fp8x2": 1}
LIB_NAME = "libflash_prefill_fp8_sm121.so"
# ponytail: per-split-CTA cost of the partial write + merge, in KV tiles; a guess until the bench's splits sweep fits it.
SPLIT_OVERHEAD_TILES = 2.0
# Triton kwargs that must be off (or absent) for the CUDA kernel to be an exact stand-in.
_OFF_FLAGS = ("IS_3D", "USE_ALIBI_SLOPES", "USE_ALIBI_SQRT", "USE_QQ_BIAS", "USE_SOFTCAP", "USE_SINKS",
              "USE_PER_SEQ_CAUSAL", "USE_MM_PREFIX", "USE_R_SWA", "USE_FP8", "USE_TD", "USE_TD_QO")


# spark_ergo_flash_prefill_fp8_sm121: q k v out part_o part_lse counters block_table seq_lens qsl q_scale k_scale
# v_scale | softmax_scale | sq0 sq1 so0 so1 sk0 sk1 sk2 sv0 sv1 sv2 | bt_stride num_seqs total_q kv_heads block_size
# window splits stages p_split | stream
RUN_ARGTYPES = [ctypes.c_void_p] * 13 + [ctypes.c_float] + [ctypes.c_int64] * 10 + [ctypes.c_int] * 9 + [ctypes.c_void_p]


def lib_path(env: Any = None) -> Path:
    env = os.environ if env is None else env
    raw = env.get("SPARK_ERGO_FLASH_PREFILL_LIB", "")
    return Path(raw) if raw else Path(__file__).resolve().parents[1] / "csrc" / LIB_NAME


@functools.lru_cache(maxsize=None)
def _lib(path: str) -> Any:
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        raise RuntimeError(f"flash_prefill_fp8_sm121 needs the offline build at {path} "
                           "(python3 scripts/bench_flash_prefill_fp8_sm121.py build)") from exc
    lib.spark_ergo_flash_prefill_fp8_sm121.argtypes = RUN_ARGTYPES
    lib.spark_ergo_flash_prefill_fp8_sm121.restype = ctypes.c_char_p
    lib.spark_ergo_flash_prefill_fp8_sm121_occupancy.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.spark_ergo_flash_prefill_fp8_sm121_occupancy.restype = ctypes.c_int
    return lib


# ---- launch geometry (mirrors the kernel; stdlib, tested on CPU) ---------------------------------------------------


def num_q_blocks(total_q: int, num_seqs: int) -> int:
    """vLLM's q-block count: sequence s owns blocks [qsl[s] // 8 + s, qsl[s + 1] // 8 + s + 1)."""
    return total_q // BLOCK_Q + num_seqs


def scratch_sizes(total_q: int, num_seqs: int, kv_heads: int, splits: int) -> tuple[int, int, int]:
    """(part_o floats, part_lse floats, counter ints) for a split-KV launch (the layout the kernel indexes)."""
    pairs = num_q_blocks(total_q, num_seqs) * kv_heads
    return pairs * splits * BLOCK_M * HEAD_DIM, pairs * splits * BLOCK_M, pairs


def cta_tiles(q0: int, q_len: int, ctx: int, window: int) -> tuple[int, int]:
    """KV tile range [lo, hi) the CTA for queries q0..q0+7 of a (q_len, ctx) sequence walks (before any split)."""
    n_valid = min(BLOCK_Q, q_len - q0)
    p_min = ctx + q0
    p_max = p_min + n_valid - 1
    lo = (max(0, p_min - window + 1) if window > 0 else 0) // BLOCK_N
    return lo, p_max // BLOCK_N + 1


def split_range(lo: int, hi: int, split: int, splits: int) -> tuple[int, int]:
    n = hi - lo
    return lo + n * split // splits, lo + n * (split + 1) // splits


def plan_splits(q_len: int, ctx: int, window: int, kv_heads: int, slots: int, max_splits: int = AUTO_MAX_SPLITS,
                overhead: float = SPLIT_OVERHEAD_TILES) -> int:
    """KV splits minimizing a wave model of one single-request launch: ceil(CTAs * S / slots) waves of
    (mean tiles / S + overhead). Global layers only; the KV walk dominates there, so causal skew is ignored.
    ponytail: mean-tile wave model; switch to plc.makespan over the reversed CTA list if short-ctx skew matters."""
    if window > 0 or q_len <= 0 or slots <= 0:
        return 1
    blocks = -(-q_len // BLOCK_Q)
    mean = sum(hi - lo for lo, hi in (cta_tiles(b * BLOCK_Q, q_len, ctx, 0) for b in range(blocks))) / blocks
    ctas = blocks * kv_heads
    cost = {s: -(-ctas * s // slots) * (mean / s + (overhead if s > 1 else 0.0)) for s in range(1, max_splits + 1)}
    return min(cost, key=lambda s: (cost[s], s))


def parse_splits(raw: str) -> int | None:
    """'auto' / '' -> None (plan), else 1..MAX_SPLITS."""
    raw = (raw or "auto").strip().lower()
    if raw == "auto":
        return None
    n = int(raw)
    if not 1 <= n <= MAX_SPLITS:
        raise ValueError(f"SPARK_ERGO_FLASH_PREFILL_SPLITS={raw!r} must be auto or 1..{MAX_SPLITS}")
    return n


def config_from_env(env: Any = None) -> dict[str, Any]:
    env = os.environ if env is None else env
    p_mode = env.get("SPARK_ERGO_FLASH_PREFILL_P", "fp8").strip().lower()
    stages = int(env.get("SPARK_ERGO_FLASH_PREFILL_STAGES", "2"))
    if p_mode not in P_MODES or stages not in (2, 3):
        raise ValueError(f"SPARK_ERGO_FLASH_PREFILL_P={p_mode!r} (fp8|fp8x2), _STAGES={stages} (2|3)")
    raw_max = env.get("SPARK_ERGO_FLASH_PREFILL_MAX_SPLITS", "").strip()
    max_splits = int(raw_max) if raw_max else AUTO_MAX_SPLITS
    if not 1 <= max_splits <= MAX_SPLITS:
        raise ValueError(f"SPARK_ERGO_FLASH_PREFILL_MAX_SPLITS={raw_max!r} must be 1..{MAX_SPLITS}")
    out = {"p_mode": p_mode, "stages": stages, "splits": parse_splits(env.get("SPARK_ERGO_FLASH_PREFILL_SPLITS", "auto")),
           "min_tokens": int(env.get("SPARK_ERGO_FLASH_PREFILL_MIN_TOKENS", str(plc.MIN_TOKENS)))}
    if raw_max:
        out["max_splits"] = max_splits
    return out


# ---- device launch -------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def cta_slots(device_index: int, stages: int, p_mode: str) -> int:
    """Resident CTAs on the whole GPU (occupancy x SMs)."""
    import torch

    per_sm = _lib(str(lib_path())).spark_ergo_flash_prefill_fp8_sm121_occupancy(stages, P_MODES[p_mode])
    if per_sm < 1:
        raise RuntimeError(f"flash_prefill_fp8_sm121: occupancy query failed ({per_sm})")
    return per_sm * torch.cuda.get_device_properties(device_index).multi_processor_count


_UNIT: dict[str, Any] = {}
_SCRATCH: dict[str, tuple[Any, Any, Any]] = {}


def _get_scratch(device: Any, n_o: int, n_l: int, n_c: int) -> tuple[Any, Any, Any]:
    """Grow-only per-device split-KV scratch reused across layers to avoid per-layer 67-135 MiB UMA churn."""
    import torch

    key = str(device)
    entry = _SCRATCH.get(key)
    if entry is None or entry[0].numel() < n_o or entry[1].numel() < n_l or entry[2].numel() < n_c:
        need_flush = entry is not None and not torch.cuda.is_current_stream_capturing()
        _SCRATCH.pop(key, None)
        entry = None
        if need_flush:
            torch.cuda.empty_cache()
        part_o = torch.empty(max(n_o, 1), dtype=torch.float32, device=device)
        part_lse = torch.empty(max(n_l, 1), dtype=torch.float32, device=device)
        counters = torch.empty(max(n_c, 1), dtype=torch.int32, device=device)
        _SCRATCH[key] = (part_o, part_lse, counters)
    part_o, part_lse, counters = _SCRATCH[key]
    c = counters[:n_c]
    c.zero_()
    return part_o[:n_o], part_lse[:n_l], c


def clear_flash_prefill_scratch() -> None:
    """Release persistent split-KV scratch buffers (called on post-profile_run flush)."""
    _SCRATCH.clear()


def _scale(x: Any, device: Any) -> Any:
    """Device FP32 scalar for a q / k / v scale given as a tensor, a float, or None (= 1)."""
    import torch

    if x is None:
        key = str(device)
        if key not in _UNIT:
            _UNIT[key] = torch.ones(1, dtype=torch.float32, device=device)
        return _UNIT[key]
    if isinstance(x, torch.Tensor):
        if (
            x.dtype != torch.float32
            or x.device != device
            or (x.numel() != 1 and any(s != 0 for s in x.stride()))
        ):
            raise ValueError("flash_prefill_fp8_sm121 needs per-tensor FP32 scales on the q device")
        return x
    return torch.full((1,), float(x), dtype=torch.float32, device=device)


def flash_prefill_attention(q: Any, key_cache: Any, value_cache: Any, out: Any, block_table: Any, seq_lens: Any,
                            query_start_loc: Any, *, softmax_scale: float, sliding_window: int = 0, q_scale: Any = None,
                            k_scale: Any = None, v_scale: Any = None, splits: int = 1, stages: int = 2,
                            p_mode: str = "fp8") -> Any:
    """out[t, h] = softmax(q[t, h] K^T * scale) V over the causal (optionally windowed) prefix of t's sequence.

    q [tokens, kv_heads * 8, 128] FP8 E4M3 (BF16 / FP16 are cast with unit scale, as triton_attn_sm121 does);
    key / value_cache [blocks, block_size, kv_heads, 128] E4M3 (or uint8 views); out BF16 like q; block_table int32
    [num_seqs, max_blocks]; seq_lens int32 [num_seqs] (cached + new keys); query_start_loc int32 [num_seqs + 1].
    sliding_window: 0 = global, else vLLM's SLIDING_WINDOW (keep pos - key < window). No host sync."""
    import torch

    fp8 = torch.float8_e4m3fn
    if q.dtype in (torch.bfloat16, torch.float16):
        q, q_scale = q.to(fp8), None
    kv_heads = int(key_cache.shape[2])
    if not (
        q.dtype == fp8 and q.dim() == 3 and q.shape[2] == HEAD_DIM and q.shape[1] == kv_heads * GQA
        and key_cache.dim() == 4 and key_cache.shape[3] == HEAD_DIM and tuple(value_cache.shape) == tuple(key_cache.shape)
        and key_cache.dtype in (fp8, torch.uint8) and value_cache.dtype == key_cache.dtype
        and out.dtype == torch.bfloat16 and tuple(out.shape) == tuple(q.shape)
        and q.stride(2) == 1 and out.stride(2) == 1 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
        and block_table.dtype == seq_lens.dtype == query_start_loc.dtype == torch.int32
        and block_table.dim() == 2 and block_table.stride(1) == 1
        and seq_lens.is_contiguous() and query_start_loc.is_contiguous()
        and query_start_loc.shape[0] == seq_lens.shape[0] + 1
        and all(x.device == q.device for x in (key_cache, value_cache, out, block_table, seq_lens, query_start_loc))
        and p_mode in P_MODES and stages in (2, 3) and 1 <= splits <= MAX_SPLITS
    ):
        raise ValueError("flash_prefill_fp8_sm121: unsupported operands (GQA 8, head_dim 128, FP8 Q/KV, BF16 out, "
                         "int32 metadata, contiguous last dims)")
    total_q, num_seqs = int(q.shape[0]), int(seq_lens.shape[0])
    if total_q == 0:
        return out
    block_size = int(key_cache.shape[1])
    dev = q.device
    qs, ks, vs = _scale(q_scale, dev), _scale(k_scale, dev), _scale(v_scale, dev)
    part_o = part_lse = counters = None
    if splits > 1:
        n_o, n_l, n_c = scratch_sizes(total_q, num_seqs, kv_heads, splits)
        part_o, part_lse, counters = _get_scratch(dev, n_o, n_l, n_c)

    def ptr(x: Any) -> int | None:
        return None if x is None else x.data_ptr()

    with torch.cuda.device(dev):
        err = _lib(str(lib_path())).spark_ergo_flash_prefill_fp8_sm121(
            ptr(q), ptr(key_cache), ptr(value_cache), ptr(out), ptr(part_o), ptr(part_lse), ptr(counters),
            ptr(block_table), ptr(seq_lens), ptr(query_start_loc), ptr(qs), ptr(ks), ptr(vs), float(softmax_scale),
            q.stride(0), q.stride(1), out.stride(0), out.stride(1), *key_cache.stride()[:3], *value_cache.stride()[:3],
            block_table.stride(0), num_seqs, total_q, kv_heads, block_size, int(sliding_window), int(splits),
            int(stages), P_MODES[p_mode], torch.cuda.current_stream(dev).cuda_stream,
        )
    if err is not None:
        raise RuntimeError(f"flash_prefill_fp8_sm121 launch failed: {err.decode()}")
    return out


# ---- vLLM drop-in: stands in for tua.kernel_unified_attention ------------------------------------------------------


class FlashPrefillProxy:
    """Routes 2D causal FP8 prefill launches of `kernel_unified_attention` (>= min_tokens query rows, GQA 8, D 128,
    no sinks / softcap / alibi / ...) to the CUDA kernel; every other launch goes to the wrapped kernel unchanged (which
    may itself be a `prefill_long_ctx.PrefillAttnProxy`). Grid and Triton meta-params are ignored on the CUDA path."""

    def __init__(self, tua: Any, *, min_tokens: int = plc.MIN_TOKENS, splits: int | None = None, stages: int = 2,
                 p_mode: str = "fp8", max_splits: int = AUTO_MAX_SPLITS,
                 ctx_fn: Callable[[int], int | None] | None = None,
                 run: Callable[..., Any] | None = None, slots_fn: Callable[[Any], int] | None = None) -> None:
        self.orig = tua.kernel_unified_attention
        self.fp8_mode = getattr(getattr(tua, "KVQuantMode", None), "FP8_PER_TENSOR", None)
        self.min_tokens, self.splits, self.stages, self.p_mode = min_tokens, splits, stages, p_mode
        self.max_splits = max_splits
        self.ctx_fn = ctx_fn or plc._host_ctx
        self.run = run or flash_prefill_attention
        self.slots_fn = slots_fn or (lambda dev: cta_slots(dev.index or 0, self.stages, self.p_mode))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["orig"], name)

    def __getitem__(self, grid: tuple) -> Callable[..., Any]:
        def launch(*args: Any, **kw: Any) -> Any:
            if args or not self.eligible(kw):
                return self.orig[grid](*args, **kw)
            return self._launch(kw)

        return launch

    def eligible(self, kw: dict) -> bool:
        q, k, out = kw.get("query_ptr"), kw.get("key_cache_ptr"), kw.get("output_ptr")
        if q is None or k is None or out is None or any(kw.get(f, False) for f in _OFF_FLAGS):
            return False
        if not kw.get("USE_CAUSAL", False) or kw.get("CHUNK_LOOKBACK", -1) not in (-1, None):
            return False
        if kw.get("k_scale_cache_ptr") is not None or kw.get("v_scale_cache_ptr") is not None:
            return False
        if self.fp8_mode is not None and kw.get("KV_QUANT_MODE") != self.fp8_mode:
            return False
        bs = int(kw.get("BLOCK_SIZE", 0))
        if (int(kw.get("HEAD_SIZE", 0)) != HEAD_DIM or int(kw.get("num_queries_per_kv", 0)) != GQA
                or bs < 1 or bs & (bs - 1) or int(q.shape[0]) < self.min_tokens):
            return False
        import torch

        return (q.dtype == torch.float8_e4m3fn and out.dtype == torch.bfloat16
                and k.dtype in (torch.float8_e4m3fn, torch.uint8))

    def pick_splits(self, rows: int, window: int, kv_heads: int, device: Any) -> int:
        if window > 0:
            return 1
        if self.splits is not None:
            return self.splits
        ctx = self.ctx_fn(rows)
        if ctx is None or ctx < plc.SPLITKV_MIN_CTX:
            return 1
        return plan_splits(rows, ctx, 0, kv_heads, self.slots_fn(device), max_splits=self.max_splits)

    def _launch(self, kw: dict) -> Any:
        q, k = kw["query_ptr"], kw["key_cache_ptr"]
        window = int(kw.get("SLIDING_WINDOW", 0) or 0)
        splits = self.pick_splits(int(q.shape[0]), window, int(k.shape[2]), q.device)
        return self.run(
            q, k, kw["value_cache_ptr"], kw["output_ptr"], kw["block_tables_ptr"], kw["seq_lens_ptr"],
            kw["query_start_len_ptr"], softmax_scale=float(kw["scale"]), sliding_window=window,
            q_scale=kw.get("q_scale"), k_scale=kw.get("k_scale"), v_scale=kw.get("v_scale"), splits=splits,
            stages=self.stages, p_mode=self.p_mode,
        )


def install_flash_prefill(tua: Any = None, **proxy_kw: Any) -> bool:
    """Put a FlashPrefillProxy in front of whatever `tua.kernel_unified_attention` is now (install last)."""
    if tua is None:
        from vllm.v1.attention.ops import triton_unified_attention as tua
    if isinstance(tua.kernel_unified_attention, FlashPrefillProxy):
        return False
    tua.kernel_unified_attention = FlashPrefillProxy(tua, **proxy_kw)
    return True


def install_from_env(env: Any = None, tua: Any = None) -> bool:
    env = os.environ if env is None else env
    if env.get("SPARK_ERGO_FLASH_PREFILL_FP8", "0") != "1":
        return False
    done = install_flash_prefill(tua, **config_from_env(env))
    print(f"[spark-ergo] flash_prefill_fp8_sm121 installed={done} {config_from_env(env)}", flush=True)
    return done

