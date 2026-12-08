"""Long-context (38K-100K) prefill attention scheduling for TP4 Ergo on GB10 (sm_121a), plus three opt-in layer-0 /
aux-layer cleanups. Stdlib at import (torch / triton / vllm only inside functions), so the models run and test anywhere.

Models, calibrated on W4 (`experiments/2026-12-08-m19-prefill-max/w4-bench.jsonl`, one GB10, FP8 Q + FP8 paged KV,
16 query / 2 KV heads per rank):
  global_attn_ms(T, ctx)        one global layer on one rank: K_ATTN_MS * T * (ctx + T / 2); at ctx >= 16K within 7% of
                                W4's BLOCK_M 64 / TILE 64 config, up to 12% above the per-point best (T=8192, ctx=16K)
  prompt_global_attn_ms(N)      the 16 global layers over an N-token prompt run as 8192-token vLLM chunks
  attn_ctas / plan_waves        2D `kernel_unified_attention` CTAs (2 KV heads x T / 8 q-blocks) and waves of 96 CTA slots
  causal_tiles / makespan       per-CTA KV tile counts and greedy in-order dispatch: forward vs reversed q-block order

Runtime, each opt-in (`install_prefill_cleanups(model)` reads the env once after the weights are loaded):
  SPARK_ERGO_SM121_ATTN_PREFILL_MODE=reverse,tile,splitkv2|splitkv4
      reverse   longest-KV q-blocks first (a copy of vLLM's kernel with q_block = last - program_id(0); bit-exact)
      tile      per-(window, T, ctx) BLOCK_M / TILE / warps / stages = the W4-measured winner nearest the shape
      splitkvN  global layers with ctx >= 16K run the 3D split-KV kernel with N segments + `reduce_segments`
  SPARK_ERGO_EMBED_BF16_EXACT=1    FP32 vocab embedding -> BF16 storage when every weight is BF16-representable:
                                   bit-identical output, half the embedding AllReduce, -1 GiB/rank
  SPARK_ERGO_LAYER0_WIRE_AR=1      layer 0's RowParallel AllReduces (wo, dense down) in the SPARK_ERGO_WO_AR_WIRE format
  SPARK_ERGO_FUSED_RESIDUAL_NORM_ALL=1   upstream `residual_norm` -> `fused_residual_norm_fp8` at every eager call site
                                   with >= 256 rows and no shared term (layer 0 and the non-deferred aux / last layers)
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import heapq
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable

GB10_SMS = 48
# W4 at ctx=76K: T=2048 runs 7% slower per FLOP than T=4096. 96 slots predicts 8% (6 vs 5.35 waves, 11 vs 10.69);
# 48 or 144 slots predict ~0%. So 2 CTAs/SM for BLOCK_M=64, TILE 64/128, 4 warps, 2 stages.
CTAS_PER_SM = 2
CTA_SLOTS = GB10_SMS * CTAS_PER_SM
BLOCK_Q = 8  # BLOCK_M 64 / GQA 8
KV_HEADS = 2  # 8 KV heads / TP4
GLOBAL_LAYERS = 16
VLLM_CHUNK = 8192
K_ATTN_MS = 36797.43e-3 / (4096 * (76000 + 4096 / 2))  # W4 global, T=4096, ctx=76000, current config
SPLITKV_MIN_CTX = 16384
MIN_TOKENS = 256
_REV_OLD = "q_block_global_idx = tl.program_id(0)"
_REV_NEW = "q_block_global_idx = tl.num_programs(0) - 1 - tl.program_id(0)"

# W4 median us per (window, T, ctx) for the configs that win anywhere: (BLOCK_M, TILE, warps, stages) -> us.
_CFG_GLOBAL = ((64, 64, 4, 2), (64, 128, 4, 2), (128, 64, 4, 2))
_CFG_LOCAL = ((64, 64, 4, 2), (128, 64, 4, 2), (64, 64, 4, 3))
W4_US: dict[tuple[int, int, int], dict[tuple[int, int, int, int], float]] = {
    **{(0, t, c): dict(zip(_CFG_GLOBAL, us)) for (t, c), us in {
        (2048, 0): (305.32, 304.78, 306.05), (2048, 16384): (4365.07, 3991.79, 3999.02),
        (2048, 38000): (9210.08, 9353.82, 10020.27), (2048, 76000): (19465.72, 18535.71, 20787.78),
        (4096, 0): (996.53, 988.75, 1011.71), (4096, 16384): (8439.71, 8160.96, 8228.11),
        (4096, 38000): (18095.0, 17555.11, 18407.32), (4096, 76000): (36797.43, 37367.16, 41371.44),
        (8192, 0): (3824.2, 3661.44, 3663.56), (8192, 16384): (18115.69, 17938.4, 17233.71),
        (8192, 38000): (37774.67, 36699.88, 36615.89), (8192, 76000): (72785.84, 73991.87, 76520.43),
    }.items()},
    **{(512, t, c): dict(zip(_CFG_LOCAL, us)) for (t, c), us in {
        (2048, 0): (188.17, 178.9, 186.78), (2048, 16384): (207.07, 191.32, 204.12),
        (4096, 0): (323.19, 312.52, 317.02), (4096, 16384): (424.48, 362.54, 338.63),
        (8192, 0): (640.49, 551.94, 650.05), (8192, 16384): (660.36, 644.58, 647.47),
    }.items()},
}


# ---- models ------------------------------------------------------------------------------------------------------


def global_attn_ms(num_tokens: int, ctx: int) -> float:
    """One causal global-attention layer on one TP4 rank: T query rows over ctx cached + T new keys."""
    return K_ATTN_MS * num_tokens * (ctx + num_tokens / 2)


def prompt_global_attn_ms(prompt_tokens: int, chunk: int = VLLM_CHUNK, layers: int = GLOBAL_LAYERS) -> float:
    """All global layers over a prompt prefilled in `chunk`-token steps (FLOP-time, before any overlap)."""
    return sum(global_attn_ms(min(chunk, prompt_tokens - s), s) for s in range(0, prompt_tokens, chunk)) * layers


def attn_ctas(num_tokens: int, block_q: int = BLOCK_Q, kv_heads: int = KV_HEADS) -> int:
    """CTAs that do work in one single-request 2D launch (the `+ num_seqs` padding q-block exits at once)."""
    return kv_heads * -(-num_tokens // block_q)


def plan_waves(chunks: Iterable[int], slots: int = CTA_SLOTS) -> int:
    """Full-GPU waves for a sequence of micro-chunk attention launches; at ctx >> T every wave costs the same."""
    return sum(-(-attn_ctas(c) // slots) for c in chunks)


def causal_tiles(num_tokens: int, ctx: int, tile: int = 64, block_q: int = BLOCK_Q) -> list[int]:
    """KV tiles per q-block in launch order (vLLM: q_block = program_id(0)), one KV head; prefix = ctx + (qb + 1) * BQ."""
    return [-(-(ctx + (qb + 1) * block_q) // tile) for qb in range(-(-num_tokens // block_q))]


def makespan(work: Iterable[float], slots: int = CTA_SLOTS, overhead: float = 1.0) -> float:
    """Greedy in-order dispatch (each CTA to the first free slot, as the block scheduler does): finish time."""
    free = [0.0] * slots
    for w in work:
        heapq.heapreplace(free, free[0] + w + overhead)
    return max(free)


def reverse_gain(num_tokens: int, ctx: int, tile: int = 64, slots: int = CTA_SLOTS) -> float:
    """Fractional makespan saved by reversed q-block order for grid (q_blocks, 2 KV heads), x fastest."""
    fwd = causal_tiles(num_tokens, ctx, tile)
    rev = fwd[::-1]
    return 1.0 - makespan(rev * KV_HEADS, slots) / makespan(fwd * KV_HEADS, slots)


def best_attn_config(window: int, num_tokens: int, ctx: int) -> tuple[int, int, int, int] | None:
    """W4-measured fastest (BLOCK_M, TILE, warps, stages) at the nearest measured (T in log2, ctx) point; None for
    windows W4 did not measure (e.g. the DSpark draft's 32K window)."""
    points = [(t, c) for (w, t, c) in W4_US if w == window]
    if not points:
        return None
    t, c = min(points, key=lambda p: (abs(math.log2(p[0] / max(1, num_tokens))), abs(p[1] - ctx)))
    timing = W4_US[(window, t, c)]
    return min(timing, key=timing.get)


# ---- runtime: prefill attention schedule ---------------------------------------------------------------------------


def parse_modes(raw: str) -> frozenset[str]:
    modes = frozenset(m.strip().lower() for m in raw.split(",") if m.strip())
    bad = modes - {"reverse", "tile", "splitkv2", "splitkv4"}
    if bad or len([m for m in modes if m.startswith("splitkv")]) > 1:
        raise ValueError(f"SPARK_ERGO_SM121_ATTN_PREFILL_MODE={raw!r}: use reverse, tile, one of splitkv2/splitkv4")
    return modes


def reverse_source(src: str) -> str:
    """vLLM's triton_unified_attention source with every q-block index read from the far end of grid dim 0.

    Any bijection of program_id(0) leaves each CTA's work and output unchanged (2D CTAs are independent; 3D segments
    write their own scratch rows), so the kernel stays bit-exact; only the dispatch order changes."""
    if _REV_OLD not in src:
        raise ValueError(f"{_REV_OLD!r} not found: vLLM's kernel changed, reverse scheduling unavailable")
    return src.replace(_REV_OLD, _REV_NEW)


@functools.lru_cache(maxsize=None)
def _reversed_tua() -> Any:
    """Import a copy of vLLM's triton_unified_attention with `reverse_source` applied (from a real file, which Triton's
    JIT needs to read the kernel source back)."""
    import importlib.util
    import inspect

    from vllm.v1.attention.ops import triton_unified_attention as tua

    src = reverse_source(inspect.getsource(tua))
    path = Path(tempfile.gettempdir()) / f"spark_ergo_tua_rev_{hashlib.sha1(src.encode()).hexdigest()[:12]}.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(src, encoding="utf-8")
        tmp.replace(path)
    spec = importlib.util.spec_from_file_location("vllm.v1.attention.ops._spark_ergo_tua_rev", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "vllm.v1.attention.ops"
    spec.loader.exec_module(mod)
    return mod


def _host_ctx(num_tokens: int) -> int | None:
    """Cached-context length of a single-request prefill from vLLM's forward context (host ints only), else None."""
    try:
        from vllm.forward_context import get_forward_context

        meta = get_forward_context().attn_metadata
    except Exception:
        return None
    for m in meta.values() if isinstance(meta, dict) else [meta]:
        seq_lens, max_seq = getattr(m, "seq_lens", None), getattr(m, "max_seq_len", None)
        if (
            getattr(m, "num_actual_tokens", None) == num_tokens
            and type(max_seq) is int
            and getattr(seq_lens, "shape", (0,))[0] == 1
        ):
            return max_seq - num_tokens
    return None


def _split_kv_launch(kernel: Any, reduce: Any, grid: tuple, kw: dict, segments: int) -> Any:
    """2D prefill launch rerun as vLLM's 3D split-KV kernel (`segments` KV ranges per q-block) + `reduce_segments`."""
    import torch

    q, out = kw["query_ptr"], kw["output_ptr"]
    rows, heads = int(q.shape[0]), int(kw["num_query_heads"])
    so = torch.empty((rows, heads, segments, kw["HEAD_SIZE_PADDED"]), dtype=torch.float32, device=q.device)
    sm = torch.empty((rows, heads, segments), dtype=torch.float32, device=q.device)
    se = torch.empty_like(sm)
    kernel[(grid[0], grid[1], segments)](
        **dict(kw, segm_output_ptr=so, segm_max_ptr=sm, segm_expsum_ptr=se, IS_3D=True, NUM_SEGMENTS_PER_SEQ=segments)
    )
    return reduce[(rows, heads)](
        output_ptr=out, segm_output_ptr=so, segm_max_ptr=sm, segm_expsum_ptr=se, seq_lens_ptr=kw["seq_lens_ptr"],
        num_seqs=kw["num_seqs"], num_query_heads=heads, out_scale_inv=1.0, output_stride_0=kw["output_stride_0"],
        output_stride_1=kw["output_stride_1"], block_table_stride=kw["block_table_stride"],
        TILE_SIZE=kw["TILE_SIZE"], HEAD_SIZE=kw["HEAD_SIZE"], HEAD_SIZE_PADDED=kw["HEAD_SIZE_PADDED"],
        query_start_len_ptr=kw["query_start_len_ptr"], BLOCK_Q=kw["BLOCK_Q"], NUM_SEGMENTS_PER_SEQ=segments,
        WINDOW_SEGMENTS=False, SLIDING_WINDOW=0, USE_FP8=False,
    )


class PrefillAttnProxy:
    """Stands in for `tua.kernel_unified_attention`. 2D launches with >= `min_tokens` query rows and BLOCK_M >= 64 (the
    triton_attn_sm121 prefill path) get the configured modes; every other launch (decode, verify, 3D, stock vLLM's
    BLOCK_M=16, positional args) goes to the original kernel untouched."""

    def __init__(self, tua: Any, modes: Iterable[str], *, rev: Any = None, ctx_fn: Callable[[int], int | None] | None = None,
                 min_tokens: int = MIN_TOKENS, splitkv_min_ctx: int = SPLITKV_MIN_CTX) -> None:
        self.orig = tua.kernel_unified_attention
        self.reduce = tua.reduce_segments
        self.modes = frozenset(modes)
        self.rev = (rev or _reversed_tua().kernel_unified_attention) if "reverse" in self.modes else None
        self.segments = next((int(m[7:]) for m in self.modes if m.startswith("splitkv")), 0)
        self.ctx_fn = ctx_fn or _host_ctx
        self.min_tokens, self.splitkv_min_ctx = min_tokens, splitkv_min_ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["orig"], name)

    def __getitem__(self, grid: tuple) -> Callable[..., Any]:
        def launch(*args: Any, **kw: Any) -> Any:
            q = kw.get("query_ptr")
            if args or kw.get("IS_3D") or kw.get("BLOCK_M", 0) <= 16 or q is None or q.shape[0] < self.min_tokens:
                return self.orig[grid](*args, **kw)
            return self._launch(grid, kw)

        return launch

    def _launch(self, grid: tuple, kw: dict) -> Any:
        rows, window = int(kw["query_ptr"].shape[0]), int(kw.get("SLIDING_WINDOW", 0))
        ctx = self.ctx_fn(rows) if ("tile" in self.modes or self.segments) else None
        cfg = best_attn_config(window, rows, ctx) if "tile" in self.modes and ctx is not None else None
        if cfg is not None:
            block_m, tile, warps, stages = cfg
            block_q = block_m // int(kw["num_queries_per_kv"])
            kw = dict(kw, BLOCK_M=block_m, BLOCK_Q=block_q, TILE_SIZE=tile, num_warps=warps, num_stages=stages)
            grid = (rows // block_q + int(kw["num_seqs"]), grid[1])
        kernel = self.rev or self.orig
        if self.segments and window == 0 and ctx is not None and ctx >= self.splitkv_min_ctx:
            return _split_kv_launch(kernel, self.reduce, grid, kw, self.segments)
        return kernel[grid](**kw)


@contextlib.contextmanager
def attn_prefill_mode(tua: Any, modes: Iterable[str], **proxy_kw: Any):
    """Temporarily route `tua.kernel_unified_attention` through a `PrefillAttnProxy` (benchmarks, tests)."""
    orig = tua.kernel_unified_attention
    tua.kernel_unified_attention = PrefillAttnProxy(tua, modes, **proxy_kw)
    try:
        yield tua.kernel_unified_attention
    finally:
        tua.kernel_unified_attention = orig


def install_attn_prefill_mode(modes: Iterable[str], tua: Any = None) -> bool:
    if tua is None:
        from vllm.v1.attention.ops import triton_unified_attention as tua
    if isinstance(tua.kernel_unified_attention, PrefillAttnProxy):
        return False
    tua.kernel_unified_attention = PrefillAttnProxy(tua, modes)
    return True


# ---- runtime: layer-0 / aux-layer cleanups ---------------------------------------------------------------------------


def bf16_exact(weight: Any, rows: int = 2048) -> bool:
    """True when every element survives FP32 -> BF16 -> FP32 unchanged (checked in row blocks to bound the temporaries)."""
    import torch

    for s in range(0, weight.shape[0], rows):
        blk = weight[s : s + rows]
        if not torch.equal(blk.to(torch.bfloat16).to(blk.dtype), blk):
            return False
    return True


def install_bf16_exact_embedding(module: Any) -> bool:
    """Store a TP vocab embedding's FP32 shard as BF16 and upcast its output back to FP32, when that is bit-exact.

    Each output element of the masked TP lookup + AllReduce has one nonzero term (the owning rank's row) and three
    zeros, so the BF16 sum equals the value exactly and the upcast reproduces the FP32 path bit for bit. The
    AllReduce payload halves and the shard shrinks from 2 GiB to 1 GiB per rank (262144 / 4 x 8192)."""
    import torch

    weight = getattr(module, "weight", None)
    if weight is None or weight.dtype != torch.float32 or getattr(module, "_spark_ergo_bf16_exact", False):
        return False
    if not bf16_exact(weight.data):
        return False
    weight.data = weight.data.to(torch.bfloat16)
    orig_forward = module.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        return orig_forward(*args, **kwargs).to(torch.float32)

    module.forward = forward
    module._spark_ergo_bf16_exact = True
    if weight.is_cuda:
        torch.cuda.empty_cache()
    return True


def _wire_allreduce_linear(layer: Any, x: Any) -> Any:
    """RowParallelLinear forward (no bias) with its AllReduce in the SPARK_ERGO_WO_AR_WIRE format, synchronous on main.

    A fresh output buffer, not the shared "allreduce_chunks" workspace: the caller may hold the result while the next
    RowParallel GEMM runs. Main waits on the comm event, so the comm stream is done with the buffer before main reuses it."""
    import torch

    from spark_ergo.vllm_plugin.grouped_prefill import linear_apply_into
    from spark_ergo.vllm_plugin.prefill_comm_v2 import tp4_allreduce_rows_async_v2

    rows = int(x.shape[0])
    ws = torch.empty((rows, int(layer.output_size)), dtype=x.dtype, device=x.device)
    ws = linear_apply_into(layer, x, rows, 0, ws)
    torch.cuda.current_stream(x.device).wait_event(tp4_allreduce_rows_async_v2(ws, 0, rows))
    return ws


def install_layer0_wire_allreduce(model: Any, min_tokens: int = 1024) -> int:
    """Route layer 0's reduce_results RowParallelLinears (attention wo + dense FFN down; layer 0 is the only dense block
    and Stage B/C never wraps it) through the compressed-wire AllReduce for eager prefill rows >= `min_tokens`.
    Lossy like SPARK_ERGO_WO_AR_WIRE on the MoE layers: needs the KL gate. Returns the number of layers wrapped."""
    import torch

    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import RowParallelLinear

    from spark_ergo.vllm_plugin.prefill_comm_v2 import wire_from_env

    layers = list(getattr(model, "layers", ()))
    if not layers or wire_from_env("SPARK_ERGO_WO_AR_WIRE") is None or get_tensor_model_parallel_world_size() != 4:
        return 0
    count = 0
    for mod in layers[0].modules():
        if (
            not isinstance(mod, RowParallelLinear)
            or mod.bias is not None
            or not getattr(mod, "reduce_results", False)
            or not getattr(mod, "input_is_parallel", False)
            or int(getattr(mod, "output_size", 0)) % 1024
        ):
            continue
        orig = mod.forward

        def forward(x: Any, _mod: Any = mod, _orig: Any = orig) -> Any:
            if not (
                x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] >= min_tokens
                and not torch.cuda.is_current_stream_capturing()
            ):
                return _orig(x)
            out = _wire_allreduce_linear(_mod, x)
            return (out, None) if getattr(_mod, "return_bias", True) else out

        mod.forward = forward
        count += 1
    return count


def install_fused_residual_norm_all(module: Any = None) -> bool:
    """Patch upstream `residual_norm` itself, so every caller (layer 0's two norms, the non-deferred post-FFN norm of
    the layers ahead of an aux layer or the last layer, the Stage B fallback) gets `fused_residual_norm_fp8` on eager
    BF16-branch / FP32-residual rows >= 256 without a shared term, exactly as `_residual_norm_rows` already does on the
    deferred paths. Anything else, or a kernel that rejects the shape, keeps the upstream kernel."""
    if module is None:
        import vllm.models.ergo.model as module
    orig = module.residual_norm
    if getattr(orig, "_spark_ergo_fused_all", False):
        return False

    def residual_norm(branch: Any, residual: Any, post_weight: Any, branch_coef: Any, residual_coef: Any,
                      next_weight: Any, eps: float, *rest: Any, **kw: Any) -> Any:
        args = (branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps)
        if rest or any(v is not None for v in kw.values()) or not getattr(branch, "is_cuda", False):
            return orig(*args, *rest, **kw)
        import torch

        if not (
            branch.dtype == torch.bfloat16 and residual.dtype == torch.float32 and branch.dim() == 2
            and tuple(branch.shape) == tuple(residual.shape) and branch.shape[0] >= MIN_TOKENS
            and branch.is_contiguous() and residual.is_contiguous() and not torch.cuda.is_current_stream_capturing()
        ):
            return orig(*args, **kw)
        from spark_ergo.vllm_plugin.prefill_fast_ops import fused_residual_norm_fp8

        want_fp8 = os.environ.get("SPARK_ERGO_FUSED_NORM_QUANT_CHAIN", "0") == "1"
        try:
            new_residual, next_bf16, q_fp8, s_fp8 = fused_residual_norm_fp8(*args, want_bf16=True, want_fp8=want_fp8)
        except ValueError:
            return orig(*args, **kw)
        if want_fp8 and q_fp8 is not None:
            from spark_ergo.vllm_plugin.ergo_exl3_quant import register_prequant_fp8

            register_prequant_fp8(next_bf16, q_fp8, s_fp8)
        return new_residual, next_bf16

    residual_norm._spark_ergo_fused_all = True  # type: ignore[attr-defined]
    module.residual_norm = residual_norm
    return True


def install_prefill_cleanups(model: Any, env: Any = None) -> dict[str, Any]:
    """One integration point, called once after load_weights: installs whatever the env asks for, returns what it did."""
    env = os.environ if env is None else env
    done: dict[str, Any] = {}
    modes = parse_modes(env.get("SPARK_ERGO_SM121_ATTN_PREFILL_MODE", ""))
    if modes:
        done["attn_prefill_mode"] = (sorted(modes), install_attn_prefill_mode(modes))
    inner = getattr(model, "model", model)
    if env.get("SPARK_ERGO_EMBED_BF16_EXACT", "0") == "1":
        done["embed_bf16_exact"] = install_bf16_exact_embedding(getattr(inner, "embed_tokens", None))
    if env.get("SPARK_ERGO_LAYER0_WIRE_AR", "0") == "1":
        done["layer0_wire_ar"] = install_layer0_wire_allreduce(inner)
    if env.get("SPARK_ERGO_FUSED_RESIDUAL_NORM_ALL", "0") == "1" and env.get("SPARK_ERGO_FUSED_RESIDUAL_NORM") == "1":
        done["fused_residual_norm_all"] = install_fused_residual_norm_all()
    if done:
        print(f"[spark-ergo] prefill_long_ctx: {done}", flush=True)
    return done
