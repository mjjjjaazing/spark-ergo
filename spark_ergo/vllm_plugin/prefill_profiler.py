"""Opt-in one-shot prefill trace on every TP rank, headless ranks included.

Set SPARK_ERGO_PREFILL_TRACE=<dir> to write gzipped Chrome traces of selected large prefill
forwards to `<dir>/r{rank}_step{step}_T{tokens}.json.gz`. Unset, nothing is imported or patched.
A traced step runs one torch.cuda.synchronize() at its end and none per layer, so side-stream
overlap is measured as it really runs. Summarize traces with scripts/parse_prefill_trace.py.

Env:
  SPARK_ERGO_PREFILL_TRACE             output directory; enables the profiler
  SPARK_ERGO_PREFILL_TRACE_STEPS       1-based indices among qualifying forwards (default "1,2,12")
  SPARK_ERGO_PREFILL_TRACE_MIN_TOKENS  a forward qualifies when it has >= this many tokens and is
                                       not being graph-captured (default 4096)

Every rank sees the same forward sequence, so step N is the same chunk on all ranks. vLLM's
startup profile_run is a non-captured max-size forward, so it counts as qualifying step 1.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Mapping
from typing import Any

_ACTIVE = False  # True only inside a traced forward; tag wrappers are pass-through otherwise.


def parse_steps(spec: str) -> frozenset[int]:
    steps = frozenset(int(s) for s in spec.split(",") if s.strip())
    if not steps or min(steps) < 1:
        raise ValueError(f"SPARK_ERGO_PREFILL_TRACE_STEPS needs 1-based step indices, got {spec!r}")
    return steps


def trace_config(env: Mapping[str, str] = os.environ) -> tuple[str, frozenset[int], int] | None:
    """Return (out_dir, steps, min_tokens), or None when tracing is off."""
    out_dir = env.get("SPARK_ERGO_PREFILL_TRACE", "").strip()
    if not out_dir:
        return None
    steps = parse_steps(env.get("SPARK_ERGO_PREFILL_TRACE_STEPS", "1,2,12"))
    return out_dir, steps, int(env.get("SPARK_ERGO_PREFILL_TRACE_MIN_TOKENS", "4096"))


def _tagged(fn: Callable[..., Any], tag: str) -> Callable[..., Any]:
    from torch.autograd.profiler import record_function

    @functools.wraps(fn)
    def call(*args: Any, **kwargs: Any) -> Any:
        if not _ACTIVE:
            return fn(*args, **kwargs)
        with record_function(tag):
            return fn(*args, **kwargs)

    return call


def _module_tag(name: str, module: Any) -> str | None:
    cls = type(module).__name__
    if cls == "ErgoExl3TPMoEFeedForward":
        return "moe"
    if cls == "QKVParallelLinear":
        return "dense.wqkv"
    if cls in ("RowParallelLinear", "ColumnParallelLinear"):
        if "shared" in name:
            return "dense.shared"
        return "dense.wo" if cls == "RowParallelLinear" else None
    if cls == "Attention":
        return "attn.local" if getattr(module, "sliding_window", None) else "attn.global"
    if "Rotary" in cls:
        return "attn.rope_kv"
    if "Norm" in cls:
        return "norm_residual"
    return None


def _tag_modules(model: Any) -> None:
    if getattr(model, "_spark_ergo_trace_tagged", False):
        return
    for name, module in model.named_modules():
        tag = _module_tag(name, module)
        if tag is not None:
            module.forward = _tagged(module.forward, tag)
    model._spark_ergo_trace_tagged = True


def install_prefill_profiler() -> bool:
    """Patch ErgoExl3ForCausalLM.forward to trace selected prefill steps. No-op when the env is unset."""
    cfg = trace_config()
    if cfg is None:
        return False
    out_dir, steps, min_tokens = cfg
    try:
        import torch
        from vllm.distributed.parallel_state import GroupCoordinator

        from spark_ergo.vllm_plugin.ergo_exl3_model import ErgoExl3ForCausalLM
    except ImportError:
        return False
    orig = ErgoExl3ForCausalLM.forward
    if getattr(orig, "_spark_ergo_prefill_trace", False):
        return True
    for op in ("all_reduce", "all_gather", "reduce_scatter"):
        setattr(GroupCoordinator, op, _tagged(getattr(GroupCoordinator, op), f"comm.{op}"))
    count = [0]

    @functools.wraps(orig)
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        global _ACTIVE
        x = kwargs.get("input_ids", args[0] if args else None)
        if x is None:
            x = kwargs.get("inputs_embeds")
        if x is None or not x.is_cuda or x.shape[0] < min_tokens or torch.cuda.is_current_stream_capturing():
            return orig(self, *args, **kwargs)
        count[0] += 1
        step = count[0]
        if step not in steps:
            return orig(self, *args, **kwargs)
        _tag_modules(self)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities, record_shapes=False, with_stack=False) as prof:
            _ACTIVE = True
            try:
                out = orig(self, *args, **kwargs)
                torch.cuda.synchronize()  # once per traced step, never per layer
            finally:
                _ACTIVE = False
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"r{rank}_step{step}_T{int(x.shape[0])}.json.gz")
        prof.export_chrome_trace(path)
        print(f"[spark-ergo] prefill trace -> {path}", flush=True)
        return out

    forward._spark_ergo_prefill_trace = True  # type: ignore[attr-defined]
    ErgoExl3ForCausalLM.forward = forward  # type: ignore[method-assign]
    return True
