"""Opt-in c=1 decode trace on every TP rank: one torch.profiler window plus a CUDA-event ring.

Set SPARK_ERGO_DECODE_TRACE=<dir> to write `<dir>/r{rank}_trace.json` (Chrome trace of one window)
and `<dir>/r{rank}_cadence.jsonl` (host timestamps per step, GPU region times per qualifying step).
Unset or empty: nothing is imported or patched. Summarize with scripts/parse_decode_trace.py.

Env:
  SPARK_ERGO_DECODE_TRACE         output directory; enables the profiler
  SPARK_ERGO_DECODE_TRACE_START   qualifying decode step at which the profiler window opens (default 20).
                                  A step qualifies when it has 1 request and 2..16 scheduled tokens.
  SPARK_ERGO_DECODE_TRACE_STEPS   active profiled steps, schedule(wait=0, warmup=2, active=STEPS) (default 6)
  SPARK_ERGO_DECODE_TRACE_EVENTS  1 (default) records CUDA events around target forward, sample
                                  (logits + rejection), rejection sampler and propose on qualifying steps

Hooks (vLLM v2 runner, vllm.v1.worker.gpu): GPUModelRunner.execute_model opens a step and brackets the
target forward (input prep + graph replay), GPUModelRunner.sample brackets compute_logits + rejection,
RejectionSampler.__call__ brackets rejection, DFlashSpeculator.propose (inherited by DSpark) brackets
the draft. GPUModelRunner.sample_tokens closes the step. Each bracket also opens a record_function
`ergo.<region>` while the profiler runs, so the parser can split graph kernels by phase.

Nothing synchronizes inside the window. After the last active step's sample_tokens returns, one
torch.cuda.synchronize() lets CUPTI flush and makes every ring event readable; the trace and cadence
are then written atomically (tmp file + os.replace) to rank-specific paths.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

WARMUP = 2
REGIONS = ("target_forward", "sample", "rejection_sampler", "propose")


def trace_config(env: Mapping[str, str] = os.environ) -> tuple[str, int, int, bool] | None:
    """Return (out_dir, start, steps, events), or None when tracing is off."""
    out_dir = env.get("SPARK_ERGO_DECODE_TRACE", "").strip()
    if not out_dir:
        return None
    start = int(env.get("SPARK_ERGO_DECODE_TRACE_START", "20"))
    steps = int(env.get("SPARK_ERGO_DECODE_TRACE_STEPS", "6"))
    if start < 1 or steps < 1:
        raise ValueError(f"SPARK_ERGO_DECODE_TRACE_START/STEPS must be >= 1, got {start}/{steps}")
    events = env.get("SPARK_ERGO_DECODE_TRACE_EVENTS", "1").strip() != "0"
    return out_dir, start, steps, events


def qualifies(num_reqs: int, num_tokens: int) -> bool:
    """A c=1 decode step: one request verifying 1..15 drafts (2..16 tokens)."""
    return num_reqs == 1 and 2 <= num_tokens <= 16


def _atomic_write(path: str, text: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


class DecodeTracer:
    """Step bookkeeping, independent of torch so it can be tested with fakes.

    make_profiler(steps, on_trace_ready) -> object with start/step/stop/export_chrome_trace, following
    torch.profiler's schedule(wait=0, warmup=2, active=steps, repeat=1) contract.
    make_event() -> object with record() and elapsed_time(other) in ms; None disables the ring.
    """

    def __init__(
        self,
        out_dir: str,
        start: int,
        steps: int,
        *,
        rank: Callable[[], int],
        make_profiler: Callable[[int, Callable[[Any], None]], Any],
        synchronize: Callable[[], None],
        make_event: Callable[[], Any] | None = None,
        annotate: Callable[[str], Any] | None = None,
        clock: Callable[[], int] = time.perf_counter_ns,
        ring: int = 32,
        history: int = 256,
    ) -> None:
        self.out_dir, self.start, self.steps = out_dir, start, steps
        self._rank, self._make_profiler, self._sync = rank, make_profiler, synchronize
        self._make_event, self._annotate, self._clock = make_event, annotate, clock
        self._ring_size = ring
        self.ring: list[dict[str, Any]] | None = None  # allocated on the first real step (device is set)
        self.ring_meta: list[tuple[int, set[str]] | None] = [None] * ring
        self.history: deque[dict[str, Any]] = deque(maxlen=history)
        self.step = self.q = self.window_steps = 0
        self.cur: dict[str, Any] | None = None
        self.slot: int | None = None
        self.prof: Any = None
        self.trace_path: str | None = None
        self.done = False

    def begin_step(self, num_reqs: int, num_tokens: int) -> None:
        if self.cur is not None:
            self.end_step()  # previous step returned without sample_tokens
        if self.done:
            return
        self.step += 1
        ok = qualifies(num_reqs, num_tokens)
        self.q += ok
        rec: dict[str, Any] = {"step": self.step, "q": self.q if ok else None, "num_reqs": num_reqs,
                               "tokens": num_tokens, "t_exec0": self._clock()}
        if self.prof is None and ok and self.q == self.start:
            self.prof = self._make_profiler(self.steps, self._on_trace_ready)
            self.prof.start()
        if self.prof is not None:
            rec["window"] = self.window_steps
        if self._make_event is not None and self.ring is None:
            self.ring = [{f"{r}{s}": self._make_event() for r in REGIONS for s in "01"} for _ in range(self._ring_size)]
        self.slot = None
        if ok and self.ring is not None:
            self.slot = self.q % self._ring_size
            self.ring_meta[self.slot] = (self.step, set())
        self.cur = rec
        self.history.append(rec)

    def mark(self, name: str) -> None:
        if self.slot is not None:
            self.ring[self.slot][name].record()  # type: ignore[index]
            self.ring_meta[self.slot][1].add(name)  # type: ignore[index]

    def run(self, region: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self.cur is None:
            return fn(*args, **kwargs)
        self.mark(region + "0")
        ctx = self._annotate(f"ergo.{region}") if self.prof is not None and self._annotate else contextlib.nullcontext()
        with ctx:
            out = fn(*args, **kwargs)
        self.mark(region + "1")
        return out

    def stamp(self, key: str) -> None:
        if self.cur is not None:
            self.cur[key] = self._clock()

    def end_step(self) -> None:
        rec = self.cur
        if rec is None:
            return
        rec["t_samp1"] = self._clock()
        self.cur = self.slot = None
        if self.prof is None:
            return
        try:
            self.window_steps += 1
            if self.window_steps == WARMUP + self.steps:
                self._sync()  # the only sync: after the last active step, before CUPTI flush and event reads
            self.prof.step()
            if self.trace_path is not None:
                self.prof.stop()
                self.prof = None
                self._finalize()
        except Exception as exc:
            print(f"[spark-ergo] decode trace error (stopping profiler): {exc!r}", flush=True)
            try:
                if self.prof is not None:
                    self.prof.stop()
            except Exception:
                pass
            self.prof = None
            self.done = True
            self.ring = None

    def _on_trace_ready(self, prof: Any) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"r{self._rank()}_trace.json")
        tmp = f"{path}.tmp{os.getpid()}.json"  # torch picks gzip from the suffix; keep plain JSON
        prof.export_chrome_trace(tmp)
        os.replace(tmp, path)
        self.trace_path = path

    def gpu_times(self) -> dict[int, dict[str, float]]:
        """Region durations (ms) per real step still in the ring. Events must be complete."""
        out: dict[int, dict[str, float]] = {}
        if self.ring is None:
            return out
        for slot, meta in enumerate(self.ring_meta):
            if meta is None:
                continue
            step, names = meta
            ev = self.ring[slot]
            d = {f"{r}_ms": ev[r + "0"].elapsed_time(ev[r + "1"])
                 for r in REGIONS if r + "0" in names and r + "1" in names}
            end = "rejection_sampler0" if "rejection_sampler0" in names else "sample1"
            if "sample0" in names and end in names:
                d["compute_logits_ms"] = ev["sample0"].elapsed_time(ev[end])
            out[step] = d
        by_step = {meta[0]: slot for slot, meta in enumerate(self.ring_meta) if meta and "target_forward0" in meta[1]}
        for step, slot in by_step.items():
            prev = by_step.get(step - 1)
            if prev is not None:
                out[step]["gpu_cadence_ms"] = self.ring[prev]["target_forward0"].elapsed_time(
                    self.ring[slot]["target_forward0"])
        return out

    def _finalize(self) -> None:
        gpu = self.gpu_times()
        meta = {"kind": "meta", "rank": self._rank(), "start": self.start, "steps": self.steps, "warmup": WARMUP,
                "clock": "perf_counter_ns", "anchor_perf_ns": self._clock(), "anchor_unix_ns": time.time_ns(),
                "trace": os.path.basename(self.trace_path or "")}
        lines = [json.dumps(meta)]
        for rec in self.history:
            row = {"kind": "step", **rec}
            if rec["step"] in gpu:
                row["gpu"] = gpu[rec["step"]]
            lines.append(json.dumps(row))
        path = os.path.join(self.out_dir, f"r{meta['rank']}_cadence.jsonl")
        _atomic_write(path, "\n".join(lines) + "\n")
        self.done = True
        self.ring = None
        print(f"[spark-ergo] decode trace -> {self.trace_path}, {path}", flush=True)


def _patch(cls: Any, name: str, wrap: Callable[[Callable[..., Any]], Callable[..., Any]]) -> None:
    orig = getattr(cls, name)
    wrapped = functools.wraps(orig)(wrap(orig))
    wrapped._spark_ergo_decode_trace = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapped)


def install_decode_profiler() -> bool:
    """Patch the v2 GPU model runner to trace one c=1 decode window. No-op when the env is unset."""
    cfg = trace_config()
    if cfg is None:
        return False
    out_dir, start, steps, events = cfg
    try:
        import torch
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    except ImportError:
        return False
    if getattr(GPUModelRunner.execute_model, "_spark_ergo_decode_trace", False):
        return True

    def make_profiler(n: int, on_ready: Callable[[Any], None]) -> Any:
        p = torch.profiler
        return p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.CUDA],
            schedule=p.schedule(wait=0, warmup=WARMUP, active=n, repeat=1),
            on_trace_ready=on_ready, record_shapes=False, with_stack=False,
        )

    def rank() -> int:
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return int(os.environ.get("SPARK_ERGO_RANK", "0"))

    tracer = DecodeTracer(
        out_dir, start, steps, rank=rank, make_profiler=make_profiler, synchronize=torch.cuda.synchronize,
        make_event=(lambda: torch.cuda.Event(enable_timing=True)) if events else None,
        annotate=torch.profiler.record_function,
    )

    def wrap_execute(orig: Callable[..., Any]) -> Callable[..., Any]:
        # execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, ...)
        def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
            dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
            tokens = scheduler_output.total_num_scheduled_tokens
            if tracer.done or dummy or not tokens or torch.cuda.is_current_stream_capturing():
                return orig(self, scheduler_output, *args, **kwargs)
            tracer.begin_step(len(scheduler_output.num_scheduled_tokens), tokens)
            try:
                return tracer.run("target_forward", orig, self, scheduler_output, *args, **kwargs)
            finally:
                tracer.stamp("t_exec1")
        return execute_model

    def wrap_sample_tokens(orig: Callable[..., Any]) -> Callable[..., Any]:
        def sample_tokens(self: Any, *args: Any, **kwargs: Any) -> Any:
            tracer.stamp("t_samp0")
            try:
                return orig(self, *args, **kwargs)
            finally:
                tracer.end_step()
        return sample_tokens

    def wrap_region(region: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def wrap(orig: Callable[..., Any]) -> Callable[..., Any]:
            def call(*args: Any, **kwargs: Any) -> Any:
                return tracer.run(region, orig, *args, **kwargs)
            return call
        return wrap

    _patch(GPUModelRunner, "execute_model", wrap_execute)
    _patch(GPUModelRunner, "sample_tokens", wrap_sample_tokens)
    _patch(GPUModelRunner, "sample", wrap_region("sample"))
    _patch(RejectionSampler, "__call__", wrap_region("rejection_sampler"))
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    except ImportError:
        return True
    for cls in (DFlashSpeculator, DSparkSpeculator):
        if "propose" in cls.__dict__:  # DSpark inherits DFlash's propose today; patch whoever defines it
            _patch(cls, "propose", wrap_region("propose"))
    return True
