#!/usr/bin/env python3
"""M19 GB10 microbench on exact Ergo TP4 prefill shapes (one GPU, no weights, no comm):

  build  compile csrc/fused_norm_quant_sm121.cu into --lib and report ptxas registers / spills per kernel
  norm   fused_residual_norm_fp8 vs upstream residual_norm + dynamic per-token FP8 quant (+ shared, b128)
  rope   fused_qk_norm_rope_kv_fp8 vs qk-norm(+RoPE) + reshape_and_cache_flash + static Q quant (RoPE and NoPE)
  gemm   W8A8 dense GEMM backends per shape and M (CUTLASS, cuBLASLt +/- fast accum, FlashInfer probe), router
  attn   Triton unified attention (current + tuned configs), FlashInfer paged FP8, and ctx=0 ragged BF16 paths

  python3 scripts/bench_dense_attn_norm.py --suite all --json-out /tmp/m19-w4.json \
      --write-dispatch /tmp/m19-dense-dispatch.json

Each timed suite checks parity first, then times its candidates in a fixed A B A B ... order per repeat and reports
the median per call. One JSON object per line on stdout. Exit status 1 when the build fails or spills, a parity
check fails, or a suite raises.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "spark_ergo" / "csrc" / "fused_norm_quant_sm121.cu"
SUITES = ("build", "norm", "rope", "gemm", "attn")
HIDDEN = 8192
NQ, NKV, D = 16, 2, 128  # Ergo TP4: 64 / 4 query heads, 8 / 4 KV heads
Q_SIZE, KV_SIZE = NQ * D, NKV * D
SW = 512
GB10_PEAK_GB_S = 273
# (K, N) per TP4 dense projection; wo and shared_down share a shape.
DENSE_SHAPES = {
    "wqkv": (8192, 2560),
    "wo|shared_down": (2048, 8192),
    "shared_up": (8192, 2048),
    "layer0_dense": (8192, 8192),
}
ROUTER_SHAPE = (8192, 256)
# Parity limits: FP32 reduction order differs from Triton's, so a few BF16 / FP8 codes may round the other way.
MISMATCH_MAX = 1e-3
COS_MIN = 0.99999
RESIDUAL_RTOL = 1e-5


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=("all", *SUITES), default="all")
    p.add_argument("--lib", type=Path, default=Path("/tmp/libfused_norm_quant_sm121.so"))
    p.add_argument("--arch", default="sm_121a")
    p.add_argument("--skip-build", action="store_true", help="use the existing --lib")
    p.add_argument("--json-out", type=Path)
    p.add_argument("--write-dispatch", type=Path, help="write the measured dense GEMM dispatch table here")
    p.add_argument("--allow-fast-accum", action="store_true", help="let torch_fast into the dispatch table")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--norm-rows", type=int, nargs="+", default=[2048, 4096, 8192])
    p.add_argument("--rope-rows", type=int, nargs="+", default=[2048, 4096, 8192])
    p.add_argument("--gemm-rows", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--attn-tokens", type=int, nargs="+", default=[2048, 4096, 8192])
    p.add_argument("--attn-ctx", type=int, nargs="+", default=[0, 16384, 38000, 76000])
    p.add_argument("--attn-configs", choices=("full", "quick", "none"), default="full")
    p.add_argument("--attn-iters", type=int, default=3)
    p.add_argument("--kv-block-size", type=int, default=64)
    return p.parse_args(argv)


# ---------------------------------------------------------------- build


FUNC_RE = re.compile(r"(?:Compiling entry function|Function properties for) '?([\w$]+)'?")
STACK_RE = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
REGS_RE = re.compile(r"Used (\d+) registers")


def parse_ptxas(text: str) -> list[dict]:
    kernels: dict[str, dict] = {}
    current = None
    for line in text.splitlines():
        if m := FUNC_RE.search(line):
            current = kernels.setdefault(m.group(1), {"name": m.group(1)})
        elif current is not None and (m := STACK_RE.search(line)):
            current.update(stack_bytes=int(m[1]), spill_stores=int(m[2]), spill_loads=int(m[3]))
        elif current is not None and (m := REGS_RE.search(line)):
            current["registers"] = int(m[1])
    names = list(kernels)
    if names and shutil.which("c++filt"):
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
        for name, pretty in zip(names, out):
            kernels[name]["demangled"] = pretty
    return list(kernels.values())


def build(args, emit) -> tuple[bool, bool]:
    """Returns (built, spill_free)."""
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    cmd = [nvcc, "-O3", "-std=c++17", f"-arch={args.arch}", "-Xcompiler=-fPIC", "-shared", "-Xptxas=-v",
           str(SRC), "-o", str(args.lib)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        emit({"suite": "build", "ok": False, "cmd": " ".join(cmd), "stderr": proc.stderr[-4000:]})
        return False, False
    kernels = [k for k in parse_ptxas(proc.stderr) if "registers" in k]
    spilled = [k.get("demangled", k["name"]) for k in kernels if k.get("spill_stores") or k.get("spill_loads")]
    emit({"suite": "build", "ok": True, "cmd": " ".join(cmd), "spill_free": not spilled, "spilled": spilled,
          "max_registers": max((k["registers"] for k in kernels), default=None), "kernels": kernels})
    return True, not spilled


# ---------------------------------------------------------------- timing / parity helpers


def time_us(torch, fn, iters: int) -> float:
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000.0 / iters


def interleaved(torch, cands: dict, repeats: int, iters: int) -> dict:
    """Warm every candidate once (compile, autotune), then `repeats` rounds of A B C ... in a fixed order."""
    ok, res = {}, {}
    for name, fn in cands.items():
        try:
            fn()
            torch.cuda.synchronize()
            ok[name] = fn
        except Exception as exc:  # a backend that does not run here is a result, not a crash
            res[name] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    times = {n: [] for n in ok}
    for _ in range(repeats):
        for name, fn in ok.items():
            times[name].append(time_us(torch, fn, iters))
    for name, t in times.items():
        res[name] = {"median_us": round(median(t), 2), "min_us": round(min(t), 2), "max_us": round(max(t), 2)}
    return res


def mismatch(torch, a, b) -> float:
    """Fraction of differing raw codes (BF16 / FP8 / bytes)."""
    view = torch.int16 if a.element_size() == 2 else torch.uint8 if a.element_size() == 1 else torch.int32
    return (a.reshape(-1).view(view) != b.reshape(-1).view(view)).float().mean().item()


def cos(torch, a, b) -> float:
    return torch.nn.functional.cosine_similarity(a.reshape(-1).double(), b.reshape(-1).double(), dim=0).item()


def rel_max(a, b) -> float:
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def discover_upstream(names=("_residual_norm_kernel", "_qk_norm_rope_kernel", "qk_norm_rope", "residual_norm")):
    """Source and signature of the container's Ergo norm / RoPE kernels and wrappers, so the report says exactly what
    the fused kernels were compared with."""
    for mod in ("vllm.models.ergo.model", "vllm.models.ergo.nvidia.model", "vllm.models.ergo.nvidia.attention"):
        with contextlib.suppress(Exception):
            importlib.import_module(mod)
    found = {}
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("vllm.models.ergo") or mod is None:
            continue
        for attr, obj in vars(mod).items():
            if not any(n in attr for n in names) or not callable(obj):
                continue
            fn = getattr(obj, "fn", obj)  # triton JITFunction -> python fn
            entry = {"module": mod_name, "triton": fn is not obj}
            with contextlib.suppress(Exception):
                entry["signature"] = str(inspect.signature(fn))
            with contextlib.suppress(Exception):
                entry["source"] = inspect.getsource(fn)
            found[f"{mod_name}.{attr}"] = entry
    return found


# ---------------------------------------------------------------- norm


def upstream_residual_norm():
    for name in ("vllm.models.ergo.model", "vllm.models.ergo.nvidia.ops.norm"):
        with contextlib.suppress(ImportError):
            fn = getattr(importlib.import_module(name), "residual_norm", None)
            if fn is not None:
                return fn, name
    raise RuntimeError("no upstream Ergo residual_norm importable")


def b128_pack(torch, x):
    """Torch twin of grouped_prefill_fp8 `store_fp8_b128_warp`: per 128 columns scale = amax / 240 (1 if ~0),
    codes = e4m3(half(x / scale)); row = codes | FP32 scales."""
    m, h = x.shape
    xb = x.float().view(m, h // 128, 128)
    amax = xb.abs().amax(-1, keepdim=True)
    sc = torch.where(amax > 1e-12, amax / 240.0, torch.ones_like(amax))
    codes = (xb * (1.0 / sc)).half().to(torch.float8_e4m3fn).view(m, h).view(torch.uint8)
    return torch.cat([codes, sc.view(m, h // 128).contiguous().view(torch.uint8)], 1).contiguous()


def b128_unpack(torch, pack, h):
    m = pack.shape[0]
    codes = pack[:, :h].contiguous().view(torch.float8_e4m3fn).float().view(m, h // 128, 128)
    sc = pack[:, h:].contiguous().view(torch.float32).view(m, h // 128, 1)
    return (codes * sc).view(m, h).bfloat16()


def suite_norm(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    from spark_ergo.vllm_plugin.prefill_fast_ops import fused_residual_norm_fp8

    rn, rn_module = upstream_residual_norm()
    dev, h, eps = args.device, HIDDEN, args.eps
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=dev)

    s = randn(h)
    bc = torch.sigmoid(s)
    rc = torch.where(s < 1.0, torch.sqrt(1.0 - bc * bc), bc * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)))
    w = dict(post_weight=1 + 0.1 * randn(h), branch_coef=bc, residual_coef=rc, next_weight=1 + 0.1 * randn(h))
    shared_scale = 0.5 + 0.1 * randn(h)

    def quant(n):
        return ops.scaled_fp8_quant(n, use_per_token_if_dynamic=True)

    for m in args.norm_rows:
        branch = (randn(m, h) * 0.8).bfloat16()
        residual = randn(m, h) * 4
        shared = (randn(m, h) * 3).bfloat16()
        branch[0] = 0  # all-zero row: exercises the FP8 scale floor
        residual[0] = 0
        shared[0] = 0
        pack = b128_pack(torch, branch)
        args_ = (residual, w["post_weight"], w["branch_coef"], w["residual_coef"], w["next_weight"], eps)

        def up_plain(b=branch):
            r, n = rn(b, residual, w["post_weight"], w["branch_coef"], w["residual_coef"], w["next_weight"], eps)
            return (r, n, *quant(n))

        def up_shared():
            r, n = rn(branch, residual, w["post_weight"], w["branch_coef"], w["residual_coef"], w["next_weight"], eps,
                      shared=shared, shared_scale=shared_scale)
            return (r, n, *quant(n))

        deq = b128_unpack(torch, pack, h)
        variants = {
            # post-FFN norm -> wqkv: FP8 only
            "post_ffn_fp8_only": (up_plain, lambda: fused_residual_norm_fp8(branch, *args_, want_bf16=False)),
            # post-attention norm -> shared_up (FP8) + router / MoE (BF16)
            "post_attn_bf16_fp8": (up_plain, lambda: fused_residual_norm_fp8(branch, *args_)),
            "shared_term": (up_shared, lambda: fused_residual_norm_fp8(
                branch, *args_, shared=shared, shared_scale=shared_scale)),
            "b128_branch": (lambda: up_plain(deq), lambda: fused_residual_norm_fp8(pack, *args_)),
        }
        for name, (base, fused) in variants.items():
            r0, n0, q0, s0 = base()
            r1, n1, q1, s1 = fused()
            par = {
                "residual_rel_max": rel_max(r1, r0),
                "fp8_code_mismatch": mismatch(torch, q1, q0),
                "scale_rel_max": rel_max(s1, s0),
                "fp8_dequant_cos": cos(torch, q1.float() * s1, q0.float() * s0),
            }
            if n1 is not None:
                par["bf16_mismatch"] = mismatch(torch, n1, n0)
            ok = (par["residual_rel_max"] <= RESIDUAL_RTOL and par["fp8_code_mismatch"] <= MISMATCH_MAX
                  and par["scale_rel_max"] <= 1e-2 and par["fp8_dequant_cos"] >= COS_MIN
                  and par.get("bf16_mismatch", 0.0) <= MISMATCH_MAX)
            if not ok:
                fail(f"norm/{name}/M={m}: parity {par}")
            cands = {"upstream": base, "fused": fused}
            if name == "b128_branch":  # the saving is the 2-byte BF16 read: compare against the BF16-input kernel
                cands = {"fused_bf16_branch": variants["post_attn_bf16_fp8"][1], "fused": fused}
            timing = interleaved(torch, cands, args.repeats, args.iters)
            ebytes = (b128_row_bytes_per_elem(h) if name == "b128_branch" else 2) + 4 + 4 + 1
            ebytes += 2 * (name != "post_ffn_fp8_only") + 2 * (name == "shared_term")
            row = {"suite": "norm", "variant": name, "rows": m, "upstream_op": rn_module, "parity_ok": ok,
                   "parity": par, "timing": timing, "fused_logical_mib": round(m * h * ebytes / 2**20, 1)}
            fused_us = timing.get("fused", {}).get("median_us")
            if fused_us:
                row["fused_gb_s"] = round(m * h * ebytes / fused_us / 1e3, 1)
                row["fused_pct_of_peak"] = round(100 * row["fused_gb_s"] / GB10_PEAK_GB_S, 1)
                base_us = timing.get(next(iter(cands)), {}).get("median_us")
                if base_us:
                    row["saved_us_per_call"] = round(base_us - fused_us, 2)
            emit(row)


def b128_row_bytes_per_elem(h: int) -> float:
    return (h + (h // 128) * 4) / h


# ---------------------------------------------------------------- rope / KV


def kv_cache(torch, tokens: int, block_size: int, dev, gen):
    blocks = -(-tokens // block_size)
    kv = torch.zeros(blocks + 2, 2, block_size, NKV, D, dtype=torch.uint8, device=dev)
    table = torch.randperm(blocks + 2, generator=gen, device=dev)[:blocks]
    pos = torch.arange(tokens, device=dev)
    slots = table[pos // block_size] * block_size + pos % block_size
    return kv, table.to(torch.int32), slots


def cos_sin_cache(torch, max_pos: int, dev, theta: float = 10000.0):
    inv_freq = 1.0 / theta ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / D)
    freqs = torch.arange(max_pos, device=dev, dtype=torch.float32)[:, None] * inv_freq[None]
    return torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()


def ref_qk(torch, qkv, qw, kw, eps, positions, cache):
    """FP32 twin of the fused kernel's math (q/k as BF16-rounded FP32)."""
    m = qkv.shape[0]
    x = qkv[:, : Q_SIZE + KV_SIZE].float().view(m, NQ + NKV, D)
    wt = torch.cat([qw.float().expand(NQ, D), kw.float().expand(NKV, D)])
    if cache is None:
        y = x / torch.sqrt(x.square().sum(-1, keepdim=True) * (1.0 / D) + eps) * wt
    else:
        y = (x * torch.rsqrt(x.square().sum(-1, keepdim=True) / D + eps) * wt).bfloat16().float()
        cs = cache[positions]
        c, s = cs[:, None, : D // 2], cs[:, None, D // 2:]
        y0, y1 = y[..., 0::2], y[..., 1::2]
        y = torch.stack([y0 * c - y1 * s, y0 * s + y1 * c], -1).view(m, NQ + NKV, D)
    return y.bfloat16()


def find_upstream_rope(torch, ops):
    """The container's q/k norm + RoPE entry point: an Ergo wrapper with beam-style arguments, else
    `ops.fused_qk_norm_rope` (in place on qkv). Returns (name, fn(qkv, qw, kw, eps, positions, cache) -> q, k)."""
    want = {"q", "k", "q_weight", "k_weight", "eps", "positions", "cos_sin_cache", "head_dim"}
    for key, entry in discover_upstream(("qk_norm_rope",)).items():
        if entry["triton"]:
            continue
        mod, attr = key.rsplit(".", 1)
        fn = getattr(sys.modules[mod], attr)
        with contextlib.suppress(Exception):
            params = set(inspect.signature(fn).parameters)
            if want <= params:
                extra = {k: v for k, v in (("rotary_dim", D), ("is_neox_style", False)) if k in params}

                def call(qkv, qw, kw, eps, positions, cache, fn=fn, extra=extra):
                    q, k, _ = qkv.split([Q_SIZE, KV_SIZE, KV_SIZE], -1)
                    return fn(q=q, k=k, q_weight=qw, k_weight=kw, eps=eps, positions=positions,
                              cos_sin_cache=cache, head_dim=D, **extra)

                return key, call
    if hasattr(ops, "fused_qk_norm_rope"):
        def call(qkv, qw, kw, eps, positions, cache):
            t = qkv.clone()
            ops.fused_qk_norm_rope(t, NQ, NKV, NKV, D, eps, qw, kw, cache, False, positions)
            q, k, _ = t.split([Q_SIZE, KV_SIZE, KV_SIZE], -1)
            return q, k

        return "vllm._custom_ops.fused_qk_norm_rope", call
    return None, None


def suite_rope(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    from spark_ergo.vllm_plugin.fused_prefill_ops import fused_nope_qk_norm
    from spark_ergo.vllm_plugin.prefill_fast_ops import fused_qk_norm_rope_kv_fp8

    dev, eps, bs = args.device, args.eps, args.kv_block_size
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    up_name, up_rope = find_upstream_rope(torch, ops)
    qw = 1 + 0.1 * torch.randn(D, generator=gen, device=dev)
    kw = 1 + 0.1 * torch.randn(D, generator=gen, device=dev)
    fp8 = torch.float8_e4m3fn
    for m in args.rope_rows:
        ctx = 1000
        qkv = (torch.randn(m, Q_SIZE + 2 * KV_SIZE, generator=gen, device=dev) * 2).bfloat16()
        positions = torch.arange(ctx, ctx + m, device=dev)
        cache = cos_sin_cache(torch, ctx + m, dev)
        kv, _, slots = kv_cache(torch, m, bs, dev, gen)
        slots[-3:] = -1  # padding rows are not written
        for rope in (True, False):
            for qs, ks, vs in ((1.0, 1.0, 1.0), (0.5, 0.25, 2.0)):
                q_scale, k_scale, v_scale = (torch.tensor([x], device=dev) for x in (qs, ks, vs))
                ref = ref_qk(torch, qkv, qw, kw, eps, positions, cache if rope else None)
                ref_q = (ref[:, :NQ].float() * (1.0 / qs)).clamp(-448, 448).to(fp8).view(m, Q_SIZE)
                ref_kv = torch.zeros_like(kv)
                ok_rows = slots >= 0
                tgt = ref_kv.view(-1, 2, bs, NKV, D)
                bidx, off = slots[ok_rows] // bs, slots[ok_rows] % bs
                # Tensor divisors: PyTorch turns a CPU-scalar divide into a reciprocal multiply.
                kv_src = ((ref[:, NQ:], k_scale), (qkv[:, Q_SIZE + KV_SIZE:].view(m, NKV, D), v_scale))
                for i, (val, sc) in enumerate(kv_src):
                    tgt[bidx, i, off] = (val[ok_rows].float() / sc).clamp(-448, 448).to(fp8).view(torch.uint8)
                par = {}
                for inv in (False, True):
                    got_kv = torch.zeros_like(kv)
                    k_c, v_c = got_kv.unbind(1)
                    q8 = fused_qk_norm_rope_kv_fp8(
                        qkv, qw, kw, eps, Q_SIZE, KV_SIZE, k_c, v_c, slots, k_scale, v_scale,
                        positions=positions if rope else None, cos_sin_cache=cache if rope else None,
                        q_scale=q_scale, kv_mul_inverse=inv,
                    )
                    par[f"kv_mismatch_vs_ref_inv{int(inv)}"] = mismatch(torch, got_kv, ref_kv)
                    par["q_mismatch_vs_ref"] = mismatch(torch, q8, ref_q)
                    base_kv = torch.zeros_like(kv)
                    if rope and up_rope is not None:
                        q_b, k_b = up_rope(qkv, qw, kw, eps, positions, cache)
                    elif not rope:
                        q_b, k_b, _ = fused_nope_qk_norm(qkv, qw, kw, eps, Q_SIZE, KV_SIZE)
                    else:
                        continue
                    kb_c, vb_c = base_kv.unbind(1)
                    ops.reshape_and_cache_flash(
                        k_b.reshape(m, NKV, D), qkv[:, Q_SIZE + KV_SIZE:].reshape(m, NKV, D), kb_c, vb_c,
                        slots, "fp8", k_scale, v_scale)
                    qb8, _ = ops.scaled_fp8_quant(q_b.reshape(m, Q_SIZE).contiguous(), q_scale)
                    par[f"kv_mismatch_vs_upstream_inv{int(inv)}"] = mismatch(torch, got_kv, base_kv)
                    par["q_mismatch_vs_upstream"] = mismatch(torch, q8, qb8)
                best = {k[:-5]: min(par[k[:-5] + "_inv0"], par[k[:-5] + "_inv1"])
                        for k in par if k.endswith("_inv0")}
                ok = all(v <= MISMATCH_MAX for v in best.values()) and all(
                    par[k] <= MISMATCH_MAX for k in par if k.startswith("q_"))
                if not ok:
                    fail(f"rope/{'rope' if rope else 'nope'}/M={m}/scales={qs, ks, vs}: parity {par}")
                row = {"suite": "rope", "layer": "rope" if rope else "nope", "rows": m, "scales": [qs, ks, vs],
                       "upstream_op": up_name if rope else "fused_prefill_ops.fused_nope_qk_norm",
                       "parity_ok": ok, "parity": par}
                if (qs, ks, vs) == (1.0, 1.0, 1.0):
                    k_c, v_c = torch.zeros_like(kv).unbind(1)

                    def fused():
                        return fused_qk_norm_rope_kv_fp8(
                            qkv, qw, kw, eps, Q_SIZE, KV_SIZE, k_c, v_c, slots, k_scale, v_scale,
                            positions=positions if rope else None, cos_sin_cache=cache if rope else None,
                            q_scale=q_scale)

                    cands = {"fused": fused}
                    if not rope or up_rope is not None:
                        kb_c, vb_c = torch.zeros_like(kv).unbind(1)

                        def upstream():
                            if rope:
                                q_b, k_b = up_rope(qkv, qw, kw, eps, positions, cache)
                            else:
                                q_b, k_b, _ = fused_nope_qk_norm(qkv, qw, kw, eps, Q_SIZE, KV_SIZE)
                            ops.reshape_and_cache_flash(
                                k_b.reshape(m, NKV, D), qkv[:, Q_SIZE + KV_SIZE:].reshape(m, NKV, D), kb_c, vb_c,
                                slots, "fp8", k_scale, v_scale)
                            return ops.scaled_fp8_quant(q_b.reshape(m, Q_SIZE).contiguous(), q_scale)

                        cands = {"upstream": upstream, "fused": fused}
                    row["timing"] = interleaved(torch, cands, args.repeats, args.iters)
                    f_us = row["timing"].get("fused", {}).get("median_us")
                    u_us = row["timing"].get("upstream", {}).get("median_us")
                    if f_us and u_us:
                        row["saved_us_per_call"] = round(u_us - f_us, 2)
                emit(row)


# ---------------------------------------------------------------- dense GEMM


def flashinfer_fp8_probe(torch):
    """Which FP8 GEMM entry points FlashInfer exposes here (names only; per-tensor ones are not W8A8 per-token)."""
    with contextlib.suppress(Exception):
        import flashinfer

        gemm = getattr(flashinfer, "gemm", flashinfer)
        return {"version": getattr(flashinfer, "__version__", "?"),
                "fp8_entry_points": sorted(n for n in dir(gemm) if "fp8" in n.lower())}
    return {"version": None, "fp8_entry_points": []}


def suite_gemm(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    from spark_ergo.vllm_plugin.prefill_fast_ops import (
        DENSE_BACKENDS, ErgoPrefillDenseDispatcher, router_logits_fp8)

    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed + 2)
    emit({"suite": "gemm", "flashinfer": flashinfer_fp8_probe(torch)})
    table: dict[str, list] = {}
    for name, (k, n) in DENSE_SHAPES.items():
        w = torch.randn(n, k, generator=gen, device=dev).bfloat16() * 0.02
        q_w, s_w = ops.scaled_fp8_quant(w, use_per_token_if_dynamic=True)
        w_t, s_w = q_w.t(), s_w.reshape(1, n)
        for m in args.gemm_rows:
            x = torch.randn(m, k, generator=gen, device=dev).bfloat16()
            q_x, s_x = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            ref = (q_x[:256].float() * s_x[:256]) @ (w_t.float() * s_w)
            cands = {}
            for b in DENSE_BACKENDS:
                disp = ErgoPrefillDenseDispatcher({f"{k}x{n}": [[1, b]]})
                cands[b] = (lambda d=disp: d.gemm(q_x, w_t, s_x, s_w, torch.bfloat16, out))
            with contextlib.suppress(Exception):
                import flashinfer

                a1, b1 = q_x[None], w_t[None]
                sa, sb = s_x.max().reshape(1), s_w.max().reshape(1)  # per-tensor only: speed reference
                for be in ("cublas", "cutlass", "cudnn"):
                    cands[f"flashinfer_bmm_fp8_{be}_per_tensor"] = (
                        lambda be=be: flashinfer.gemm.bmm_fp8(a1, b1, sa, sb, torch.bfloat16, backend=be))
            par = {}
            for b in DENSE_BACKENDS:
                with contextlib.suppress(Exception):
                    cands[b]()
                    par[b] = cos(torch, out[:256].float(), ref)
            timing = interleaved(torch, cands, args.repeats, args.iters)
            admissible = [b for b in DENSE_BACKENDS if par.get(b, 0) >= COS_MIN and "median_us" in timing.get(b, {})
                          and (b != "torch_fast" or args.allow_fast_accum)]
            best = min(admissible, key=lambda b: timing[b]["median_us"]) if admissible else "cutlass"
            table.setdefault(f"{k}x{n}", []).append([m, best])
            if par.get("cutlass", 0) < COS_MIN:
                fail(f"gemm/{name}/M={m}: cutlass cos {par.get('cutlass')}")
            emit({"suite": "gemm", "shape": name, "m": m, "k": k, "n": n, "cos_vs_fp32_dequant": par,
                  "timing": timing, "best_w8a8": best,
                  "tflops": {c: round(2 * m * k * n / t["median_us"] / 1e6, 1)
                             for c, t in timing.items() if "median_us" in t}})
    # Router: current BF16 torch.mm with FP32 out vs the FP8 next input of the post-attention norm.
    k, n = ROUTER_SHAPE
    gate = torch.randn(n, k, generator=gen, device=dev).bfloat16() * 0.02
    q_g, s_g = ops.scaled_fp8_quant(gate, use_per_token_if_dynamic=True)
    for m in args.gemm_rows:
        x = torch.randn(m, k, generator=gen, device=dev).bfloat16()
        q_x, s_x = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        bf16 = torch.mm(x, gate.t(), out_dtype=torch.float32)
        f8 = router_logits_fp8(q_x, s_x, q_g.t(), s_g.reshape(1, n))
        top_bf16, top_f8 = bf16.topk(8, -1).indices.sort(-1).values, f8.topk(8, -1).indices.sort(-1).values
        timing = interleaved(torch, {
            "bf16_mm_fp32_out": lambda: torch.mm(x, gate.t(), out_dtype=torch.float32),
            "fp8_scaled_mm_fp32_out": lambda: router_logits_fp8(q_x, s_x, q_g.t(), s_g.reshape(1, n)),
            "fp8_cutlass_bf16_out": lambda: ops.cutlass_scaled_mm(q_x, q_g.t(), s_x, s_g.reshape(1, n),
                                                                  out_dtype=torch.bfloat16),
        }, args.repeats, args.iters)
        emit({"suite": "gemm", "shape": "router", "m": m, "k": k, "n": n, "timing": timing,
              "logits_cos": cos(torch, f8, bf16),
              "top8_set_agreement_random_data": (top_bf16 == top_f8).all(-1).float().mean().item(),
              "note": "random data; routing changes need the KL gate"})
    if args.write_dispatch:
        args.write_dispatch.write_text(json.dumps({
            "source": "scripts/bench_dense_attn_norm.py --suite gemm", "device": torch.cuda.get_device_name(dev),
            "allow_fast_accum": args.allow_fast_accum, "table": table}, indent=2) + "\n")
    emit({"suite": "gemm", "dispatch_table": table, "written_to": str(args.write_dispatch or "")})


# ---------------------------------------------------------------- attention


ATTN_CONFIGS = {
    "quick": [(64, 64, 4, 2), (64, 32, 4, 2), (64, 128, 4, 2), (128, 64, 4, 2), (128, 64, 8, 2), (64, 64, 4, 3),
              (128, 128, 8, 2), (64, 64, 8, 3)],
    "full": [(bm, t, w, s) for bm in (64, 128) for t in (32, 64, 128) for w in (4, 8) for s in (2, 3, 4)],
    "none": [],
}


@contextlib.contextmanager
def triton_attn_config(tua, block_m: int, tile: int, warps: int, stages: int):
    """Re-launch the 2D prefill `kernel_unified_attention` call of triton_attn_sm121 with another tile config."""
    orig = tua.kernel_unified_attention

    class Proxy:
        def __getitem__(self, grid):
            def launch(**kw):
                if kw.get("IS_3D") or kw.get("BLOCK_M", 0) <= 16:
                    return orig[grid](**kw)
                bq = block_m // kw["num_queries_per_kv"]
                kw.update(BLOCK_M=block_m, BLOCK_Q=bq, TILE_SIZE=tile, num_warps=warps, num_stages=stages)
                return orig[(kw["query_ptr"].shape[0] // bq + kw["num_seqs"], grid[1])](**kw)

            return launch

    tua.kernel_unified_attention = Proxy()
    try:
        yield
    finally:
        tua.kernel_unified_attention = orig


def attn_reference(torch, q, keys, values, rows, ctx, window, scale):
    """FP32 attention for a few query rows over all keys (GQA, causal, optional window)."""
    qs = q[rows].float().view(len(rows), NKV, NQ // NKV, D)
    pos = ctx + rows
    kpos = torch.arange(keys.shape[0], device=q.device)
    mask = kpos[None] <= pos[:, None]
    if window:
        mask &= kpos[None] > pos[:, None] - window
    logits = torch.einsum("rgqd,sgd->rgqs", qs, keys.float()) * scale
    logits.masked_fill_(~mask[:, None, None], float("-inf"))
    out = torch.einsum("rgqs,sgd->rgqd", logits.softmax(-1), values.float())
    return out.reshape(len(rows), NQ, D)


def suite_attn(args, torch, emit, fail) -> None:
    os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "1"
    from vllm.v1.attention.ops import triton_unified_attention as tua

    from spark_ergo.vllm_plugin import triton_attn_sm121 as ta
    from spark_ergo.vllm_plugin.prefill_fast_ops import cold_prefill_attention

    dev, bs = args.device, args.kv_block_size
    gen = torch.Generator(device=dev).manual_seed(args.seed + 3)
    fp8, scale = torch.float8_e4m3fn, D ** -0.5
    one = torch.ones(1, device=dev)

    def no_fallback(*a, **k):
        raise RuntimeError("triton_attn_sm121 fell back to stock vLLM for this shape")

    cases = [(SW, t, c) for t in args.attn_tokens for c in sorted({0, min(args.attn_ctx[1:] or [0])})]
    cases += [(0, t, c) for t in args.attn_tokens for c in args.attn_ctx]
    for window, t, ctx in cases:
        total = ctx + t
        kv, table, slots = kv_cache(torch, total, bs, dev, gen)
        k_all = torch.randn(total, NKV, D, generator=gen, device=dev).bfloat16()
        v_all = torch.randn(total, NKV, D, generator=gen, device=dev).bfloat16()
        flat = kv.view(-1, 2, bs, NKV, D)
        flat[slots // bs, 0, slots % bs] = k_all.to(fp8).view(torch.uint8)
        flat[slots // bs, 1, slots % bs] = v_all.to(fp8).view(torch.uint8)
        kv8 = kv.view(fp8)
        k_c, v_c = kv8.unbind(1)
        q = torch.randn(t, NQ, D, generator=gen, device=dev).bfloat16()
        q8 = q.to(fp8)
        out = torch.empty(t, NQ, D, device=dev, dtype=torch.bfloat16)
        meta = dict(
            q=q8, k=k_c, v=v_c, out=out, cu_seqlens_q=torch.tensor([0, t], device=dev, dtype=torch.int32),
            max_seqlen_q=t, seqused_k=torch.tensor([total], device=dev, dtype=torch.int32), max_seqlen_k=total,
            softmax_scale=scale, causal=True, window_size=(window - 1, 0) if window else (-1, -1),
            block_table=table[None], softcap=0.0, q_descale=one, k_descale=one, v_descale=one,
        )

        def triton_current():
            ta._sm121_fast_unified_attention(no_fallback, **meta)
            return out

        cands = {"triton_current_bm64_t64_w4_s2": triton_current}
        for bm, tile, warps, stages in ATTN_CONFIGS[args.attn_configs]:
            if (bm, tile, warps, stages) == (64, 64, 4, 2):
                continue

            def tuned(cfg=(bm, tile, warps, stages)):
                with triton_attn_config(tua, *cfg):
                    ta._sm121_fast_unified_attention(no_fallback, **meta)
                return out

            cands[f"triton_bm{bm}_t{tile}_w{warps}_s{stages}"] = tuned
        with contextlib.suppress(Exception):
            import flashinfer

            pages = table.numel()
            for be in ("fa2", "fa3", "cudnn", "trtllm-gen"):
                def make(be=be):
                    ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
                    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend=be)
                    wrapper.plan(
                        torch.tensor([0, t], device=dev, dtype=torch.int32),
                        torch.tensor([0, pages], device=dev, dtype=torch.int32), table,
                        torch.tensor([total - (pages - 1) * bs], device=dev, dtype=torch.int32),
                        NQ, NKV, D, bs, causal=True, sm_scale=scale, window_left=window - 1 if window else -1,
                        q_data_type=torch.bfloat16, kv_data_type=fp8,
                    )
                    return lambda: wrapper.run(q, kv8, k_scale=1.0, v_scale=1.0)

                state = {}

                def flashinfer_paged(make=make, state=state):
                    if "fn" not in state:
                        state["fn"] = make()
                    return state["fn"]()

                cands[f"flashinfer_paged_fp8_{be}"] = flashinfer_paged
        if ctx == 0:
            k_t, v_t = k_all[ctx:], v_all[ctx:]
            cands["ragged_bf16_flashinfer"] = lambda: cold_prefill_attention(q, k_t, v_t, scale, window, "flashinfer")
            if not window:
                cands["ragged_bf16_cudnn_sdpa"] = lambda: cold_prefill_attention(q, k_t, v_t, scale, 0, "cudnn")
        # Parity on 32 query rows: paged candidates vs the FP8-dequant reference, ragged ones vs BF16 K/V.
        rows = torch.linspace(0, t - 1, 32, device=dev).long()
        ref8 = attn_reference(torch, q8.float(), k_all.to(fp8).float(), v_all.to(fp8).float(), rows, ctx, window, scale)
        ref16 = attn_reference(torch, q, k_all, v_all, rows, ctx, window, scale)
        par = {}
        for name, fn in cands.items():
            try:
                res = fn()
                torch.cuda.synchronize()
            except Exception as exc:
                par[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            got = res[rows].float()
            par[name] = {"cos_vs_fp8_ref": round(cos(torch, got, ref8), 6), "cos_vs_bf16_ref": round(cos(torch, got, ref16), 6)}
            if name.startswith("triton") and par[name]["cos_vs_fp8_ref"] < 0.999:
                fail(f"attn/{name}/W={window}/T={t}/ctx={ctx}: cos {par[name]}")
        timing = interleaved(torch, {n: f for n, f in cands.items() if "error" not in par.get(n, {})},
                             max(3, args.repeats // 2), args.attn_iters)
        ranked = sorted(((v["median_us"], n) for n, v in timing.items() if "median_us" in v))
        emit({"suite": "attn", "kind": "local_sw512" if window else "global", "tokens": t, "ctx": ctx,
              "kv_block_size": bs, "parity": par, "timing": timing,
              "best": ranked[0][1] if ranked else None,
              "current_us": timing.get("triton_current_bm64_t64_w4_s2", {}).get("median_us")})


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    args = parse_args(argv)
    records, failures = [], []

    def emit(row):
        print(json.dumps(row, default=str), flush=True)
        records.append(row)

    def fail(msg):
        failures.append(msg)
        emit({"failure": msg})

    suites = SUITES[1:] if args.suite == "all" else (args.suite,)
    built = args.lib.is_file()
    if args.suite in ("all", "build") and not args.skip_build:
        built, spill_free = build(args, emit)
        if not built:
            fail("build failed")
        elif not spill_free:
            fail("ptxas reports register spills")
    os.environ["SPARK_ERGO_FUSED_NORM_QUANT_LIB"] = str(args.lib)

    import torch

    torch.cuda.set_device(args.device)
    with contextlib.suppress(Exception):
        emit({"suite": "env", "device": torch.cuda.get_device_name(args.device),
              "capability": torch.cuda.get_device_capability(args.device), "torch": torch.__version__,
              "cudnn": torch.backends.cudnn.version(), "upstream": discover_upstream()})
    runners = {"norm": suite_norm, "rope": suite_rope, "gemm": suite_gemm, "attn": suite_attn}
    for name in suites:
        if name == "build":
            continue
        if name in ("norm", "rope") and not built:
            fail(f"{name}: skipped, no kernel library")
            continue
        try:
            with torch.inference_mode():
                runners[name](args, torch, emit, fail)
        except Exception as exc:
            fail(f"{name}: {type(exc).__name__}: {exc}")
            emit({"suite": name, "traceback": traceback.format_exc()[-4000:]})
    emit({"summary": {"failures": failures, "ok": not failures}})
    if args.json_out:
        args.json_out.write_text("\n".join(json.dumps(r, default=str) for r in records) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
