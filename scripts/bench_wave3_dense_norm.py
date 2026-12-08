#!/usr/bin/env python3
"""M19 Wave 3 GB10 parity + microbench for prefill_fast_ops_v2 on Ergo TP4 prefill shapes (one GPU, no weights):

  build  nvcc csrc/fused_norm_quant_v2.cu -> --lib with ptxas -v; fails on any register spill
  norm   (a) FP8B128H + outlier-2094 branch rows vs pcv2 unpack (rowop<1,-1,8>) + norm, (b) fused shared-up_suh
         rotation vs prep_rotate_shared_suh (tp4_v2 STAGE_ROT) and its torch twin, (c) want_bf16=False
  range  BF16 dynamic range / precision of the raw unit-scale cuBLASLt GEMM with an Ergo-like channel-2094 outlier
  rope   cuBLASLt raw wqkv + fused_scaled_qk_norm_rope_kv_fp8 vs cutlass_scaled_mm + upstream qk norm(+RoPE) +
         reshape_and_cache_flash + static Q quant (RoPE and NoPE)
  relu2  cuBLASLt raw shared_up + fused_scaled_relu2_fp8_quant vs cutlass_scaled_mm + relu2_per_token_fp8_quant
  gemm   dense W8A8 shootout (wqkv, wo, shared_up, shared_down, router, layer0_dense) at M = 2048 2592 2736 3280 4096:
         cutlass unsplit / split 2048 / balanced split, torch._scaled_mm, cuBLASLt raw (bmm_fp8 BF16, torch FP32)

  python3 scripts/bench_wave3_dense_norm.py --suite all --json-out /tmp/m19-wave3.json

Every exactness claim is checked bitwise and fails the run when it does not hold; numerics that change by design
(cuBLASLt accumulation order, BF16 raw rounding) are reported as code mismatch / cosine / max relative error. Timed
candidates run interleaved A B A B ... per repeat (median per call). One JSON object per line; exit 1 on any failure.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import bench_dense_attn_norm as bd  # noqa: E402  shared timing / parity / reference helpers

SRC = ROOT / "spark_ergo" / "csrc" / "fused_norm_quant_v2.cu"
SUITES = ("build", "norm", "range", "rope", "relu2", "gemm")
H, NQ, NKV, D = bd.HIDDEN, bd.NQ, bd.NKV, bd.D
Q_SIZE, KV_SIZE = bd.Q_SIZE, bd.KV_SIZE
SINK = 2094  # Ergo's massive-activation channel
GEMM_SHAPES = {  # (K, N) per TP4 rank
    "wqkv": (8192, Q_SIZE + 2 * KV_SIZE), "wo": (2048, 8192), "shared_up": (8192, 2048),
    "shared_down": (2048, 8192), "router": (8192, 256), "layer0_dense": (8192, 8192),
}
HAD_SCALE = 0.088388347648  # float32-rounds to grouped_prefill_fp8_v2's 0.088388347648f
K_PERM = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)  # EXL3 A-operand order within 16 columns
STAGE_PREP, STAGE_ROT = 1, 2


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=("all", *SUITES), default="all")
    p.add_argument("--lib", type=Path, default=Path("/tmp/libfused_norm_quant_v2.so"))
    p.add_argument("--arch", default="sm_121a")
    p.add_argument("--skip-build", action="store_true", help="use the existing --lib")
    p.add_argument("--json-out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--rows", type=int, nargs="+", default=[2048, 2736, 4096])
    p.add_argument("--gemm-rows", type=int, nargs="+", default=[2048, 2592, 2736, 3280, 4096])
    p.add_argument("--sink-gain", type=float, default=180.0, help="channel-2094 magnitude / typical magnitude")
    p.add_argument("--kv-block-size", type=int, default=64)
    return p.parse_args(argv)


# ---------------------------------------------------------------- build


def build(args, emit) -> bool:
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    cmd = [nvcc, "-O3", "-std=c++17", f"-arch={args.arch}", "-Xcompiler=-fPIC", "-shared", "-Xptxas=-v",
           str(SRC), "-o", str(args.lib)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        emit({"suite": "build", "ok": False, "cmd": " ".join(cmd), "stderr": proc.stderr[-4000:]})
        return False
    kernels = [k for k in bd.parse_ptxas(proc.stderr) if "registers" in k]
    spilled = [k.get("demangled", k["name"]) for k in kernels if k.get("spill_stores") or k.get("spill_loads")]
    v2 = [k for k in kernels if any(s in k.get("demangled", k["name"]) for s in ("_v2_", "scaled_"))]
    emit({"suite": "build", "ok": True, "cmd": " ".join(cmd), "spill_free": not spilled, "spilled": spilled,
          "max_registers_v2": max((k["registers"] for k in v2), default=None), "kernels": kernels})
    return not spilled


# ---------------------------------------------------------------- torch twins (bit-exact references)


def ergo_rows(torch, gen, m, h, dev, scale, sink_gain):
    """Gaussian rows with Ergo's same-sign massive channel 2094 at `sink_gain` x the typical magnitude."""
    x = torch.randn(m, h, generator=gen, device=dev) * scale
    if sink_gain and h > SINK:
        x[:, SINK] = sink_gain * scale * (1.0 + 0.05 * torch.randn(m, generator=gen, device=dev))
    return x


def b128h_pack(torch, x, outliers=()):
    """Twin of prefill_comm_kernels pack BF16 -> FP8B128H: side-band channels stored as FP32 and zeroed, then per 128
    columns s = fp16(amax / 240) (1 if amax ~ 0 or s rounds to 0), codes = e4m3(half(x * (1 / s)))."""
    m, h = x.shape
    v = x.float().clone()
    ch = list(outliers)
    side = v[:, ch].clone() if ch else None
    if ch:
        v[:, ch] = 0
    vb = v.view(m, h // 128, 128)
    amax = vb.abs().amax(-1, keepdim=True)
    s16 = torch.where(amax > 1e-12, amax / 240.0, torch.ones_like(amax)).clamp(max=65504.0).half()
    s16 = torch.where(s16 == 0, torch.ones_like(s16), s16)
    codes = (vb * (1.0 / s16.float())).half().to(torch.float8_e4m3fn).view(m, h).view(torch.uint8)
    parts = [codes, s16.view(m, h // 128).contiguous().view(torch.uint8)]
    if ch:
        band = torch.zeros(m, 8, device=x.device)
        band[:, :len(ch)] = side
        parts.append(band.view(torch.uint8))
    return torch.cat(parts, 1).contiguous()


def b128h_unpack(torch, pack, h, outliers=()):
    m = pack.shape[0]
    codes = pack[:, :h].contiguous().view(torch.float8_e4m3fn).float().view(m, h // 128, 128)
    sc = pack[:, h:h + h // 64].contiguous().view(torch.float16).float().view(m, h // 128, 1)
    v = (codes * sc).view(m, h)
    if outliers:
        side = pack[:, h + h // 64:h + h // 64 + 32].contiguous().view(torch.float32)
        v[:, list(outliers)] = side[:, :len(outliers)]
    return v.bfloat16()


def ref_rotate_shared_suh(torch, x_bf16, suh):
    """Twin of grouped_prefill_fp8_v2 rotate_token_shared_suh, bit for bit: half(x) * suh, 128-point FWHT in FP32
    (strides 1 .. 64, butterflies (lo + hi, lo - hi)) * HAD_SCALE, half, row amax / 240, half(h * (1 / scale)) ->
    E4M3, EXL3 K-permutation per 16 columns. Returns (rot uint8 [M, H], scale FP32 [M])."""
    m, h = x_bf16.shape
    v = (x_bf16.float().half() * suh.half()).float().view(m, h // 128, 128)
    for s in (1, 2, 4, 8, 16, 32, 64):
        v = v.reshape(m, h // 128, 128 // (2 * s), 2, s)
        lo, hi = v[..., 0, :], v[..., 1, :]
        v = torch.stack((lo + hi, lo - hi), -2)
    h16 = (v.reshape(m, h) * HAD_SCALE).half()
    amax = h16.float().abs().amax(-1)
    scale = torch.where(amax > 1e-12, amax / 240.0, torch.ones_like(amax))
    q = (h16.float() * (1.0 / scale)[:, None]).half().to(torch.float8_e4m3fn).view(torch.uint8)
    return q.view(m, h // 16, 16)[..., list(K_PERM)].reshape(m, h).contiguous(), scale


def pcv2_codec():
    """prefill_comm_v2 (the real wire kernels) when its SM121 build loads, else None (torch twins are used)."""
    with contextlib.suppress(Exception):
        from spark_ergo.vllm_plugin import prefill_comm_v2 as pcv2

        pcv2._lib()
        return pcv2
    return None


class MoeStage:
    """spark_ergo_grouped_prefill_fp8_tp4_v2 with a stage mask (shared up_suh): STAGE_ROT is prep_rotate_shared_suh's
    rotation into the workspace rows the up GEMM reads, STAGE_PREP the route prep it overlaps with."""

    def __init__(self, torch, lib, x, suh, ids, experts=256, inter=128, max_rows=128):
        self.torch, self.lib, self.x, self.ids = torch, lib, x, ids
        rows, hidden = x.shape
        top_k = int(ids.shape[1])
        self.dims = (rows, top_k, experts, hidden, inter, top_k + 1)
        self.max_rows = max_rows
        self.nbytes = int(lib.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes(
            rows, top_k, experts, hidden, inter, max_rows, 1))
        off = (ctypes.c_int64 * 11)()
        fn = lib.spark_ergo_grouped_prefill_fp8_v2_workspace_offsets
        fn.argtypes, fn.restype = [ctypes.c_int] * 7 + [ctypes.POINTER(ctypes.c_int64)], None
        fn(rows, top_k, experts, hidden, inter, max_rows, 1, off)
        self.ws = torch.zeros(self.nbytes, dtype=torch.uint8, device=x.device)
        self.rot = self.ws[off[7]:off[7] + rows * hidden].view(rows, hidden)
        self.scale = self.ws[off[8]:off[8] + rows * 4].view(torch.float32)
        self.suh_ptrs = torch.full((experts,), suh.data_ptr(), dtype=torch.int64, device=x.device)

    def __call__(self, stage_mask):
        stream = self.torch.cuda.current_stream(self.x.device).cuda_stream
        err = self.lib.spark_ergo_grouped_prefill_fp8_tp4_v2(
            self.x.data_ptr(), self.ids.data_ptr(), *self.dims,
            None, self.suh_ptrs.data_ptr(), None, None, None, None, None, None, None,
            self.ws.data_ptr(), self.nbytes, None, 0, 1, self.max_rows, stage_mask, stream)
        if err is not None:
            raise RuntimeError(err.decode())


def moe_v2_lib():
    with contextlib.suppress(Exception):
        from spark_ergo.vllm_plugin import grouped_prefill as gp

        return gp._load_grouped_prefill_fp8_v2_lib()
    return None


def bitwise(torch, a, b) -> bool:
    return a is None and b is None or (a is not None and b is not None and a.shape == b.shape
                                       and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


# ---------------------------------------------------------------- norm


def suite_norm(args, torch, emit, fail) -> None:
    from spark_ergo.vllm_plugin.prefill_fast_ops import fused_residual_norm_fp8 as v1
    from spark_ergo.vllm_plugin.prefill_fast_ops_v2 import fused_residual_norm_fp8_v2 as v2

    dev, h, eps = args.device, H, args.eps
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    s = torch.randn(h, generator=gen, device=dev)
    bc = torch.sigmoid(s)
    rc = torch.where(s < 1.0, torch.sqrt(1.0 - bc * bc), bc * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)))
    pw, nw = 1 + 0.1 * torch.randn(h, generator=gen, device=dev), 1 + 0.1 * torch.randn(h, generator=gen, device=dev)
    suh = ((torch.randint(0, 2, (h,), generator=gen, device=dev) * 2 - 1)
           * (1 + 0.1 * torch.randn(h, generator=gen, device=dev))).half()
    pcv2, moe_lib, ol = pcv2_codec(), moe_v2_lib(), (SINK,)
    emit({"suite": "norm", "pcv2_lib": pcv2 is not None, "moe_v2_lib": moe_lib is not None})
    for m in args.rows:
        branch = ergo_rows(torch, gen, m, h, dev, 0.8, args.sink_gain).bfloat16()
        residual = ergo_rows(torch, gen, m, h, dev, 4.0, args.sink_gain)
        branch[0], residual[0] = 0, 0  # all-zero row: FP8 scale floors
        rest = (residual, pw, bc, rc, nw, eps)

        # (a) FP8B128H + side band: v2 on the packed rows == v2 / v1 on their BF16 unpack, bit for bit.
        pack = b128h_pack(torch, branch, ol)
        unpacked = b128h_unpack(torch, pack, h, ol)
        par = {}
        if pcv2 is not None:
            wire = torch.empty_like(pack)
            pcv2.pack_bf16(branch, wire, pcv2.FP8B128H, outliers=ol)
            real_unpacked = torch.empty_like(branch)
            pcv2.unpack_bf16(real_unpacked, wire, h, pcv2.FP8B128H, outliers=ol)
            par["twin_pack_equals_pcv2"] = bitwise(torch, pack, wire)
            par["twin_unpack_equals_pcv2"] = bitwise(torch, unpacked, real_unpacked)
            pack, unpacked = wire, real_unpacked
        got = v2(pack, *rest, outliers=ol)
        ref = v2(unpacked, *rest)
        par["v2_b128h_equals_v2_unpacked"] = all(bitwise(torch, a, b) for a, b in zip(got, ref))
        par["v2_bf16_equals_v1"] = all(bitwise(torch, a, b) for a, b in zip(ref, v1(unpacked, *rest)))
        if not all(par.values()):
            fail(f"norm/b128h/M={m}: {par}")
        unpack_buf = torch.empty_like(branch)

        def base_a():
            if pcv2 is not None:
                pcv2.unpack_bf16(unpack_buf, pack, h, pcv2.FP8B128H, outliers=ol)
                return v1(unpack_buf, *rest)
            return v1(unpacked, *rest)  # no wire build here: the BF16 read alone

        cands = {"unpack+v1" if pcv2 else "v1_bf16_branch": base_a, "v2_fp8b128h": lambda: v2(pack, *rest, outliers=ol)}
        emit({"suite": "norm", "variant": "fp8b128h_outlier2094", "rows": m, "parity": par,
              "timing": bd.interleaved(torch, cands, args.repeats, args.iters)})

        # (b) Shared-up_suh rotation fused into the post-attention norm.
        r, n, q, sc, rot, rsc = v2(branch, *rest, up_suh=suh)
        twin_rot, twin_sc = ref_rotate_shared_suh(torch, n, suh)
        par = {"rot_equals_twin": bitwise(torch, rot, twin_rot) and bitwise(torch, rsc, twin_sc)}
        no_bf16 = v2(branch, *rest, up_suh=suh, want_bf16=False)
        par["no_bf16_same_outputs"] = all(bitwise(torch, a, b) for a, b in zip(no_bf16[2:], (q, sc, rot, rsc)))
        cands = {}
        if moe_lib is not None:
            ids = torch.randint(0, 256, (m, 8), generator=gen, device=dev, dtype=torch.int32)
            stage = MoeStage(torch, moe_lib, n, suh, ids)
            stage(STAGE_ROT)
            par["rot_equals_prep_rotate_shared_suh"] = (bitwise(torch, rot, stage.rot)
                                                        and bitwise(torch, rsc, stage.scale))
            base_r = torch.empty_like(residual)

            def base_b():  # today: v1 norm (BF16 + FP8) then prep_rotate_shared_suh (prep + rotation) reading BF16
                v1(branch, *rest, residual_out=base_r, next_bf16=n)  # same bits as v2's n, which the stage reads
                stage(STAGE_PREP | STAGE_ROT)

            def fused(want_bf16):
                def run():
                    v2(branch, *rest, up_suh=suh, want_bf16=want_bf16, rot_fp8=stage.rot, rot_scale=stage.scale)
                    stage(STAGE_PREP)  # route prep alone: no longer hidden behind the rotation blocks
                return run

            cands = {"v1+prep_rotate": base_b, "v2_rot_bf16": fused(True), "v2_rot_no_bf16": fused(False),
                     "prep_only": lambda: stage(STAGE_PREP)}
        if not all(par.values()):
            fail(f"norm/rotation/M={m}: {par}")
        emit({"suite": "norm", "variant": "post_attn_shared_suh_rotation", "rows": m, "parity": par,
              "timing": bd.interleaved(torch, cands, args.repeats, args.iters) if cands else {}})

        # (c) post_ffn -> wqkv: FP8 only.
        cands = {"v2_bf16+fp8": lambda: v2(branch, *rest), "v2_fp8_only": lambda: v2(branch, *rest, want_bf16=False)}
        emit({"suite": "norm", "variant": "post_ffn_want_bf16_false", "rows": m,
              "timing": bd.interleaved(torch, cands, args.repeats, args.iters)})


# ---------------------------------------------------------------- shared GEMM setup


def gemm_setup(torch, ops, gen, dev, k, n, m, sink_gain):
    """Ergo-like activation (channel 2094 outlier when K = 8192) quantized per token, weight per channel."""
    w = torch.randn(n, k, generator=gen, device=dev).bfloat16() * 0.02
    q_w, s_w = ops.scaled_fp8_quant(w, use_per_token_if_dynamic=True)
    x = ergo_rows(torch, gen, m, k, dev, 1.0, sink_gain if k == H else 0.0).bfloat16()
    q_x, s_x = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    return q_x, s_x, q_w.t(), s_w.reshape(1, n)


def raw_gemms(torch, v2mod):
    """name -> (out dtype, fn(q_x, w_t, out)) for the unit-scale cuBLASLt GEMMs that run here."""
    out = {"torch_raw_fp32": (torch.float32, lambda a, b, o: v2mod.cublas_fp8_raw_gemm(a, b, o, torch.float32, "torch"))}
    if importlib_ok("flashinfer"):
        out["cublas_raw_bf16"] = (torch.bfloat16, lambda a, b, o: v2mod.cublas_fp8_raw_gemm(a, b, o))
    else:
        out["torch_raw_bf16"] = (torch.bfloat16, lambda a, b, o: v2mod.cublas_fp8_raw_gemm(a, b, o, backend="torch"))
    return out


def importlib_ok(name: str) -> bool:
    with contextlib.suppress(Exception):
        __import__(name)
        return True
    return False


def scaled(torch, raw, s_x, s_w):
    """bf16(x_scale * (w_scale * raw)): what the fused consumers compute on load."""
    return (s_x * (s_w * raw.float())).bfloat16()


def suite_range(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    import spark_ergo.vllm_plugin.prefill_fast_ops_v2 as v2mod

    dev, m = args.device, max(args.rows)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    for name in ("wqkv", "shared_up", "layer0_dense"):
        k, n = GEMM_SHAPES[name]
        q_x, s_x, w_t, s_w = gemm_setup(torch, ops, gen, dev, k, n, m, args.sink_gain)
        ref = ops.cutlass_scaled_mm(q_x, w_t, s_x, s_w, out_dtype=torch.bfloat16)
        raw32 = v2mod.cublas_fp8_raw_gemm(q_x, w_t, out_dtype=torch.float32, backend="torch")
        row = {"suite": "range", "shape": name, "m": m, "k": k, "n": n, "abs_bound_k_448_448": k * 448.0 * 448.0,
               "max_abs_raw_fp32": raw32.abs().max().item(), "bf16_max": 3.3895e38}
        for cand, (dtype, fn) in raw_gemms(torch, v2mod).items():
            raw = fn(q_x, w_t, torch.empty(m, n, device=dev, dtype=dtype))
            y = scaled(torch, raw, s_x, s_w)
            row[cand] = {"finite": bool(torch.isfinite(raw).all().item()),
                         "raw_rel_max_vs_fp32": bd.rel_max(raw, raw32),
                         "scaled_cos_vs_cutlass": bd.cos(torch, y, ref),
                         "scaled_rel_max_vs_cutlass": bd.rel_max(y, ref),
                         "scaled_bf16_mismatch_vs_cutlass": bd.mismatch(torch, y, ref)}
            if not row[cand]["finite"] or row[cand]["scaled_cos_vs_cutlass"] < bd.COS_MIN:
                fail(f"range/{name}/{cand}: {row[cand]}")
        emit(row)


# ---------------------------------------------------------------- rope


def suite_rope(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    import spark_ergo.vllm_plugin.prefill_fast_ops_v2 as v2mod
    from spark_ergo.vllm_plugin.fused_prefill_ops import fused_nope_qk_norm
    from spark_ergo.vllm_plugin.prefill_fast_ops import fused_qk_norm_rope_kv_fp8 as v1_qk

    dev, eps, bs = args.device, args.eps, args.kv_block_size
    gen = torch.Generator(device=dev).manual_seed(args.seed + 2)
    up_name, up_rope = bd.find_upstream_rope(torch, ops)
    k, n = GEMM_SHAPES["wqkv"]
    qw = 1 + 0.1 * torch.randn(D, generator=gen, device=dev)
    kw = 1 + 0.1 * torch.randn(D, generator=gen, device=dev)
    q_scale, k_scale, v_scale = (torch.tensor([x], device=dev) for x in (1.0, 1.0, 1.0))
    raws = raw_gemms(torch, v2mod)
    for m in args.rows:
        q_x, s_x, w_t, s_w = gemm_setup(torch, ops, gen, dev, k, n, m, args.sink_gain)
        ones_x, ones_w = torch.ones(m, device=dev), torch.ones(n, device=dev)
        ctx = 1000
        positions = torch.arange(ctx, ctx + m, device=dev)
        cache = bd.cos_sin_cache(torch, ctx + m, dev)
        kv0, _, slots = bd.kv_cache(torch, m, bs, dev, gen)
        slots[-3:] = -1
        qkv = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        raw_bufs = {c: torch.empty(m, n, device=dev, dtype=dt) for c, (dt, _) in raws.items()}

        def gemm_cutlass():
            torch.ops._C.cutlass_scaled_mm(qkv, q_x, w_t, s_x, s_w, None)

        for rope in (True, False):
            pos, cs = (positions, cache) if rope else (None, None)
            kvs = {}

            def caches(name):
                kvs[name] = kvs.get(name, torch.zeros_like(kv0))
                return kvs[name].unbind(1)

            def chain_upstream():
                gemm_cutlass()
                if rope:
                    q_b, k_b = up_rope(qkv, qw, kw, eps, positions, cache)
                else:
                    q_b, k_b, _ = fused_nope_qk_norm(qkv, qw, kw, eps, Q_SIZE, KV_SIZE)
                kc, vc = caches("upstream")
                ops.reshape_and_cache_flash(k_b.reshape(m, NKV, D), qkv[:, Q_SIZE + KV_SIZE:].reshape(m, NKV, D),
                                            kc, vc, slots, "fp8", k_scale, v_scale)
                return ops.scaled_fp8_quant(q_b.reshape(m, Q_SIZE).contiguous(), q_scale)[0]

            def chain_v1():
                gemm_cutlass()
                kc, vc = caches("v1")
                return v1_qk(qkv, qw, kw, eps, Q_SIZE, KV_SIZE, kc, vc, slots, k_scale, v_scale,
                             positions=pos, cos_sin_cache=cs, q_scale=q_scale)

            def chain_raw(cand):
                dtype, fn = raws[cand]

                def run():
                    fn(q_x, w_t, raw_bufs[cand])
                    kc, vc = caches(cand)
                    return v2mod.fused_scaled_qk_norm_rope_kv_fp8(
                        raw_bufs[cand], s_x, s_w, qw, kw, eps, Q_SIZE, KV_SIZE, kc, vc, slots, k_scale, v_scale,
                        positions=pos, cos_sin_cache=cs, q_scale=q_scale)
                return run

            # Exactness: unit scales on the cutlass BF16 output reproduce v1 bit for bit.
            q_v1 = chain_v1()
            kc, vc = caches("unit")
            q_unit = v2mod.fused_scaled_qk_norm_rope_kv_fp8(
                qkv, ones_x, ones_w, qw, kw, eps, Q_SIZE, KV_SIZE, kc, vc, slots, k_scale, v_scale,
                positions=pos, cos_sin_cache=cs, q_scale=q_scale)
            par = {"unit_scales_equal_v1": bitwise(torch, q_unit, q_v1) and bitwise(torch, kvs["unit"], kvs["v1"])}
            if not par["unit_scales_equal_v1"]:
                fail(f"rope/{'rope' if rope else 'nope'}/M={m}: unit-scale v2 differs from v1")
            have_up = not rope or up_rope is not None
            ref_name = "upstream" if have_up else "v1"
            q_ref = chain_upstream() if have_up else q_v1
            written = slots[slots >= 0]
            blk, off = written // bs, written % bs
            kv_ref = kvs[ref_name][blk, :, off]  # [written, 2, NKV, D]: only slots the chains write
            for cand in raws:
                q_c = chain_raw(cand)()
                kv_c = kvs[cand][blk, :, off]
                qf_ref, qf_c = q_ref.float(), q_c.float()
                par[cand] = {
                    f"q_code_mismatch_vs_{ref_name}": bd.mismatch(torch, q_c, q_ref),
                    "q_cos": bd.cos(torch, qf_c, qf_ref), "q_rel_max": bd.rel_max(qf_c, qf_ref),
                    "k_cache_byte_match": 1.0 - bd.mismatch(torch, kv_c[:, 0], kv_ref[:, 0]),
                    "v_cache_byte_match": 1.0 - bd.mismatch(torch, kv_c[:, 1], kv_ref[:, 1]),
                }
                if par[cand]["q_cos"] < bd.COS_MIN:
                    fail(f"rope/{'rope' if rope else 'nope'}/M={m}/{cand}: {par[cand]}")
            cands = {"cutlass+v1": chain_v1, **{f"{c}+v2": chain_raw(c) for c in raws}}
            if have_up:
                cands = {"cutlass+upstream": chain_upstream, **cands}
            emit({"suite": "rope", "layer": "rope" if rope else "nope", "rows": m, "reference": ref_name,
                  "upstream_op": up_name if rope else "fused_prefill_ops.fused_nope_qk_norm", "parity": par,
                  "timing": bd.interleaved(torch, cands, args.repeats, args.iters)})


# ---------------------------------------------------------------- relu2


def suite_relu2(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    import spark_ergo.vllm_plugin.prefill_fast_ops_v2 as v2mod
    from spark_ergo.vllm_plugin.fused_prefill_ops import relu2_per_token_fp8_quant

    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed + 3)
    k, n = GEMM_SHAPES["shared_up"]
    raws = raw_gemms(torch, v2mod)
    for m in args.rows:
        q_x, s_x, w_t, s_w = gemm_setup(torch, ops, gen, dev, k, n, m, args.sink_gain)
        pre = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
        raw_bufs = {c: torch.empty(m, n, device=dev, dtype=dt) for c, (dt, _) in raws.items()}

        def chain_cutlass():
            torch.ops._C.cutlass_scaled_mm(pre, q_x, w_t, s_x, s_w, None)
            return relu2_per_token_fp8_quant(pre)

        def chain_raw(cand):
            def run():
                raws[cand][1](q_x, w_t, raw_bufs[cand])
                return v2mod.fused_scaled_relu2_fp8_quant(raw_bufs[cand], s_x, s_w)
            return run

        q0, s0 = chain_cutlass()
        q1, s1 = v2mod.fused_scaled_relu2_fp8_quant(pre, torch.ones(m, device=dev), torch.ones(n, device=dev))
        par = {"unit_scales_equal_triton": bitwise(torch, q1, q0) and bitwise(torch, s1, s0)}
        if not par["unit_scales_equal_triton"]:
            fail(f"relu2/M={m}: unit-scale v2 differs from relu2_per_token_fp8_quant")
        for cand in raws:
            qc, sc = chain_raw(cand)()
            par[cand] = {"code_mismatch": bd.mismatch(torch, qc, q0), "scale_rel_max": bd.rel_max(sc, s0),
                         "dequant_cos": bd.cos(torch, qc.float() * sc, q0.float() * s0)}
            if par[cand]["dequant_cos"] < bd.COS_MIN:
                fail(f"relu2/M={m}/{cand}: {par[cand]}")
        cands = {"cutlass+triton_relu2": chain_cutlass, **{f"{c}+v2": chain_raw(c) for c in raws}}
        emit({"suite": "relu2", "rows": m, "parity": par,
              "timing": bd.interleaved(torch, cands, args.repeats, args.iters)})


# ---------------------------------------------------------------- gemm


def suite_gemm(args, torch, emit, fail) -> None:
    from vllm import _custom_ops as ops

    import spark_ergo.vllm_plugin.prefill_fast_ops_v2 as v2mod

    dev = args.device
    gen = torch.Generator(device=dev).manual_seed(args.seed + 4)
    cutlass = torch.ops._C.cutlass_scaled_mm
    raws = raw_gemms(torch, v2mod)
    for name, (k, n) in GEMM_SHAPES.items():
        for m in args.gemm_rows:
            q_x, s_x, w_t, s_w = gemm_setup(torch, ops, gen, dev, k, n, m, args.sink_gain)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            bufs = {c: torch.empty(m, n, device=dev, dtype=dt) for c, (dt, _) in raws.items()}

            def split(bounds):
                def run():
                    for lo, hi in bounds:
                        cutlass(out[lo:hi], q_x[lo:hi], w_t, s_x[lo:hi], s_w, None)
                return run

            mid = min(m, (m // 2 + 15) // 16 * 16)
            cands = {"cutlass": split([(0, m)])}
            if m > 2048:
                cands["cutlass_split2048"] = split([(0, 2048), (2048, m)])
            cands["cutlass_balanced"] = split([(0, mid), (mid, m)])
            cands["torch_scaled_mm"] = lambda: torch._scaled_mm(q_x, w_t, scale_a=s_x, scale_b=s_w,
                                                                out_dtype=torch.bfloat16, out=out)
            for c, (_, fn) in raws.items():
                cands[c] = lambda c=c, fn=fn: fn(q_x, w_t, bufs[c])
            bf16_raw = next(c for c in raws if c.endswith("bf16"))
            cands[f"{bf16_raw}+mul_postscale"] = lambda: raws[bf16_raw][1](q_x, w_t, bufs[bf16_raw]).mul_(s_x).mul_(s_w)
            cutlass(out, q_x, w_t, s_x, s_w, None)
            ref = out.clone()
            par = {}
            for c in ("torch_scaled_mm", *raws):
                with contextlib.suppress(Exception):
                    cands[c]()
                    got = out if c == "torch_scaled_mm" else scaled(torch, bufs[c], s_x, s_w)
                    par[c] = bd.cos(torch, got, ref)
            timing = bd.interleaved(torch, cands, args.repeats, args.iters)
            emit({"suite": "gemm", "shape": name, "m": m, "k": k, "n": n, "cos_vs_cutlass": par, "timing": timing,
                  "tflops": {c: round(2 * m * k * n / t["median_us"] / 1e6, 1)
                             for c, t in timing.items() if "median_us" in t}})


SUITE_FNS = {"norm": suite_norm, "range": suite_range, "rope": suite_rope, "relu2": suite_relu2, "gemm": suite_gemm}


def main(argv=None) -> int:
    args = parse_args(argv)
    results, failures = [], []

    def emit(row):
        results.append(row)
        print(json.dumps(row), flush=True)

    def fail(msg):
        failures.append(msg)
        emit({"fail": msg})

    suites = SUITES[1:] if args.suite == "all" else tuple(s for s in (args.suite,) if s != "build")
    if not args.skip_build and not build(args, emit):
        fail("build failed or spilled registers")
    # One build serves both wrappers: the v2 library contains v1's kernels unchanged.
    os.environ["SPARK_ERGO_FUSED_NORM_QUANT_V2_LIB"] = str(args.lib)
    os.environ["SPARK_ERGO_FUSED_NORM_QUANT_LIB"] = str(args.lib)
    if suites and not failures:
        import torch

        torch.cuda.set_device(args.device)
        for name in suites:
            try:
                SUITE_FNS[name](args, torch, emit, fail)
            except Exception:
                fail(f"{name}: {traceback.format_exc()[-3000:]}")
    if args.json_out:
        args.json_out.write_text(json.dumps({"results": results, "failures": failures}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
