"""M26: hardware E2M1 (cvt .e2m1x2) in prefill comm v3 / grouped prefill v4, and the residual_norm_fp8_v2 FP8 path.

CPU (run anywhere): a model of cvt.rn.satfinite.e2m1x2 + the -0 clear equals prefill_comm's encoder on every E2M1
boundary and its FP32 neighbours; the nibble bit trick is exhaustive over 16-bit words; the two-step reciprocal
division equals RN(x / s) (exact rational emulation); the Dockerfile / bench builds enable the switch.
SM121 GPU (skips without it): the installed libprefill_comm_v3.so (the Dockerfile's HW build) is bit-exact against
ref_encode_row / ref_decode_row on the boundary sweep and on every code byte.
SPARK_ERGO_M26_BENCH=1 on SM121 with nvcc: builds software and hardware variants and times them (JSON lines):
rowop / final_combine (comm v3), moe.down NVFP4B16E8 (grouped v4, also bit-exact HW vs SW; needs the EXL3 headers),
residual_norm_fp8 v1 (old __fdiv_rn + __stcs) vs v2. Libraries may be given instead of built:
SPARK_ERGO_M26_SW_LIB / SPARK_ERGO_M26_HW_LIB (comm v3).
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from spark_ergo.vllm_plugin import prefill_comm_v3 as pc

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "spark_ergo" / "csrc"
GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
POINTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)  # grid + RNE ties
EXTRA = (1e-45, 1e-40, 1e-30, 2.0 ** -126, 6.5, 7.0, 1e30, 3.4028234663852886e38)


def step32(x: float, n: int) -> float:
    """The FP32 value n representable steps from x (through zero: +0 -> +2^-149, -1 step from +0 -> -2^-149)."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    i = b if b < 0x80000000 else -(b & 0x7FFFFFFF)
    if i == 0 and n < 0:
        i = -1  # skip -0 on the way down; -0 is added explicitly
        n += 1
    i += n
    b = i if i >= 0 else 0x80000000 | -i
    return struct.unpack("<f", struct.pack("<I", b))[0]


def sweep_values() -> list[float]:
    vals = {-0.0, 0.0}
    for p in POINTS + EXTRA:
        for d in range(-3, 4):
            v = step32(p, d)
            if math.isfinite(v):
                vals |= {v, -v}
    return sorted(vals, key=lambda v: (abs(v), math.copysign(1, v)))


def hw_cvt_e2m1(x: float) -> int:
    """cvt.rn.satfinite.e2m1x2.f32 on one value: RNE (ties to the even code), saturating, sign kept (so -0)."""
    sign = 8 if math.copysign(1.0, x) < 0 else 0
    a = abs(x)
    if a >= GRID[-1]:
        return sign | 7
    return sign | min(range(8), key=lambda i: (abs(GRID[i] - a), i & 1))


def clear_neg_zero(w: int) -> int:
    """e2m1_hw.cuh e2m1_clear_neg_zero."""
    return w & ((((w & 0x77777777) + 0x77777777) | 0x77777777) & 0xFFFFFFFF)


def div_rcp_rn_exact(x: Fraction, s: Fraction) -> Fraction:
    """fused_norm_quant_v2.cu div_rcp_rn (magnitude): inv = RN(1/s), q0 = RN(x inv), two FMA remainder steps."""
    rn = pc._rn24
    inv = rn(1 / s)
    q0 = rn(x * inv)
    q1 = rn(rn(x - s * q0) * inv + q0)
    return rn(rn(x - s * q1) * inv + q1)


def _body(src: str, start: str) -> str:
    i = src.index(start)
    j = src.index("{", i)
    depth, k = 1, j + 1
    while depth:
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        k += 1
    return src[i:k]


class HwE2m1ModelTests(unittest.TestCase):
    def test_hw_encode_plus_clear_equals_software_on_every_boundary(self) -> None:
        vals = sweep_values()
        self.assertGreater(len(vals), 250)
        neg_zero = 0
        for x in vals:
            hw = hw_cvt_e2m1(x)
            neg_zero += hw == 8
            self.assertEqual(clear_neg_zero(hw), pc.e2m1_encode(x), x)
        self.assertGreater(neg_zero, 10)  # the clear is load-bearing (-0.0, -tiny, -0.25)
        for tie, code in ((0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6)):
            self.assertEqual((pc.e2m1_encode(tie), pc.e2m1_encode(-tie)), (code, code | 8 if code else 0), tie)

    def test_clear_neg_zero_exhaustive_16_bit_and_random_words(self) -> None:
        def per_nibble(w: int) -> int:
            return sum(((n if n & 7 else 0) << (4 * k)) for k in range(8) for n in [(w >> (4 * k)) & 0xF])

        for w in range(1 << 16):
            self.assertEqual(clear_neg_zero(w), per_nibble(w))
        rng = random.Random(0)
        for w in [0x88888888, 0xFFFFFFFF, 0x80808080] + [rng.getrandbits(32) for _ in range(20000)]:
            self.assertEqual(clear_neg_zero(w), per_nibble(w), hex(w))

    def test_packed_word_matches_nibble_encoder(self) -> None:
        vals = sweep_values()
        rng = random.Random(1)
        for _ in range(3000):
            v = [rng.choice(vals) for _ in range(8)]
            hw = sum(hw_cvt_e2m1(x) << (4 * j) for j, x in enumerate(v))
            self.assertEqual(clear_neg_zero(hw), sum(pc.e2m1_encode(x) << (4 * j) for j, x in enumerate(v)), v)

    def test_decode_values_and_negative_zero(self) -> None:
        for code in range(16):
            want = -GRID[code & 7] if code & 8 else GRID[code & 7]
            got = pc.e2m1_decode(code)
            self.assertEqual((got, math.copysign(1, got)), (want, math.copysign(1, want)), code)


class DivRcpProofTests(unittest.TestCase):
    """div_rcp_rn == __fdiv_rn: exact emulation of every FMA rounding, adversarial and random divisors."""

    def test_two_step_division_is_correctly_rounded(self) -> None:
        rng = random.Random(26)
        min_scale = pc.f32(1.0 / (448.0 * 512.0))
        mants = [1 << 23, (1 << 23) + 1, (1 << 24) - 1, (1 << 24) - 2]
        divisors = [Fraction(min_scale)] + [Fraction(m, 1 << (23 + e)) for m in mants for e in (-3, 0, 7, 17)]
        divisors += [Fraction(rng.randrange(1 << 23, 1 << 24), 1 << (23 + rng.randrange(-4, 18))) for _ in range(60)]
        for s in divisors:
            for _ in range(250):
                if rng.random() < 0.5:  # BF16 numerators, as the kernel's next input
                    x = Fraction(rng.randrange(128, 256), 128) * Fraction(2) ** rng.randrange(-30, 12)
                else:
                    x = pc._rn24(Fraction(rng.randrange(1 << 23, 1 << 24), 1 << 23) * s * rng.randrange(1, 449))
                self.assertEqual(div_rcp_rn_exact(x, s), pc._rn24(x / s), (x, s))

    def test_single_product_is_not_enough(self) -> None:
        y = pc._rn24(Fraction(1, 15))
        self.assertTrue(any(pc._rn24(Fraction(m, 1 << 23) * y) != pc._rn24(Fraction(m, 15 << 23))
                            for m in range(1 << 23, (1 << 23) + 2000)))


class SourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hdr = (CSRC / "e2m1_hw.cuh").read_text()
        self.comm = (CSRC / "prefill_comm_kernels_v3.cu").read_text()
        self.norm = (CSRC / "fused_norm_quant_v2.cu").read_text()
        self.docker = (ROOT / "docker" / "Dockerfile").read_text()

    def test_switch_defaults_off_and_docker_enables_it(self) -> None:
        self.assertIn("#ifndef SPARK_ERGO_HW_E2M1\n#define SPARK_ERGO_HW_E2M1 0\n#endif", self.hdr)
        self.assertIn("return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);", self.hdr)
        for name in ("prefill_comm_kernels_v3.cu", "grouped_prefill_fp8_v3.cu", "grouped_prefill_fp8_v4.cu"):
            self.assertIn('#include "e2m1_hw.cuh"', (CSRC / name).read_text(), name)
        cmds = {m.group(2): m.group(1) for m in re.finditer(r"(nvcc [^;]*?)\"\$src/(\w+\.cu)\"", self.docker, re.S)}
        self.assertIn("-DSPARK_ERGO_HW_E2M1=1", cmds["grouped_prefill_fp8_v4.cu"])
        self.assertIn("-DSPARK_ERGO_HW_E2M1=1", cmds["prefill_comm_kernels_v3.cu"])
        self.assertNotIn("SPARK_ERGO_HW_E2M1", cmds["grouped_prefill_fp8_v3.cu"])  # software A/B baseline
        self.assertIn("-gencode=arch=compute_121a,code=sm_121a", cmds["grouped_prefill_fp8_v4.cu"])  # arch-specific target the cvt needs
        self.assertIn("-gencode=arch=compute_121a,code=sm_121a", cmds["prefill_comm_kernels_v3.cu"])

    def test_every_4bit_codec_goes_through_the_switch(self) -> None:
        self.assertEqual(self.comm.count("= e2m1_encode16(v, inv);"), 3)  # NVFP4B16, NVFP4B16E8, NVFP4B32
        self.assertEqual(len(re.findall(r"^\s+e2m1_decode16\(", self.comm, re.M)), 3)
        sw = self.comm[self.comm.index("#if !SPARK_ERGO_HW_E2M1"):self.comm.index("#endif", self.comm.index("#if !SPARK_ERGO_HW_E2M1"))]
        outside = self.comm.replace(sw, "")
        self.assertEqual(len(re.findall(r"\be2m1_(encode|decode)\(", outside)), 2)  # only the software #else bodies

    def test_store_helpers_stay_shared_by_v3_and_v4(self) -> None:
        v3 = (CSRC / "grouped_prefill_fp8_v3.cu").read_text()
        v4 = (CSRC / "grouped_prefill_fp8_v4.cu").read_text()
        body = _body(v4, "__device__ __forceinline__ void store_nvfp4b16e8_warp(")
        self.assertEqual(body, _body(v3, "__device__ __forceinline__ void store_nvfp4b16e8_warp("))
        self.assertIn("#if SPARK_ERGO_HW_E2M1\n    const uint32_t code = e2m1_pack4_hw(", body)

    def test_residual_norm_fp8_path(self) -> None:
        body = _body(self.norm, "__global__ __launch_bounds__(THREADS) void residual_norm_fp8_v2_kernel(")
        fp8 = re.sub(r"//[^\n]*", "", body[body.index("if (a.next_fp8 != nullptr)"):body.index("if constexpr (ROT)")])
        self.assertNotIn("__fdiv_rn(f[j]", fp8)
        self.assertEqual(fp8.count("__frcp_rn(scale)"), 1)
        self.assertIn("div_rcp_rn(f[j], scale, inv)", fp8)
        self.assertNotIn("__stcs", fp8)  # next_fp8 stays in L2 for wqkv / shared_up
        self.assertIn("return copysignf(__fmaf_rn(__fmaf_rn(-s, q1, x), inv, q1), x);", self.norm)

    def test_bench_builds_match_the_dockerfile(self) -> None:
        from scripts import bench_grouped_prefill_v4 as g4  # importable without torch

        self.assertEqual(g4.HW_E2M1_DEFINE, "SPARK_ERGO_HW_E2M1=1")
        bench = (ROOT / "scripts" / "bench_prefill_comm_v3.py").read_text()
        self.assertIn('f"-DSPARK_ERGO_HW_E2M1={hw_e2m1}"', bench)
        self.assertIn("hw_e2m1: int = 1", bench)


# ------------------------------------------------------------------------------------------------- GPU

def _require_sm121():
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("torch not installed locally")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
        raise unittest.SkipTest("SM121 is required")
    return torch


class CudaHwE2m1Tests(unittest.TestCase):
    H = 8192

    def setUp(self) -> None:
        self.torch = _require_sm121()
        try:
            pc._lib()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.dev = self.torch.device("cuda", 0)

    def _sweep_scales(self, fmt: int):
        """Per-column w_scale: every 32-block starts with a +-6 pin (scale 1, so codes are e2m1(x) directly)."""
        vals = sweep_values()
        cols, k = [], 0
        while len(cols) < self.H:
            if len(cols) % 32 == 0:
                cols.append(6.0 if (len(cols) // 32) % 2 == 0 else -6.0)
            else:
                cols.append(vals[k % len(vals)])
                k += 1
        return cols

    def test_encode_boundary_sweep_bitwise(self) -> None:
        torch = self.torch
        cols = self._sweep_scales(pc.NVFP4B32)
        small = [c if abs(c) <= 6.0 else 1.0 for c in cols]  # scale-1 blocks: every code straight from the cvt
        x = torch.ones((2, self.H), dtype=torch.bfloat16, device=self.dev)
        xs = torch.ones(2, device=self.dev)
        for ws_vals in (small, cols):
            ws = torch.tensor(ws_vals, dtype=torch.float32, device=self.dev)
            want_vals = pc.ref_scaled_values([1.0] * self.H, 1.0, ws_vals)
            for fmt in (pc.NVFP4B32, pc.NVFP4B16E8):
                with self.subTest(fmt=pc.FORMAT_NAMES[fmt], big=ws_vals is cols):
                    out = torch.empty((2, pc.row_bytes(fmt, self.H)), dtype=torch.uint8, device=self.dev)
                    pc.pack_scaled_bf16(x, xs, ws, out, fmt)
                    want = torch.tensor(list(pc.ref_encode_row(fmt, want_vals)), dtype=torch.uint8)
                    self.assertTrue(torch.equal(out[0].cpu(), want) and torch.equal(out[1].cpu(), want))

    def _code_rows(self, fmt: int, rows: int, h: int, seed: int):
        """Rows whose code bytes cover all 256 values; valid (non-NaN) scales."""
        g = random.Random(seed)
        data = []
        for r in range(rows):
            b = bytearray(pc.row_bytes(fmt, h))
            for i in range(h // 2):
                b[i] = (i + 37 * r) & 0xFF
            if fmt == pc.NVFP4B32:
                for k in range(h // 32):
                    struct.pack_into("<e", b, h // 2 + 2 * k, g.choice((1.0, 0.5, 3.0, 0.0999755859375, 1024.0)))
            else:
                for k in range(h // 16):
                    b[h // 2 + k] = g.randrange(0x7F)
                if fmt == pc.NVFP4B16E8:
                    for k in range(h // 128):
                        b[h // 2 + h // 16 + k] = g.randrange(100, 141)
                else:
                    struct.pack_into("<f", b, h // 2 + h // 16, pc.f32(g.uniform(0.01, 10.0)))
            data.append(list(b))
        return self.torch.tensor(data, dtype=self.torch.uint8)

    def test_decode_every_code_byte_bitwise(self) -> None:
        torch = self.torch
        h = 1024
        for fmt in (pc.NVFP4B16, pc.NVFP4B16E8, pc.NVFP4B32):
            with self.subTest(fmt=pc.FORMAT_NAMES[fmt]):
                a, b = self._code_rows(fmt, 4, h, 1), self._code_rows(fmt, 4, h, 2)
                da = [pc.ref_decode_row(fmt, bytes(r.tolist()), h) for r in a]
                db = [pc.ref_decode_row(fmt, bytes(r.tolist()), h) for r in b]
                un = torch.empty((4, h), dtype=torch.bfloat16, device=self.dev)
                pc.unpack_bf16(un, a.to(self.dev), h, fmt)
                self.assertTrue(torch.equal(un.cpu().view(torch.int16), torch.tensor(da).bfloat16().view(torch.int16)))
                out = a.to(self.dev)
                pc.ring_add(out, out, b.to(self.dev), h, fmt)  # HW decode + HW encode, in place
                want = [list(pc.ref_encode_row(fmt, pc.ref_add(x, y))) for x, y in zip(da, db)]
                self.assertTrue(torch.equal(out.cpu(), torch.tensor(want, dtype=torch.uint8)))


# ----------------------------------------------------------------------------------------------- bench

@unittest.skipUnless(os.environ.get("SPARK_ERGO_M26_BENCH") == "1", "set SPARK_ERGO_M26_BENCH=1 (GB10 microbench)")
class M26Bench(unittest.TestCase):
    ITERS, REPEATS = 20, 6

    def setUp(self) -> None:
        self.torch = _require_sm121()
        self.dev = self.torch.device("cuda", 0)
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        from scripts import bench_grouped_prefill_v2 as v2b

        self.v2b = v2b
        self.tmp = Path(tempfile.mkdtemp(prefix="m26_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _comm_libs(self) -> dict:
        import bench_prefill_comm_v3 as b3

        paths = {}
        for name, hw in (("sw", 0), ("hw", 1)):
            env = os.environ.get(f"SPARK_ERGO_M26_{name.upper()}_LIB")
            if env:
                paths[name] = Path(env)
                continue
            if shutil.which("nvcc") is None:
                self.skipTest("nvcc not found and SPARK_ERGO_M26_SW_LIB / _HW_LIB not set")
            paths[name] = self.tmp / f"libprefill_comm_v3_{name}.so"
            self.assertFalse(b3.build(paths[name], "sm_121a", None, hw), f"ptxas spill in the {name} build")
        orig = pc._lib
        self.addCleanup(setattr, pc, "_lib", orig)
        libs = {}
        for name, path in paths.items():
            with mock.patch.dict(os.environ, {"SPARK_ERGO_PREFILL_COMM_V3_LIB": str(path)}):
                orig.cache_clear()
                libs[name] = orig()
        orig.cache_clear()
        return libs

    def _ab(self, label: str, libs: dict, run, outputs) -> None:
        """Same inputs through each library: bytes must match, then 0/1/0/1 timing."""
        torch = self.torch
        got = {}
        for name, lib in libs.items():
            pc._lib = lambda lib=lib: lib
            run()
            got[name] = [t.clone() for t in outputs]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(got["sw"], got["hw"])), label)

        def op(lib):
            def f():
                pc._lib = lambda: lib
                run()
            return f

        ms = self.v2b.interleaved(torch, {n: op(lib) for n, lib in libs.items()}, self.ITERS, self.REPEATS)
        self.v2b.emit({"m26_bench": label, "ms": ms, "speedup_hw": round(ms["sw"] / ms["hw"], 3), "bit_exact": True})

    def test_comm_v3_rowop_and_combine(self) -> None:
        torch = self.torch
        libs = self._comm_libs()
        h, rows, ol = 8192, int(os.environ.get("SPARK_ERGO_M26_ROWS", "6156")), (2094,)  # 2736 x 9 slots / 4
        g = torch.Generator(device=self.dev).manual_seed(26)
        x = (torch.randn((rows, h), generator=g, device=self.dev) * 0.05).bfloat16()
        y = (torch.randn((rows, h), generator=g, device=self.dev) * 0.05).bfloat16()
        x[:, ol[0]] = 40.0
        rb = lambda f: pc.row_bytes(f, h, len(ol))  # noqa: E731
        buf = lambda f: torch.empty((rows, rb(f)), dtype=torch.uint8, device=self.dev)  # noqa: E731
        pc._lib = lambda: libs["sw"]
        v1 = buf(pc.FP8B128)  # the MoE epilogue's v1 local pack (no side band)
        pc.pack_bf16(y, v1, pc.FP8B128)
        for fmt in (pc.NVFP4B16E8, pc.NVFP4B16):
            name = pc.FORMAT_NAMES[fmt]
            a, b, o = buf(fmt), buf(fmt), buf(fmt)
            pc.pack_bf16(y, b, fmt, outliers=ol)
            self._ab(f"pack_bf16->{name}", libs, lambda: pc.pack_bf16(x, a, fmt, outliers=ol), [a])
            self._ab(f"rowop {name}+{name}->{name}", libs, lambda: pc.ring_add(o, a, b, h, fmt, outliers=ol), [o])
            self._ab(f"rowop fp8b128+{name}->{name}", libs,
                     lambda: pc.ring_add(o, v1, b, h, fmt, pc.FP8B128, outliers=ol), [o])
            un = torch.empty((rows, h), dtype=torch.bfloat16, device=self.dev)
            self._ab(f"rowop {name}+{name}->bf16", libs, lambda: pc.unpack_bf16(un, a, h, fmt, b, outliers=ol), [un])
        # final_combine_kernel, homogeneous NVFP4B16E8 (stream 21's last hop): T/4 rows x (top_k + 1) slots.
        crow, top_k, fmt = rows // 9, 8, pc.NVFP4B16E8
        pa = torch.empty((crow, top_k + 1, rb(fmt)), dtype=torch.uint8, device=self.dev)
        pb = torch.empty_like(pa)
        pc._lib = lambda: libs["sw"]
        pc.pack_bf16(x[:crow * (top_k + 1)], pa.view(-1, rb(fmt)), fmt, outliers=ol)
        pc.pack_bf16(y[:crow * (top_k + 1)], pb.view(-1, rb(fmt)), fmt, outliers=ol)
        ids = torch.randint(0, 64, (crow, top_k), generator=g, device=self.dev, dtype=torch.int32)
        es = 1 + 0.1 * torch.randn((64, h), generator=g, device=self.dev)
        ss = 1 + 0.1 * torch.randn((h,), generator=g, device=self.dev)
        w = torch.rand((crow, top_k), generator=g, device=self.dev)
        out = torch.empty((crow, h), dtype=torch.bfloat16, device=self.dev)
        self._ab("final_combine nvfp4b16e8", libs,
                 lambda: pc.final_rmsnorm_combine_v3(out, pa, pb, es, ss, ids, w, crow, 1e-6, h, fmt, fmt, outliers=ol),
                 [out])

    def test_residual_norm_fp8_v1_vs_v2(self) -> None:
        """v1 = the pre-M26 arithmetic (__fdiv_rn, __stcs next_fp8), v2 = div_rcp_rn + L2-resident store."""
        import importlib

        torch = self.torch
        try:
            from vllm import _custom_ops  # noqa: F401
        except ImportError:
            self.skipTest("vLLM not installed")
        mod = importlib.import_module("spark_ergo.vllm_plugin.prefill_fast_ops_v2")
        try:
            mod._lib()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        path = next(p for p in mod.lib_candidates() if p.is_file())
        with mock.patch.dict(os.environ, {"SPARK_ERGO_FUSED_NORM_QUANT_LIB": str(path)}):
            v1 = importlib.import_module("spark_ergo.vllm_plugin.prefill_fast_ops")
            v1._lib.cache_clear()
            v1._lib()
        h, m = 8192, int(os.environ.get("SPARK_ERGO_M26_NORM_ROWS", "2736"))
        g = torch.Generator(device=self.dev).manual_seed(5)
        bc = torch.sigmoid(torch.randn(h, generator=g, device=self.dev))
        branch = (torch.randn((m, h), generator=g, device=self.dev) * 0.8).bfloat16()
        args = [branch, torch.randn((m, h), generator=g, device=self.dev) * 4,
                1 + 0.1 * torch.randn(h, generator=g, device=self.dev), bc, torch.sqrt(1 - bc * bc),
                1 + 0.1 * torch.randn(h, generator=g, device=self.dev), 1e-6]
        bufs = {}
        for name, fn in (("v1", v1.fused_residual_norm_fp8), ("v2", mod.fused_residual_norm_fp8_v2)):
            bufs[name] = fn(*args, want_bf16=False)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(bufs["v1"], bufs["v2"]) if a is not None))
        consumer = torch.empty((m, h), dtype=torch.uint8, device=self.dev)
        ops = {}
        for name, fn in (("v1", v1.fused_residual_norm_fp8), ("v2", mod.fused_residual_norm_fp8_v2)):
            r, _, q, s = bufs[name][:4]
            kw = dict(residual_out=r, next_fp8=q, next_scale=s, want_bf16=False)
            ops[name] = lambda fn=fn, kw=kw: fn(*args, **kw)
            ops[name + "+read"] = lambda fn=fn, kw=kw, q=q: (fn(*args, **kw), consumer.copy_(q.view(torch.uint8)))
        ms = self.v2b.interleaved(torch, ops, self.ITERS, self.REPEATS)
        self.v2b.emit({"m26_bench": "residual_norm_fp8 v1 vs v2", "rows": m, "ms": ms,
                       "speedup_v2": round(ms["v1"] / ms["v2"], 3),
                       "speedup_v2_with_consumer": round(ms["v1+read"] / ms["v2+read"], 3)})

    def test_moe_down_nvfp4b16e8_hw_vs_sw(self) -> None:
        torch = self.torch
        from scripts import bench_grouped_prefill_v4 as g4

        if shutil.which("nvcc") is None or not self.v2b.EXL3_EXT.exists():
            self.skipTest("needs nvcc and the EXL3 extension headers (run inside the spark-ergo image)")
        libs = {}
        for name, hw in (("sw", ()), ("hw", (g4.HW_E2M1_DEFINE,))):
            path = self.tmp / f"libgrouped_prefill_fp8_v4_{name}.so"
            self.assertTrue(g4.build_checked(g4.V4_SRC, path, self.v2b.EXL3_EXT, (f"SPARK_ERGO_V4_STAGES={g4.STAGES}",) + hw))
            libs[name] = self.v2b.load_lib(path, g4.V4_SIGNATURES)
        wargs = types.SimpleNamespace(layer_file=None, layer=5, experts=256, hidden=8192, inter=1024, seed=427)
        w = self.v2b.make_weights(torch, wargs, self.dev, True)
        sh = g4.SHARED_UP_SUH if g4.suh_shared(torch, libs["hw"], w, self.dev) else 0
        rows, top_k = int(os.environ.get("SPARK_ERGO_M26_MOE_ROWS", "2736")), 8
        x = (torch.randn((rows, w["hidden"]), device=self.dev, dtype=torch.bfloat16) * 0.25).contiguous()
        ids = self.v2b.zipf_topk_ids(torch, rows, top_k, w["experts"], 0.5, 427 + rows, self.dev)
        ol = torch.tensor([2094], dtype=torch.int32, device=self.dev)
        flags, max_rows = g4.VARIANTS["v4_n512"]
        packs, paths = {}, {}
        for name, lib in libs.items():
            paths[name] = g4.V4Path(torch, lib, w, rows, top_k, flags | sh, max_rows)
            packs[name] = torch.zeros((rows, top_k + 1, g4.row_bytes(g4.OUT_NVFP4B16E8, w["hidden"], 1)),
                                      dtype=torch.uint8, device=self.dev)
            paths[name](x, ids, packs[name], out_fmt=g4.OUT_NVFP4B16E8, outliers=ol)
        exact = bool(torch.equal(packs["sw"][:, 1:], packs["hw"][:, 1:]))
        ops = {n: (lambda p=p, o=packs[n]: p(x, ids, o, g4.STAGE_DOWN, g4.OUT_NVFP4B16E8, ol)) for n, p in paths.items()}
        ms = self.v2b.interleaved(torch, ops, 5, self.REPEATS)
        self.v2b.emit({"m26_bench": "moe.down nvfp4b16e8 v4_n512", "rows": rows, "ms": ms,
                       "speedup_hw": round(ms["sw"] / ms["hw"], 3), "bit_exact": exact})
        self.assertTrue(exact)


if __name__ == "__main__":
    unittest.main()
