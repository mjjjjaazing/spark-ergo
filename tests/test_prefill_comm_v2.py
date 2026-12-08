"""Prefill comm v2: wire-format reference codec (runs anywhere) and SM121 CUDA parity (skips without it)."""

from __future__ import annotations

import math
import os
import random
import re
import unittest
from pathlib import Path
from unittest import mock

from spark_ergo.vllm_plugin import prefill_comm_v2 as pc

SRC = Path(__file__).resolve().parents[1] / "spark_ergo" / "csrc" / "prefill_comm_kernels.cu"


def _gauss_row(h: int, seed: int, scale: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    return [pc.f32(scale * rng.gauss(0.0, 1.0)) for _ in range(h)]


def _rel(ref, got) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, got)) / sum(a * a for a in ref))


class LayoutTests(unittest.TestCase):
    def test_row_bytes(self) -> None:
        want = {pc.FP8B128: 8448, pc.FP8B128H: 8320, pc.INT6B64: 6400, pc.NVFP4B16: 4624}
        for fmt, rb in want.items():
            self.assertEqual(pc.row_bytes(fmt, 8192), rb)
            self.assertEqual(pc.row_bytes(fmt, 8192, 1), rb + (0 if fmt == pc.FP8B128 else pc.SIDEBAND_BYTES))
            for h in (1024, 2048, 8192):
                self.assertEqual(pc.row_bytes(fmt, h, 3) % 16, 0, (fmt, h))
        self.assertEqual(pc.row_bytes(pc.BF16, 8192), 16384)

    def test_env_parsing(self) -> None:
        self.assertIsNone(pc.parse_format(None))
        self.assertIsNone(pc.parse_format("bf16"))
        self.assertEqual(pc.parse_format("INT6B64"), pc.INT6B64)
        with self.assertRaises(ValueError):
            pc.parse_format("int4")
        self.assertEqual(pc.wire_from_env("X", {"X": "nvfp4b16"}), pc.NVFP4B16)
        self.assertEqual(pc.outliers_from_env(8192, {"SPARK_ERGO_RING_OUTLIERS": "2094, 17"}), (2094, 17))
        self.assertEqual(pc.outliers_from_env(8192, {}), ())
        for bad in ("8192", "1,1", ",".join(str(i) for i in range(9))):
            with self.assertRaises(ValueError):
                pc.outliers_from_env(8192, {"SPARK_ERGO_RING_OUTLIERS": bad})

    def test_nccl_sweep_is_one_factor_at_a_time(self) -> None:
        runs = pc.nccl_sweep_matrix()
        base = runs[0]
        self.assertEqual(base, pc.NCCL_SWEEP_BASE)
        for run in runs[1:]:
            changed = {k for k in run if run.get(k) != base.get(k)}
            self.assertTrue(changed and any(set(axis.split("+")) == changed for axis in pc.NCCL_SWEEP_AXES), run)


class ScalarCodecTests(unittest.TestCase):
    def test_e4m3_encode_inverts_decode(self) -> None:
        for b in range(256):
            if b & 0x7F == 0x7F:
                continue  # NaN
            self.assertEqual(pc.e4m3_encode(pc.E4M3[b]), b, hex(b))

    def test_e4m3_rounding(self) -> None:
        self.assertEqual(pc.e4m3_encode(1.0625), 0x38)   # tie -> even mantissa (1.0)
        self.assertEqual(pc.e4m3_encode(1.1875), 0x3A)   # tie -> even mantissa (1.25)
        self.assertEqual(pc.e4m3_encode(2.0 ** -10), 0)  # half the smallest subnormal -> 0
        self.assertEqual(pc.e4m3_encode(-1e-30), 0x80)   # sign survives underflow
        for big in (448.0, 460.0, 464.0, 1e6):
            self.assertEqual(pc.e4m3_encode(big), 0x7E)
            self.assertEqual(pc.e4m3_encode(-big), 0xFE)

    def test_e2m1(self) -> None:
        for c in range(16):
            if c != 8:
                self.assertEqual(pc.e2m1_encode(pc.e2m1_decode(c)), c)
        ties = {0.25: 0, 0.75: 2, 1.25: 2, 1.75: 4, 2.5: 4, 3.5: 6, 5.0: 6, 7.0: 7, -0.1: 0, -0.3: 9}
        for x, c in ties.items():
            self.assertEqual(pc.e2m1_encode(x), c, x)

    def test_f16_bf16(self) -> None:
        self.assertEqual(pc.f16(1e9), 65504.0)
        self.assertEqual(pc.bf16(1.0 + 2 ** -8), 1.0)            # tie -> even
        self.assertEqual(pc.bf16(1.0 + 3 * 2 ** -8), 1.0 + 2 ** -6)


class RowCodecTests(unittest.TestCase):
    H = 1024

    def test_roundtrip_error_and_zero_rows(self) -> None:
        bounds = {pc.FP8B128: 0.035, pc.FP8B128H: 0.035, pc.INT6B64: 0.03, pc.NVFP4B16: 0.12}
        x = _gauss_row(self.H, 1, 3.0)
        for fmt, bound in bounds.items():
            data = pc.ref_encode_row(fmt, x)
            self.assertEqual(len(data), pc.row_bytes(fmt, self.H))
            self.assertLess(_rel(x, pc.ref_decode_row(fmt, data, self.H)), bound, pc.FORMAT_NAMES[fmt])
            self.assertEqual(pc.ref_decode_row(fmt, pc.ref_encode_row(fmt, [0.0] * self.H), self.H), [0.0] * self.H)
            # All-zero bytes (the padded rows of the wo AllReduce) decode to zero in every format.
            self.assertTrue(all(v == 0 for v in pc.ref_decode_row(fmt, bytes(pc.row_bytes(fmt, self.H)), self.H)))

    def test_sideband_is_exact_and_leaves_the_block_amax(self) -> None:
        x = _gauss_row(self.H, 2)
        x[300] = pc.f32(1234.5678)
        for fmt in (pc.FP8B128H, pc.INT6B64, pc.NVFP4B16):
            plain = pc.ref_decode_row(fmt, pc.ref_encode_row(fmt, x), self.H)
            side = pc.ref_decode_row(fmt, pc.ref_encode_row(fmt, x, (300,)), self.H, (300,))
            self.assertEqual(side[300], x[300])
            blk = pc.BLOCK[fmt]
            lo = 300 // blk * blk
            others = [i for i in range(lo, lo + blk) if i != 300]
            err_plain = sum((plain[i] - x[i]) ** 2 for i in others)
            err_side = sum((side[i] - x[i]) ** 2 for i in others)
            self.assertLess(err_side, err_plain, pc.FORMAT_NAMES[fmt])

    def test_three_hop_ring_error_ordering(self) -> None:
        rows = pc.ergo_like_rows(1, self.H, seed=3, sink=300)
        parts = rows[0]
        ref = [pc.f32(sum(p[i] for p in parts)) for i in range(self.H)]
        err = {}
        for fmt, ol in ((pc.FP8B128, ()), (pc.INT6B64, ()), (pc.INT6B64, (300,)), (pc.NVFP4B16, ())):
            err[(fmt, ol)] = pc.error_stats(ref, pc.ref_ring_shard(parts, fmt, pc.FP8B128, ol), (300,))["rel_l2_ex"]
        self.assertLess(err[(pc.FP8B128, ())], err[(pc.INT6B64, (300,))])
        self.assertLess(err[(pc.INT6B64, (300,))], err[(pc.INT6B64, ())])
        self.assertLess(err[(pc.INT6B64, ())], err[(pc.NVFP4B16, ())])
        self.assertLess(err[(pc.FP8B128, ())], 0.05)


class SourceConsistencyTests(unittest.TestCase):
    """The CUDA file and the Python reference must agree on every constant and on the launch table."""

    def setUp(self) -> None:
        self.src = SRC.read_text()

    def test_constants(self) -> None:
        for name, value in (("FP8B128", 0), ("FP8B128H", 1), ("INT6B64", 2), ("NVFP4B16", 3), ("BF16", 8)):
            self.assertRegex(self.src, rf"\b{name} = {value}\b")
            self.assertEqual(getattr(pc, name), value)
        self.assertIn(f"MAX_OUTLIERS = {pc.MAX_OUTLIERS};", self.src)
        self.assertIn("FP8_AMAX_DIV = 240.0f", self.src)
        self.assertIn("INT6_QMAX = 31.0f", self.src)
        self.assertIn("NVFP4_ROW_DIV = 2688.0f", self.src)
        self.assertEqual(pc.FP8_AMAX_DIV, 240.0)
        self.assertEqual(pc.NVFP4_ROW_DIV, 2688.0)

    def test_launch_table_covers_python_paths(self) -> None:
        names = {"FP8B128": 0, "FP8B128H": 1, "INT6B64": 2, "NVFP4B16": 3, "BF16": 8, "NONE": -1}
        combos = {tuple(names[t] for t in m) for m in re.findall(r"X\((\w+), (\w+), (\w+)\)", self.src)
                  if all(t in names for t in m)}
        wires = (pc.FP8B128, pc.FP8B128H, pc.INT6B64, pc.NVFP4B16)
        need = {(pc.BF16, pc.NONE, f) for f in wires}                                  # pack
        need |= {(f, f, f) for f in wires} | {(f, pc.NONE, pc.BF16) for f in wires}   # add, unpack
        need |= {(pc.FP8B128, pc.NONE, f) for f in wires[1:]}                          # transcode
        need |= {(pc.FP8B128, f, f) for f in wires[1:]}                                # mixed add
        need |= {(f, f, pc.BF16) for f in wires} | {(pc.FP8B128, f, pc.BF16) for f in wires[1:]}
        self.assertEqual(need - combos, set())


def _require_sm121():
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("torch not installed locally")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
        raise unittest.SkipTest("SM121 is required")
    try:
        pc._lib()
    except RuntimeError as exc:
        raise unittest.SkipTest(str(exc))
    return torch


class CudaParityTests(unittest.TestCase):
    """Bitwise CUDA == reference codec; v2 == v1 where the math is the same."""

    H = 1024

    def setUp(self) -> None:
        self.torch = _require_sm121()
        self.dev = self.torch.device("cuda", 0)

    def _ref(self, fmt, rows, outl=()):
        return self.torch.tensor([list(pc.ref_encode_row(fmt, r, outl)) for r in rows], dtype=self.torch.uint8)

    def test_pack_add_transcode_unpack_bitwise(self) -> None:
        torch = self.torch
        g = torch.Generator().manual_seed(0)
        x = (torch.randn((4, self.H), generator=g) * torch.logspace(-3, 2, self.H)).bfloat16()
        x[1, 77] = 3000.0
        x[2, :128] = 0.0
        y = (torch.randn((4, self.H), generator=g) * 3).bfloat16()
        xs, ys = x.float().tolist(), y.float().tolist()
        for fmt in (pc.FP8B128, pc.FP8B128H, pc.INT6B64, pc.NVFP4B16):
            for outl in ((), (77, 500)):
                if outl and fmt == pc.FP8B128:
                    continue
                with self.subTest(fmt=pc.FORMAT_NAMES[fmt], outliers=outl):
                    rb = pc.row_bytes(fmt, self.H, len(outl))
                    got = torch.empty((4, rb), dtype=torch.uint8, device=self.dev)
                    pc.pack_bf16(x.to(self.dev), got, fmt, outliers=outl)
                    ref_x, ref_y = self._ref(fmt, xs, outl), self._ref(fmt, ys, outl)
                    self.assertTrue(torch.equal(got.cpu(), ref_x))
                    dec = [pc.ref_decode_row(fmt, bytes(r.tolist()), self.H, outl) for r in ref_x]
                    dec_y = [pc.ref_decode_row(fmt, bytes(r.tolist()), self.H, outl) for r in ref_y]
                    out = ref_x.to(self.dev)
                    pc.ring_add(out, out, ref_y.to(self.dev), self.H, fmt, outliers=outl)  # in place
                    self.assertTrue(torch.equal(out.cpu(), self._ref(fmt, [pc.ref_add(a, b) for a, b in zip(dec, dec_y)], outl)))
                    un = torch.empty((4, self.H), dtype=torch.bfloat16, device=self.dev)
                    pc.unpack_bf16(un, ref_x.to(self.dev), self.H, fmt, outliers=outl)
                    self.assertTrue(torch.equal(un.cpu(), torch.tensor(dec).bfloat16()))
                    if fmt != pc.FP8B128:
                        v1 = self._ref(pc.FP8B128, ys)
                        dec_v1 = [pc.ref_decode_row(pc.FP8B128, bytes(r.tolist()), self.H) for r in v1]
                        tx = torch.empty_like(got)
                        pc.ring_add(tx, v1.to(self.dev), None, self.H, fmt, pc.FP8B128, outliers=outl)
                        self.assertTrue(torch.equal(tx.cpu(), self._ref(fmt, dec_v1, outl)))
                        pc.ring_add(tx, v1.to(self.dev), ref_x.to(self.dev), self.H, fmt, pc.FP8B128, outliers=outl)
                        self.assertTrue(torch.equal(tx.cpu(), self._ref(fmt, [pc.ref_add(a, b) for a, b in zip(dec_v1, dec)], outl)))

    def _combine_inputs(self, rows, top_k=8, experts=16):
        torch = self.torch
        g = torch.Generator().manual_seed(1)
        rb = pc.row_bytes(pc.FP8B128, self.H)
        a = torch.empty((rows, top_k + 1, rb), dtype=torch.uint8, device=self.dev)
        b = torch.empty_like(a)
        for t in (a, b):
            pc.pack_bf16(torch.randn((rows * (top_k + 1), self.H), generator=g).bfloat16().to(self.dev),
                         t.view(-1, rb), pc.FP8B128)
        ids = torch.randint(0, experts, (rows, top_k), generator=g, dtype=torch.int32)
        ids[1, 3] = -1
        es = (1 + 0.1 * torch.randn((experts, self.H), generator=g)).bfloat16().float()
        ss = (1 + 0.1 * torch.randn((self.H,), generator=g)).bfloat16().float()
        w = torch.rand((rows, top_k), generator=g)
        return a, b, es.to(self.dev), ss.to(self.dev), ids.to(self.dev), w.to(self.dev)

    def test_final_combine_matches_v1_and_packs_the_allgather_row(self) -> None:
        torch = self.torch
        from spark_ergo.vllm_plugin import grouped_prefill as gp

        rows = 6
        a, b, es, ss, ids, w = self._combine_inputs(rows)
        v1 = torch.empty((rows, self.H), dtype=torch.bfloat16, device=self.dev)
        try:
            gp.fp8_b128_final_rmsnorm_combine(v1, a, b, es, ss, ids, w, rows - 1, 1e-6)
        except RuntimeError as exc:
            self.skipTest(str(exc))
        v2 = torch.empty_like(v1)
        pc.final_rmsnorm_combine_v2(v2, a, b, es, ss, ids, w, rows - 1, 1e-6, self.H)
        self.assertTrue(torch.equal(v2[rows - 1], torch.zeros_like(v2[rows - 1])))
        # Same math, different sum(v^2) order: a 1-ulp inv_rms change can flip a bf16 rounding.
        rms = v1.float().pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
        self.assertLessEqual(((v1.float() - v2.float()).abs() / rms).max().item(), 2.0 ** -6)
        self.assertGreaterEqual((v1 == v2).float().mean().item(), 0.99)
        v3 = torch.empty_like(v1)
        pc.final_rmsnorm_combine_v2(v3, a, b, es.bfloat16(), ss.bfloat16(), ids, w, rows - 1, 1e-6, self.H,
                                    scale_bf16=True)
        self.assertTrue(torch.equal(v2, v3))  # bf16-exact scales: identical result
        for fmt in (pc.FP8B128, pc.FP8B128H):
            packed = torch.empty((rows, pc.row_bytes(fmt, self.H)), dtype=torch.uint8, device=self.dev)
            pc.final_rmsnorm_combine_v2(None, a, b, es, ss, ids, w, rows - 1, 1e-6, self.H, out_pack=packed,
                                        fmt_out=fmt)
            self.assertTrue(torch.equal(packed.cpu(), self._ref(fmt, v2.float().tolist())))

    def test_v2_add_matches_v1_add(self) -> None:
        torch = self.torch
        from spark_ergo.vllm_plugin import grouped_prefill as gp

        a, b, *_ = self._combine_inputs(32)
        d1, d2 = a.clone(), a.clone()
        try:
            gp.fp8_b128_add_inplace(d1, b, self.H)
        except RuntimeError as exc:
            self.skipTest(str(exc))
        pc.ring_add(d2, d2, b, self.H, pc.FP8B128)
        # v1 may contract dequant-mul + add into one FMA; v2 rounds both, like the reference.
        self.assertGreaterEqual((d1 == d2).float().mean().item(), 0.999)

    def test_grid_cap_gives_identical_bytes(self) -> None:
        torch = self.torch
        x = torch.randn((300, self.H), device=self.dev).bfloat16()
        outs = []
        for cap in ("0", "7"):
            with mock.patch.dict(os.environ, {"SPARK_ERGO_RING_V2_MAX_CTAS": cap}):
                o = torch.empty((300, pc.row_bytes(pc.NVFP4B16, self.H)), dtype=torch.uint8, device=self.dev)
                pc.pack_bf16(x, o, pc.NVFP4B16)
                outs.append(o)
        self.assertTrue(torch.equal(*outs))


if __name__ == "__main__":
    unittest.main()
