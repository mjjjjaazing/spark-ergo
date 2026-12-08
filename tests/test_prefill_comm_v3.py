"""Prefill comm v3: NVFP4B16E8 / NVFP4B32 reference codecs, call-free arithmetic proofs, env parsing, CUDA source
consistency (all run anywhere) and SM121 CUDA parity (skips without it)."""

from __future__ import annotations

import os
import random
import re
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from spark_ergo.vllm_plugin import prefill_comm_v2 as v2
from spark_ergo.vllm_plugin import prefill_comm_v3 as pc

SRC = Path(__file__).resolve().parents[1] / "spark_ergo" / "csrc" / "prefill_comm_kernels_v3.cu"


def _gauss_row(h: int, seed: int, scale: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    return [pc.f32(scale * rng.gauss(0.0, 1.0)) for _ in range(h)]


class LayoutAndEnvTests(unittest.TestCase):
    def test_row_bytes(self) -> None:
        self.assertEqual(pc.row_bytes(pc.NVFP4B32, 8192), 4608)
        self.assertEqual(pc.row_bytes(pc.NVFP4B32, 8192, 1), 4640)
        self.assertEqual(pc.row_bytes(pc.NVFP4B16E8, 8192), 4672)
        self.assertEqual(pc.row_bytes(pc.NVFP4B16E8, 8192, 1), 4704)
        self.assertEqual(pc.row_bytes(pc.NVFP4B16E8, 1024), 592)  # 584 + 8 zero pad bytes
        for fmt in pc.WIRES:
            for h in range(1024, 8193, 1024):
                for n in (0, 3):
                    self.assertEqual(pc.row_bytes(fmt, h, n) % 16, 0, (fmt, h, n))
                    if fmt not in (pc.NVFP4B16E8, pc.NVFP4B32):
                        self.assertEqual(pc.row_bytes(fmt, h, n), v2.row_bytes(fmt, h, n))

    def test_env_parsing(self) -> None:
        self.assertEqual(pc.parse_format("NVFP4B32"), pc.NVFP4B32)
        self.assertIsNone(pc.parse_format("bf16"))
        self.assertEqual(pc.wire_from_env("X", {"X": "nvfp4b32"}), pc.NVFP4B32)
        self.assertEqual(pc.wire_from_env("X", {"X": "nvfp4b16e8"}), pc.NVFP4B16E8)
        modes = {"0": "off", "": "off", "1": "exact", "force": "force", "FORCE": "force"}
        for raw, want in modes.items():
            self.assertEqual(pc.scale_bf16_mode({"SPARK_ERGO_RING_SCALE_BF16": raw}), want)
        self.assertEqual(pc.scale_bf16_mode({}), "off")
        with self.assertRaises(ValueError):
            pc.scale_bf16_mode({"SPARK_ERGO_RING_SCALE_BF16": "2"})
        self.assertTrue(pc.zero_unpack_from_env({"SPARK_ERGO_ZERO_UNPACK_AG": "1"}))
        self.assertFalse(pc.zero_unpack_from_env({}))

    def test_ring_subchunks(self) -> None:
        self.assertEqual(pc.ring_subchunks(342, {}), 4)  # v2's auto rule
        self.assertEqual(pc.ring_subchunks(171, {}), 2)
        self.assertEqual(pc.ring_subchunks(100, {}), 1)
        for n in (1, 2, 4):
            self.assertEqual(pc.ring_subchunks(342, {"SPARK_ERGO_RING_SUBCHUNKS": str(n)}), n)
        both = {"SPARK_ERGO_RING_SUBCHUNKS": "2", "SPARK_ERGO_FP8_RING_SUBCHUNKS": "4"}
        self.assertEqual(pc.ring_subchunks(342, both), 2)
        self.assertEqual(pc.ring_subchunks(342, {"SPARK_ERGO_FP8_RING_SUBCHUNKS": "1"}), 1)
        self.assertEqual(pc.ring_subchunks(3, {"SPARK_ERGO_RING_SUBCHUNKS": "8"}), 3)
        with self.assertRaises(ValueError):
            pc.ring_subchunks(342, {"SPARK_ERGO_RING_SUBCHUNKS": "-1"})

    def test_ring_schedule_reproduces_the_trace_counts(self) -> None:
        # T=8178 trace: 189 micro-chunks of 2736 rows, n_sub=4, nvfp4b16+outlier wire, 3-hop wo AllReduce per chunk.
        s = pc.ring_schedule(2736, 8, pc.row_bytes(pc.NVFP4B16, 8192, 1), 4, staged=True)
        self.assertEqual((s["sendrecv_per_mc"] * 189, s["adds_per_mc"] * 189, s["combines_per_mc"] * 189,
                          s["transcodes_per_mc"] * 189), (2835, 3024, 1512, 1512))
        h2 = pc.ring_schedule(2736, 8, pc.row_bytes(pc.NVFP4B32, 8192, 1), 2, staged=False)
        self.assertEqual((h2["sub_rows"], h2["adds_per_mc"] * 189, h2["transcodes_per_mc"]), (171, 1512, 0))


class Nvfp4b32CodecTests(unittest.TestCase):
    H = 1024

    def test_known_answer(self) -> None:
        x = [6.0, -6.0, 3.0, 0.75, 0.25, 5.0] + [0.0] * (self.H - 6)
        data = pc.ref_encode_row(pc.NVFP4B32, x)
        self.assertEqual(data[:3], bytes([0xF7, 0x25, 0x60]))  # codes 7, 15 | 5, 2 (tie to even) | 0, 6
        self.assertEqual(data[self.H // 2:self.H // 2 + 2], bytes([0x00, 0x3C]))  # fp16(6 / 6) = 1.0
        self.assertEqual(pc.ref_decode_row(pc.NVFP4B32, data, self.H)[:6], [6.0, -6.0, 3.0, 1.0, 0.0, 4.0])

    def test_roundtrip_zero_rows_and_scale_limits(self) -> None:
        x = _gauss_row(self.H, 1, 3.0)
        dec = pc.ref_decode_row(pc.NVFP4B32, pc.ref_encode_row(pc.NVFP4B32, x), self.H)
        err = sum((a - b) ** 2 for a, b in zip(x, dec)) / sum(a * a for a in x)
        self.assertLess(err ** 0.5, 0.15)
        self.assertEqual(pc.ref_decode_row(pc.NVFP4B32, pc.ref_encode_row(pc.NVFP4B32, [0.0] * self.H), self.H),
                         [0.0] * self.H)
        self.assertTrue(all(v == 0 for v in pc.ref_decode_row(pc.NVFP4B32, bytes(pc.row_bytes(pc.NVFP4B32, self.H)),
                                                              self.H)))
        big = pc.ref_decode_row(pc.NVFP4B32, pc.ref_encode_row(pc.NVFP4B32, [1e9] + [0.0] * (self.H - 1)), self.H)
        self.assertEqual(big[0], 6.0 * 65504.0)  # scale clamps to fp16 max, code saturates at 6
        tiny = pc.ref_encode_row(pc.NVFP4B32, [1e-13] * self.H)
        self.assertEqual(tiny[:self.H // 2], bytes(self.H // 2))  # amax <= 1e-12: scale 1, all codes 0

    def test_blocks_are_self_contained(self) -> None:
        """Changing one block changes only that block's 16 nibble bytes and 2 scale bytes (no row-scale barrier),
        which is what lets a GEMM epilogue write rows tile by tile. NVFP4B16's row scale couples every block."""
        x = _gauss_row(self.H, 2)
        y = list(x)
        y[5 * 32 + 3] = pc.f32(x[5 * 32 + 3] * 40.0)
        a, b = pc.ref_encode_row(pc.NVFP4B32, x), pc.ref_encode_row(pc.NVFP4B32, y)
        diff = {i for i in range(len(a)) if a[i] != b[i]}
        allowed = set(range(5 * 16, 6 * 16)) | {self.H // 2 + 10, self.H // 2 + 11}
        self.assertTrue(diff and diff <= allowed, sorted(diff))
        a16, b16 = pc.ref_encode_row(pc.NVFP4B16, x), pc.ref_encode_row(pc.NVFP4B16, y)
        block16 = set(range(10 * 8, 10 * 8 + 8)) | {self.H // 2 + 10}  # element 163 lies in 16-block 10
        self.assertTrue({i for i in range(len(a16)) if a16[i] != b16[i]} - block16)

    def test_sideband_is_exact_and_leaves_the_block_amax(self) -> None:
        x = _gauss_row(self.H, 3)
        x[300] = pc.f32(1234.5678)
        plain = pc.ref_decode_row(pc.NVFP4B32, pc.ref_encode_row(pc.NVFP4B32, x), self.H)
        data = pc.ref_encode_row(pc.NVFP4B32, x, (300, 7))
        self.assertEqual(len(data), pc.row_bytes(pc.NVFP4B32, self.H, 2))
        side = pc.ref_decode_row(pc.NVFP4B32, data, self.H, (300, 7))
        self.assertEqual((side[300], side[7]), (x[300], x[7]))
        self.assertEqual(data[-24:], bytes(24))  # unused side-band slots are zero
        others = [i for i in range(288, 320) if i != 300]
        self.assertLess(sum((side[i] - x[i]) ** 2 for i in others), sum((plain[i] - x[i]) ** 2 for i in others))

    def test_v2_formats_delegate_unchanged(self) -> None:
        x = _gauss_row(self.H, 4)
        for fmt in (pc.FP8B128, pc.FP8B128H, pc.INT6B64, pc.NVFP4B16):
            self.assertEqual(pc.ref_encode_row(fmt, x), v2.ref_encode_row(fmt, x))

    def test_scaled_values_rounding_order(self) -> None:
        got = pc.ref_scaled_values([1.5, -2.0], pc.f32(0.1), [pc.f32(3.0), pc.f32(0.7)])
        self.assertEqual(got, [pc.f32(pc.f32(1.5 * pc.f32(0.1)) * 3.0), pc.f32(pc.f32(-2.0 * pc.f32(0.1)) * pc.f32(0.7))])
        self.assertEqual(pc.ref_scaled_values([2.0, 4.0], 0.5, 0.25), [0.25, 0.5])


class Nvfp4b16e8CodecTests(unittest.TestCase):
    """grouped_prefill_fp8_v3's MoE down-epilogue format: the ring must read and write those exact bytes."""
    H = 1024

    def test_matches_grouped_prefill_v3_reference(self) -> None:
        try:
            from scripts import bench_grouped_prefill_v3 as gp3
        except ImportError as exc:
            self.skipTest(f"grouped_prefill v3 reference not importable: {exc}")
        self.assertEqual(gp3.OUT_NVFP4B16E8, pc.NVFP4B16E8)
        rng = random.Random(7)
        for h in (1024, 8192):
            self.assertEqual(gp3.row_bytes(gp3.OUT_NVFP4B16E8, h, 2), pc.row_bytes(pc.NVFP4B16E8, h, 2))
            for case in range(3):
                x = [pc.f32(rng.gauss(0.0, 1.0) * 10.0 ** rng.uniform(-6, 3)) for _ in range(h)]
                if case == 1:
                    x[5] = 300.0
                if case == 2:
                    x[:256] = [0.0] * 256
                for ol in ((), (5, 77)):
                    data = pc.ref_encode_row(pc.NVFP4B16E8, x, ol)
                    self.assertEqual(data, gp3.ref_encode_nvfp4b16e8(x, ol), (h, case, ol))
                    self.assertEqual(pc.ref_decode_row(pc.NVFP4B16E8, data, h, ol),
                                     gp3.ref_decode_nvfp4b16e8(data, h, ol))

    def test_known_answer(self) -> None:
        # gmax 6: r = fp32(6 / 2688) in [2^-9, 2^-8) -> E = 118 + 1, G = 2^-8; sb = e4m3(6 / (6 G)) = 256 = 0x78
        x = [6.0, -6.0, 3.0, 0.75, 0.25, 5.0] + [0.0] * (self.H - 6)
        data = pc.ref_encode_row(pc.NVFP4B16E8, x)
        self.assertEqual(data[:3], bytes([0xF7, 0x25, 0x60]))
        self.assertEqual((data[self.H // 2], data[self.H // 2 + 1]), (0x78, 0))
        e_at = self.H // 2 + self.H // 16
        self.assertEqual(list(data[e_at:e_at + self.H // 128]), [119] + [1] * 7)  # empty groups: E = 1
        self.assertEqual(data[e_at + self.H // 128:], bytes(8))  # pad
        self.assertEqual(pc.ref_decode_row(pc.NVFP4B16E8, data, self.H)[:6], [6.0, -6.0, 3.0, 1.0, 0.0, 4.0])
        self.assertEqual(pc.group_exponent(0.0), 1)

    def test_groups_are_self_contained(self) -> None:
        x = _gauss_row(self.H, 2)
        y = list(x)
        y[5 * 32 + 3] = pc.f32(x[5 * 32 + 3] * 40.0)  # element 163: 128-group 1, 16-blocks 8..15
        a, b = pc.ref_encode_row(pc.NVFP4B16E8, x), pc.ref_encode_row(pc.NVFP4B16E8, y)
        diff = {i for i in range(len(a)) if a[i] != b[i]}
        allowed = set(range(64, 128)) | set(range(self.H // 2 + 8, self.H // 2 + 16)) | {self.H // 2 + self.H // 16 + 1}
        self.assertTrue(diff and diff <= allowed, sorted(diff))

    def test_single_pass_error_between_nvfp4b16_and_nvfp4b32(self) -> None:
        x = _gauss_row(self.H, 5, 2.0)

        def err(fmt):
            d = pc.ref_decode_row(fmt, pc.ref_encode_row(fmt, x), self.H)
            return sum((a - b) ** 2 for a, b in zip(x, d))

        self.assertLess(err(pc.NVFP4B16E8), err(pc.NVFP4B32))


class RingAccuracyTests(unittest.TestCase):
    H = 1024

    def test_homogeneous_hop0_sends_the_local_bytes(self) -> None:
        parts = pc.ergo_like_rows(1, self.H, seed=3, sink=300)[0]
        ol = (300,)
        packed = [pc.ref_encode_row(pc.NVFP4B32, p, ol) for p in parts]
        locs = [pc.ref_decode_row(pc.NVFP4B32, p, self.H, ol) for p in packed]
        send = packed[0]
        for k in (1, 2):
            send = pc.ref_encode_row(pc.NVFP4B32, pc.ref_add(locs[k], pc.ref_decode_row(pc.NVFP4B32, send, self.H, ol)), ol)
        want = pc.ref_add(locs[3], pc.ref_decode_row(pc.NVFP4B32, send, self.H, ol))
        self.assertEqual(pc.ref_ring_shard(parts, pc.NVFP4B32, pc.NVFP4B32, ol), want)

    def test_three_hop_error_ordering(self) -> None:
        """The accuracy trade the zero-transcode path makes: per-32 FP16 scales lose to NVFP4B16's per-16 E4M3 +
        row scale, and a 4-bit local pack adds error before the ring. h=8192 study (rel_l2 ex sink): A6b 0.111,
        tx nvfp4b16e8 0.112, tx nvfp4b32 0.129, homogeneous nvfp4b16e8 0.134, homogeneous nvfp4b32 0.156."""
        for seed in (3, 4):
            parts = pc.ergo_like_rows(1, self.H, seed=seed, sink=300)[0]
            ref = [pc.f32(sum(p[i] for p in parts)) for i in range(self.H)]

            def err(local, wire, ol):
                return pc.error_stats(ref, pc.ref_ring_shard(parts, wire, local, ol), (300,))["rel_l2_ex"]

            fp8 = err(pc.FP8B128, pc.FP8B128, ())
            tx16 = err(pc.FP8B128, pc.NVFP4B16, (300,))
            tx32 = err(pc.FP8B128, pc.NVFP4B32, (300,))
            homog = err(pc.NVFP4B32, pc.NVFP4B32, (300,))
            homog_e8 = err(pc.NVFP4B16E8, pc.NVFP4B16E8, (300,))
            self.assertLess(fp8, tx16)
            self.assertLess(tx16, tx32)
            self.assertLess(tx32, homog)
            self.assertLess(err(pc.FP8B128, pc.NVFP4B16E8, (300,)), tx32)
            self.assertLess(tx16, homog_e8)  # zero transcode costs accuracy vs A6b: needs the KL gate
            self.assertLess(homog_e8, homog)
            self.assertLess(homog, 0.25)
            self.assertLess(tx32, err(pc.FP8B128, pc.NVFP4B32, ()))  # the side band helps nvfp4b32 too


class ArithmeticProofTests(unittest.TestCase):
    """The call-free CUDA arithmetic equals div.rn / rcp.rn (exact rational emulation of every FMA rounding)."""

    def test_rcp_literals_match(self) -> None:
        lits = dict(re.findall(r"RCP_(\d+) = (0x[0-9a-fA-F.]+p[-+]?\d+)f;", SRC.read_text()))
        self.assertEqual(set(map(int, lits)), set(pc.RCP))
        for d, lit in lits.items():
            self.assertEqual(float.fromhex(lit), pc.f32(1.0 / int(d)), d)

    def test_newton_reciprocal_exhaustive_over_fp16_mantissas(self) -> None:
        self.assertEqual(pc.check_rcp_f16(), [])

    def test_markstein_division_sampled(self) -> None:
        # bench_prefill_comm_v3.py arith --exhaustive covers all 2^23 mantissas (0 failures recorded).
        rng = random.Random(0)
        ms = [1 << 23, (1 << 24) - 1] + [rng.randrange(1 << 23, 1 << 24) for _ in range(1500)]
        for d in (3, 5, 7, 15, 21, 31, 240, 2688, 6144):
            self.assertEqual(pc.check_div_markstein(d, ms), [], d)

    def test_checks_are_not_vacuous(self) -> None:
        # Newton from a 1-ulp start misses the 24-bit all-ones mantissa: hence FP16-valued scales only.
        b = Fraction((1 << 24) - 1, 1 << 23)
        self.assertNotEqual(pc.rcp_newton_exact(b, Fraction(1, 2)), pc._rn24(1 / b))
        # Without the remainder step, q0 = RN(a * RN(1/d)) is wrong for some mantissas.
        y = pc._rn24(Fraction(1, 15))
        self.assertTrue(any(pc._rn24(Fraction(m, 1 << 23) * y) != pc._rn24(Fraction(m, 15 << 23))
                            for m in range(1 << 23, (1 << 23) + 2000)))


class SourceConsistencyTests(unittest.TestCase):
    NAMES = {"FP8B128": 0, "FP8B128H": 1, "INT6B64": 2, "NVFP4B16": 3, "NVFP4B16E8": 4, "NVFP4B32": 5, "BF16": 8,
             "BF16S": 9, "NONE": -1}

    def setUp(self) -> None:
        self.src = SRC.read_text()

    def test_constants(self) -> None:
        for name, value in self.NAMES.items():
            self.assertRegex(self.src, rf"\b{name} = {value}\b")
            self.assertEqual(getattr(pc, name), value)
        self.assertIn(f"MAX_OUTLIERS = {pc.MAX_OUTLIERS};", self.src)
        for lit in ("FP8_AMAX_DIV = 240.0f", "INT6_QMAX = 31.0f", "NVFP4_ROW_DIV = 2688.0f", "E2M1_MAX = 6.0f"):
            self.assertIn(lit, self.src)
        self.assertIn("case NVFP4B32: return int64_t(h / 2) + (h / 32) * 2;", self.src)
        self.assertIn("case NVFP4B16E8: return (int64_t(h / 2) + h / 16 + h / 128 + 15) / 16 * 16;", self.src)
        gp3 = SRC.with_name("grouped_prefill_fp8_v3.cu")
        if gp3.exists():  # the epilogue that writes the ring's nvfp4b16e8 rows uses the same id
            self.assertRegex(gp3.read_text(), rf"\bOUT_NVFP4B16E8 = {pc.NVFP4B16E8}\b")

    def test_c_abi_has_external_linkage(self) -> None:
        ns_open = self.src.index("namespace {")
        ns_close = self.src.index("}  // namespace")
        self.assertLess(self.src.index("struct Outliers {"), ns_open)
        externs = [m.start() for m in re.finditer(r'^extern "C"', self.src, re.M)]
        self.assertEqual(len(externs), 4)
        self.assertTrue(all(p > ns_close for p in externs))

    def test_fp16_scale_encoders_make_no_slow_path_calls(self) -> None:
        def body(start: str) -> str:
            i = self.src.index(start)
            return self.src[i:self.src.index("\n};\n", i)]

        for start in ("template <> struct Fmt<NVFP4B16E8>", "template <> struct Fmt<NVFP4B32>",
                      "template <> struct Fmt<INT6B64>"):
            self.assertNotRegex(body(start), r"__fdiv_rn|__frcp_rn", start)
        fp8 = body("template <bool HALF> struct FmtFp8")
        self.assertNotIn("__fdiv_rn", fp8)
        self.assertEqual(fp8.count("__frcp_rn"), 1)  # the FP32-scale (v1) branch only
        combine = self.src[self.src.index("void final_combine_kernel"):self.src.index("// ---", self.src.index("void final_combine_kernel"))]
        self.assertNotIn("__fdiv_rn", combine)

    def test_launch_tables_cover_python_paths(self) -> None:
        n = self.NAMES
        combos = {tuple(n[t] for t in m) for m in re.findall(r"X\((\w+), (\w+), (\w+)\)", self.src) if all(t in n for t in m)}
        wires = pc.WIRES
        need = {(pc.BF16, pc.NONE, f) for f in wires}                                   # pack
        need |= {(pc.BF16S, pc.NONE, f) for f in (pc.FP8B128, pc.FP8B128H, pc.NVFP4B16E8, pc.NVFP4B32)}
        need |= {(f, f, f) for f in wires} | {(f, pc.NONE, pc.BF16) for f in wires}    # add, unpack
        need |= {(pc.FP8B128, pc.NONE, f) for f in wires[1:]}                           # transcode
        need |= {(pc.FP8B128, f, f) for f in wires[1:]}                                 # mixed add
        need |= {(f, f, pc.BF16) for f in wires} | {(pc.FP8B128, f, pc.BF16) for f in wires[1:]}
        self.assertEqual(need - combos, set())
        pairs = {(n[a], n[b]) for a, b in re.findall(r"PCV3_COMBINE_FO\((\w+), (\w+), T\)", self.src)
                 if a in n and b in n}
        self.assertEqual(pairs, {(pc.FP8B128, f) for f in wires} | {(f, f) for f in pc.LOCAL_PACKS})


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
    H = 1024

    def setUp(self) -> None:
        self.torch = _require_sm121()
        self.dev = self.torch.device("cuda", 0)

    def _ref(self, fmt, rows, outl=()):
        return self.torch.tensor([list(pc.ref_encode_row(fmt, r, outl)) for r in rows], dtype=self.torch.uint8)

    def _dec(self, fmt, t, outl=()):
        return [pc.ref_decode_row(fmt, bytes(r.tolist()), self.H, outl) for r in t]

    def test_pack_add_transcode_unpack_scaled_bitwise(self) -> None:
        torch = self.torch
        g = torch.Generator().manual_seed(0)
        x = (torch.randn((4, self.H), generator=g) * torch.logspace(-3, 2, self.H)).bfloat16()
        x[1, 77] = 3000.0
        x[2, :128] = 0.0
        y = (torch.randn((4, self.H), generator=g) * 3).bfloat16()
        xs, ys = x.float().tolist(), y.float().tolist()
        v1 = self._ref(pc.FP8B128, ys)
        dec_v1 = self._dec(pc.FP8B128, v1)
        for fmt in pc.WIRES:
            for outl in ((), (77, 500)):
                if outl and not pc.has_sideband(fmt, 1):
                    continue
                with self.subTest(fmt=pc.FORMAT_NAMES[fmt], outliers=outl):
                    ref_x, ref_y = self._ref(fmt, xs, outl), self._ref(fmt, ys, outl)
                    got = torch.empty_like(ref_x, device=self.dev)
                    pc.pack_bf16(x.to(self.dev), got, fmt, outliers=outl)
                    self.assertTrue(torch.equal(got.cpu(), ref_x))
                    dx, dy = self._dec(fmt, ref_x, outl), self._dec(fmt, ref_y, outl)
                    out = ref_x.to(self.dev)
                    pc.ring_add(out, out, ref_y.to(self.dev), self.H, fmt, outliers=outl)
                    self.assertTrue(torch.equal(out.cpu(), self._ref(fmt, [pc.ref_add(a, b) for a, b in zip(dx, dy)], outl)))
                    un = torch.empty((4, self.H), dtype=torch.bfloat16, device=self.dev)
                    pc.unpack_bf16(un, ref_x.to(self.dev), self.H, fmt, outliers=outl)
                    self.assertTrue(torch.equal(un.cpu(), torch.tensor(dx).bfloat16()))
                    if fmt != pc.FP8B128:
                        tx = torch.empty_like(got)
                        pc.ring_add(tx, v1.to(self.dev), None, self.H, fmt, pc.FP8B128, outliers=outl)
                        self.assertTrue(torch.equal(tx.cpu(), self._ref(fmt, dec_v1, outl)))
                        pc.ring_add(tx, v1.to(self.dev), ref_x.to(self.dev), self.H, fmt, pc.FP8B128, outliers=outl)
                        self.assertTrue(torch.equal(tx.cpu(), self._ref(fmt, [pc.ref_add(a, b) for a, b in zip(dec_v1, dx)], outl)))
                    if fmt in (pc.FP8B128, pc.FP8B128H, pc.NVFP4B16E8, pc.NVFP4B32):
                        x_scale = torch.rand(4, generator=g) + 0.05
                        w_scale = torch.rand(self.H, generator=g) + 0.05
                        sp = torch.empty_like(got)
                        pc.pack_scaled_bf16(x.to(self.dev), x_scale.to(self.dev), w_scale.to(self.dev), sp, fmt,
                                            outliers=outl)
                        want = [pc.ref_scaled_values(r, float(s), w_scale.tolist()) for r, s in zip(xs, x_scale.tolist())]
                        self.assertTrue(torch.equal(sp.cpu(), self._ref(fmt, want, outl)))

    def test_v3_matches_v2_bytes_and_combine(self) -> None:
        torch = self.torch
        try:
            v2._lib()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        x = torch.randn((64, self.H), device=self.dev).bfloat16()
        for fmt in (pc.FP8B128, pc.FP8B128H, pc.INT6B64, pc.NVFP4B16):
            o = () if fmt == pc.FP8B128 else (77,)
            b2 = torch.empty((64, pc.row_bytes(fmt, self.H, len(o))), dtype=torch.uint8, device=self.dev)
            b3 = torch.empty_like(b2)
            v2.pack_bf16(x, b2, fmt, outliers=o)
            pc.pack_bf16(x, b3, fmt, outliers=o)
            self.assertTrue(torch.equal(b2, b3), fmt)
        rows, top_k, rb = 6, 8, pc.row_bytes(pc.FP8B128, self.H)
        g = torch.Generator().manual_seed(1)
        a = torch.empty((rows, top_k + 1, rb), dtype=torch.uint8, device=self.dev)
        b = torch.empty_like(a)
        for t in (a, b):
            pc.pack_bf16(torch.randn((rows * (top_k + 1), self.H), generator=g).bfloat16().to(self.dev), t.view(-1, rb),
                         pc.FP8B128)
        ids = torch.randint(0, 16, (rows, top_k), generator=g, dtype=torch.int32).to(self.dev)
        es = (1 + 0.1 * torch.randn((16, self.H), generator=g)).to(self.dev)
        ss = (1 + 0.1 * torch.randn((self.H,), generator=g)).to(self.dev)
        w = torch.rand((rows, top_k), generator=g).to(self.dev)
        o2, o3 = (torch.empty((rows, self.H), dtype=torch.bfloat16, device=self.dev) for _ in range(2))
        v2.final_rmsnorm_combine_v2(o2, a, b, es, ss, ids, w, rows - 1, 1e-6, self.H)
        pc.final_rmsnorm_combine_v3(o3, a, b, es, ss, ids, w, rows - 1, 1e-6, self.H)
        self.assertTrue(torch.equal(o2, o3))  # Markstein ss / h == __fdiv_rn: identical bytes

    def test_4bit_homogeneous_combine_and_forced_bf16_scales(self) -> None:
        for fmt in (pc.NVFP4B16E8, pc.NVFP4B32):
            with self.subTest(fmt=pc.FORMAT_NAMES[fmt]):
                self._check_4bit_combine(fmt)

    def _check_4bit_combine(self, fmt: int) -> None:
        torch = self.torch
        rows, top_k, ol = 5, 8, (77,)
        rb = pc.row_bytes(fmt, self.H, 1)
        g = torch.Generator().manual_seed(2)
        vals = torch.randn((2, rows * (top_k + 1), self.H), generator=g).bfloat16().to(self.dev)
        a = torch.empty((rows, top_k + 1, rb), dtype=torch.uint8, device=self.dev)
        b = torch.empty_like(a)
        pc.pack_bf16(vals[0], a.view(-1, rb), fmt, outliers=ol)
        pc.pack_bf16(vals[1], b.view(-1, rb), fmt, outliers=ol)
        ids = torch.randint(0, 16, (rows, top_k), generator=g, dtype=torch.int32).to(self.dev)
        es = (1 + 0.1 * torch.randn((16, self.H), generator=g)).to(self.dev)
        ss = (1 + 0.1 * torch.randn((self.H,), generator=g)).to(self.dev)
        w = torch.rand((rows, top_k), generator=g).to(self.dev)
        out = torch.empty((rows, self.H), dtype=torch.bfloat16, device=self.dev)
        pc.final_rmsnorm_combine_v3(out, a, b, es, ss, ids, w, rows, 1e-6, self.H, fmt, fmt,
                                    outliers=ol)
        # Torch reference on the exactly decoded slots (sum(v^2) order differs: bf16-ulp level tolerance).
        da = torch.tensor(self._dec(fmt, a.view(-1, rb).cpu(), ol)).view(rows, top_k + 1, self.H)
        db = torch.tensor(self._dec(fmt, b.view(-1, rb).cpu(), ol)).view(rows, top_k + 1, self.H)
        v = (da + db).to(self.dev)
        nrm = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
        routed = (nrm[:, 1:] * es[ids.long()]).bfloat16().float().mul(w.unsqueeze(-1)).sum(1)
        ref = (routed.bfloat16().float() + (nrm[:, 0] * ss).bfloat16().float()).bfloat16().float()
        rms = ref.pow(2).mean(-1, keepdim=True).sqrt()
        self.assertLessEqual(((out.float() - ref).abs() / rms).max().item(), 2.0 ** -5)
        # force: BF16 scales even though these FP32 scales are not BF16-exact; cached per source tensor.
        es16, ss16, is_bf16 = pc.norm_scale_pair(es, ss, "force")
        self.assertTrue(is_bf16 and es16.dtype == torch.bfloat16)
        self.assertIs(pc.norm_scale_operand(es, "force")[0], es16)
        self.assertFalse(pc.norm_scale_pair(es, ss, "exact")[2])
        out16 = torch.empty_like(out)
        pc.final_rmsnorm_combine_v3(out16, a, b, es16, ss16, ids, w, rows, 1e-6, self.H, fmt, fmt,
                                    outliers=ol, scale_bf16=True)
        self.assertLessEqual(((out16.float() - out.float()).abs() / rms).max().item(), 2.0 ** -5)

    def test_grid_cap_gives_identical_bytes(self) -> None:
        torch = self.torch
        x = torch.randn((300, self.H), device=self.dev).bfloat16()
        outs = []
        for cap in ("0", "7"):
            with mock.patch.dict(os.environ, {"SPARK_ERGO_RING_V2_MAX_CTAS": cap}):
                o = torch.empty((300, pc.row_bytes(pc.NVFP4B32, self.H)), dtype=torch.uint8, device=self.dev)
                pc.pack_bf16(x, o, pc.NVFP4B32)
                outs.append(o)
        self.assertTrue(torch.equal(*outs))


if __name__ == "__main__":
    unittest.main()
