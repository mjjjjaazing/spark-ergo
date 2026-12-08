"""prefill_fast_ops_v2: lane-level FP32 simulations of the fused rotation against grouped_prefill_fp8_v2's code,
CPU launch / validation tests with mocked torch and kernel library, and CUDA parity + CUDAGraph tests (need torch,
vLLM, a GPU and a build of csrc/fused_norm_quant_v2.cu; scripts/bench_wave3_dense_norm.py makes one)."""

from __future__ import annotations

import importlib
import random
import struct
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from spark_ergo.vllm_plugin.prefill_comm_v2 import f32
from tests.test_prefill_fast_ops import BF16, FP8, FP16, FP32, H, I64, STREAM, U8, _fake_torch, _T

MOD = "spark_ergo.vllm_plugin.prefill_fast_ops_v2"
V1 = "spark_ergo.vllm_plugin.prefill_fast_ops"
ROOT = Path(__file__).resolve().parents[1]
HAD = f32(0.088388347648)
SINK = 2094


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def ref_had128(v):
    """grouped_prefill_fp8_v2 had128_fp32 + shuffle_had_f4x32, lane by lane: lane L holds v[4L..4L+3]."""
    x = []
    for lane in range(32):
        a, b, c, d = v[4 * lane:4 * lane + 4]
        s0, d0, s1, d1 = f32(a + b), f32(a - b), f32(c + d), f32(c - d)
        x.append([f32(s0 + s1), f32(d0 + d1), f32(s0 - s1), f32(d0 - d1)])
    for i in (1, 2, 4, 8, 16):
        # Upper lanes flip their sign bit and add the partner: -x + p.
        x = [[f32((-x[ln][j] if ln & i else x[ln][j]) + x[ln ^ i][j]) for j in range(4)] for ln in range(32)]
    return [f32(x[ln][j] * HAD) for ln in range(32) for j in range(4)]


def v2_had128(v):
    """fused_norm_quant_v2 had128_x8, lane by lane: lane L of the half-warp holds v[8L..8L+7]."""
    x = [list(v[8 * ln:8 * ln + 8]) for ln in range(16)]
    for s in (1, 2, 4):
        for row in x:
            for j in range(8):
                if not j & s:
                    lo, hi = row[j], row[j + s]
                    row[j], row[j + s] = f32(lo + hi), f32(lo - hi)
    for s in (1, 2, 4, 8):
        x = [[f32(x[ln ^ s][j] - x[ln][j]) if ln & s else f32(x[ln][j] + x[ln ^ s][j]) for j in range(8)]
             for ln in range(16)]
    return [f32(x[ln][j] * HAD) for ln in range(16) for j in range(8)]


def ref_permute(e):
    """permute_cvt_e4m3x4: lane L holds pairs qa = e[4L, 4L+1], qb = e[4L+2, 4L+3]; returns the 128 output bytes."""
    qa = [(e[4 * ln], e[4 * ln + 1]) for ln in range(32)]
    qb = [(e[4 * ln + 2], e[4 * ln + 3]) for ln in range(32)]
    out = []
    for ln in range(32):
        src_lo = (ln & ~3) | ((ln & 3) >> 1)
        odd = ln & 1
        lo = qb[src_lo] if odd else qa[src_lo]
        hi = qb[src_lo + 2] if odd else qa[src_lo + 2]
        out += [*lo, *hi]
    return out


def v2_permute(e):
    """permute_e4m3_x8: lane L holds q[j] = e[8L + 2j, 8L + 2j + 1]; lanes swap a pair with lane L ^ 1."""
    q = [[(e[8 * ln + 2 * j], e[8 * ln + 2 * j + 1]) for j in range(4)] for ln in range(16)]
    out = []
    for ln in range(16):
        odd = ln & 1
        partner = q[ln ^ 1]
        s0 = partner[0] if not odd else partner[2]  # the partner sends q[0] if it is odd, q[2] if even
        s1 = partner[1] if not odd else partner[3]
        words = ((s0, q[ln][2]), (s1, q[ln][3])) if odd else ((q[ln][0], s0), (q[ln][1], s1))
        for a, b in words:
            out += [*a, *b]
    return out


class TestRotationLaneSimulation(unittest.TestCase):
    """The v2 rotation reorganizes rotate_token_shared_suh from 4 to 8 values per lane; these check, in exact FP32,
    that the FWHT stages and the K-permuted byte order come out identical."""

    def test_fwht_bit_identical(self) -> None:
        rng = random.Random(7)
        cases = [[f32(rng.gauss(0, 1) * 2.0 ** rng.randint(-20, 20)) for _ in range(128)] for _ in range(200)]
        cases.append([0.0] * 128)
        cases.append([f32(65504.0 * (-1) ** i) for i in range(128)])
        cases.append([f32(rng.choice((1e-30, -3e-8, 7.5, 1e4))) for _ in range(128)])
        for v in cases:
            self.assertEqual([_bits(a) for a in ref_had128(v)], [_bits(b) for b in v2_had128(v)])

    def test_fwht_is_scaled_hadamard(self) -> None:
        v = [float(i % 7 - 3) for i in range(128)]
        dense = [sum(v[j] * (-1) ** bin(i & j).count("1") for j in range(128)) * HAD for i in range(128)]
        for a, b in zip(v2_had128(v), dense):
            self.assertAlmostEqual(a, b, places=4)

    def test_k_permutation_identical(self) -> None:
        e = list(range(128))
        self.assertEqual(ref_permute(e), v2_permute(e))
        perm = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)
        self.assertEqual(v2_permute(e), [16 * b + p for b in range(8) for p in perm])
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        self.assertEqual(importlib.import_module("bench_wave3_dense_norm").K_PERM, perm)


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.torch = _fake_torch()
        ops = types.ModuleType("vllm._custom_ops")
        vllm = types.ModuleType("vllm")
        vllm._custom_ops = ops
        self.flashinfer = types.ModuleType("flashinfer")
        self.flashinfer.gemm = types.SimpleNamespace(bmm_fp8=mock.Mock())
        patch = mock.patch.dict(sys.modules, {"torch": self.torch, "vllm": vllm, "vllm._custom_ops": ops,
                                              "flashinfer": self.flashinfer})
        patch.start()
        self.addCleanup(patch.stop)
        for name in (MOD, V1):
            sys.modules.pop(name, None)
        self.mod = importlib.import_module(MOD)
        self.lib = types.SimpleNamespace(
            spark_ergo_fused_residual_norm_fp8_v2=mock.Mock(return_value=None),
            spark_ergo_fused_scaled_qk_norm_rope_kv_fp8=mock.Mock(return_value=None),
            spark_ergo_fused_scaled_relu2_fp8_quant=mock.Mock(return_value=None),
        )
        lib_patch = mock.patch.object(self.mod, "_lib", lambda: self.lib)
        lib_patch.start()
        self.addCleanup(lib_patch.stop)


class TestResidualNormV2Dispatch(_Base):
    def _inputs(self, m=8, h=H, branch=None):
        return [branch or _T((m, h), BF16), _T((m, h), FP32)] + [_T((h,), FP32) for _ in range(4)] + [1e-6]

    def _args(self):
        return self.lib.spark_ergo_fused_residual_norm_fp8_v2.call_args.args

    def test_bf16_branch_with_rotation_no_bf16(self) -> None:
        args = self._inputs()
        suh = _T((H,), FP16)
        r, n, q, s, rot, rs = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh, want_bf16=False)
        self.assertIsNone(n)
        self.assertEqual((q.dtype, s.shape, rot.shape, rot.dtype, rs.shape, rs.dtype),
                         (FP8, (8, 1), (8, H), U8, (8,), FP32))
        a = self._args()
        branch, residual, pw, bc, rc, nw, eps = args
        self.assertEqual((a[0], a[1], a[2], a[3].n), (branch.data_ptr(), 0, 2 * H, 0))
        self.assertEqual(a[4:], (pw.data_ptr(), bc.data_ptr(), rc.data_ptr(), residual.data_ptr(), nw.data_ptr(),
                                 suh.data_ptr(), r.data_ptr(), None, q.data_ptr(), s.data_ptr(),
                                 rot.data_ptr(), rs.data_ptr(), 8, H, eps, STREAM))

    def test_packed_formats_by_width(self) -> None:
        for width, outliers, fmt in ((H + H // 32, (), 1), (H + H // 64, (), 2), (H + H // 64 + 32, (SINK, 5), 2)):
            with self.subTest(width=width):
                self.mod.fused_residual_norm_fp8_v2(*self._inputs(branch=_T((8, width), U8)), outliers=outliers)
                a = self._args()
                self.assertEqual((a[1], a[2], a[3].n, tuple(a[3].ch[:2])),
                                 (fmt, width, len(outliers), (tuple(outliers) + (0, 0))[:2]))

    def test_rotation_only_into_given_buffers(self) -> None:
        rot, rs = _T((4, H), U8), _T((4,), FP32)
        out = self.mod.fused_residual_norm_fp8_v2(*self._inputs(m=4), up_suh=_T((H,), FP16), rot_fp8=rot,
                                                  rot_scale=rs, want_bf16=False, want_fp8=False)
        self.assertEqual(out[1:4], (None, None, None))
        self.assertIs(out[4], rot)
        self.assertIs(out[5], rs)

    def test_empty_rows_skip_launch_and_error_raises(self) -> None:
        self.mod.fused_residual_norm_fp8_v2(*self._inputs(m=0))
        self.lib.spark_ergo_fused_residual_norm_fp8_v2.assert_not_called()
        self.lib.spark_ergo_fused_residual_norm_fp8_v2.return_value = b"misaligned"
        with self.assertRaisesRegex(RuntimeError, "misaligned"):
            self.mod.fused_residual_norm_fp8_v2(*self._inputs())

    def test_rejects_bad_inputs(self) -> None:
        cases = {
            "hidden": (self._inputs(h=1024), {}),
            "residual dtype": ([_T((8, H), BF16), _T((8, H), BF16)] + self._inputs()[2:], {}),
            "outliers on bf16": (self._inputs(), dict(outliers=(SINK,))),
            "outliers on b128": (self._inputs(branch=_T((8, H + H // 32), U8)), dict(outliers=(SINK,))),
            "b128h width without band": (self._inputs(branch=_T((8, H + H // 64), U8)), dict(outliers=(SINK,))),
            "odd width": (self._inputs(branch=_T((8, H + 4), U8)), {}),
            "outlier range": (self._inputs(branch=_T((8, H + H // 64 + 32), U8)), dict(outliers=(H,))),
            "branch rows": (self._inputs(branch=_T((4, H), BF16)), {}),
            "suh dtype": (self._inputs(), dict(up_suh=_T((H,), BF16))),
            "rot without suh": (self._inputs(), dict(rot_fp8=_T((8, H), U8))),
            "no outputs": (self._inputs(), dict(want_bf16=False, want_fp8=False)),
            "rot dtype": (self._inputs(), dict(up_suh=_T((H,), FP16), rot_fp8=_T((8, H), FP8))),
        }
        for name, (args, kw) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.mod.fused_residual_norm_fp8_v2(*args, **kw)
        self.lib.spark_ergo_fused_residual_norm_fp8_v2.assert_not_called()


class TestScaledConsumersDispatch(_Base):
    def _qk(self, m=8, raw_dtype=BF16):
        kv = (2 * 64 * 2 * 128, 2 * 128, 128, 1)
        caches = [_T((10, 64, 2, 128), U8, strides=kv) for _ in range(2)]
        return dict(raw=_T((m, 2560), raw_dtype), x_scale=_T((m, 1), FP32), w_scale=_T((1, 2560), FP32),
                    q_weight=_T((128,), FP32), k_weight=_T((128,), FP32), eps=1e-6, q_size=2048, kv_size=256,
                    key_cache=caches[0], value_cache=caches[1], slot_mapping=_T((m,), I64),
                    k_scale=_T((1,), FP32), v_scale=_T((1,), FP32))

    def test_qk_launch(self) -> None:
        for raw_dtype, is_f32 in ((BF16, 0), (FP32, 1)):
            kw = self._qk(raw_dtype=raw_dtype)
            q = self.mod.fused_scaled_qk_norm_rope_kv_fp8(**kw, positions=_T((8,), I64),
                                                          cos_sin_cache=_T((4096, 128), FP32), q_scale=_T((1,), FP32))
            a = self.lib.spark_ergo_fused_scaled_qk_norm_rope_kv_fp8.call_args.args
            self.assertEqual(a[:5], (kw["raw"].data_ptr(), is_f32, 2560, kw["x_scale"].data_ptr(),
                                     kw["w_scale"].data_ptr()))
            self.assertEqual((q.shape, q.dtype, a[9]), ((8, 2048), FP8, q.data_ptr()))
            self.assertEqual(a[14:], (8, 2 * 64 * 2 * 128, 256, 128, 64, kw["k_scale"].data_ptr(),
                                      kw["v_scale"].data_ptr(), 0, 8, 16, 2, 128, 1e-6, STREAM))

    def test_qk_rejects(self) -> None:
        cases = {"raw fp16": dict(raw=_T((8, 2560), FP16)), "raw width": dict(raw=_T((8, 2048), BF16)),
                 "x_scale rows": dict(x_scale=_T((4, 1), FP32)), "x_scale dtype": dict(x_scale=_T((8,), BF16)),
                 "w_scale size": dict(w_scale=_T((2048,), FP32)), "q_size": dict(q_size=2000)}
        for name, over in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.mod.fused_scaled_qk_norm_rope_kv_fp8(**{**self._qk(), **over})
        self.lib.spark_ergo_fused_scaled_qk_norm_rope_kv_fp8.assert_not_called()

    def test_relu2_launch_and_rejects(self) -> None:
        raw, xs, ws = _T((6, 2048), FP32), _T((6,), FP32), _T((2048,), FP32)
        q, s = self.mod.fused_scaled_relu2_fp8_quant(raw, xs, ws)
        self.assertEqual((q.shape, q.dtype, s.shape), ((6, 2048), FP8, (6, 1)))
        self.assertEqual(self.lib.spark_ergo_fused_scaled_relu2_fp8_quant.call_args.args,
                         (raw.data_ptr(), 1, 2048, xs.data_ptr(), ws.data_ptr(), q.data_ptr(), s.data_ptr(), 6, 2048,
                          STREAM))
        for bad in ((_T((6, 1024), BF16), xs, _T((1024,), FP32)), (_T((6, 2048), FP16), xs, ws),
                    (raw, _T((5,), FP32), ws)):
            with self.assertRaises(ValueError):
                self.mod.fused_scaled_relu2_fp8_quant(*bad)

    def test_raw_gemm_backends(self) -> None:
        class _U(_T):
            def unsqueeze(self, dim):
                return ("unsqueezed", self)

        q_x, w_t = _U((16, 8192), FP8), _U((8192, 2560), FP8, strides=(1, 8192))
        out = _U((16, 2560), BF16)
        self.assertIs(self.mod.cublas_fp8_raw_gemm(q_x, w_t, out), out)
        a, kw = self.flashinfer.gemm.bmm_fp8.call_args
        self.assertEqual((a[0], a[1], a[4], kw["out"], kw["backend"]),
                         (("unsqueezed", q_x), ("unsqueezed", w_t), BF16, ("unsqueezed", out), "cublas"))
        self.assertIs(a[2], a[3])
        y = self.mod.cublas_fp8_raw_gemm(q_x, w_t, out_dtype=FP32, backend="torch")
        self.assertEqual((y.shape, y.dtype), ((16, 2560), FP32))
        self.assertEqual(self.torch._scaled_mm.call_args.kwargs["out"], y)
        with self.assertRaises(ValueError):
            self.mod.cublas_fp8_raw_gemm(q_x, w_t, out_dtype=FP32)

    def test_wqkv_from_fp8(self) -> None:
        class Linear:
            return_bias = True

            def forward(self, x):
                return ("bf16 path", x)

            def __call__(self, x):
                return self.forward(x)

        attention = types.SimpleNamespace(wqkv=Linear())
        placeholder, q_fp8, xs = _T((8, H), BF16), _T((8, H), FP8), _T((8, 1), FP32)
        gemm = mock.Mock(return_value="qkv")
        with self.mod.wqkv_from_fp8(attention, placeholder, q_fp8, xs, gemm):
            self.assertEqual(attention.wqkv(placeholder), ("qkv", None))
            with self.assertRaisesRegex(RuntimeError, "placeholder"):
                attention.wqkv(_T((8, H), BF16))
        gemm.assert_called_once_with(attention.wqkv, q_fp8, xs)
        self.assertEqual(attention.wqkv(placeholder), ("bf16 path", placeholder))


class TestPrefillFastOpsV2Cuda(unittest.TestCase):
    """Bitwise parity on the GPU against v1, the pcv2 unpack, the rotation twin and the Triton ReLU^2 kernel."""

    def setUp(self) -> None:
        try:
            import torch
            from vllm import _custom_ops as ops  # noqa: F401
        except ImportError:
            self.skipTest("torch/vllm not installed locally")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9):
            self.skipTest("CUDA GPU with FP8 (SM89+) required")
        for name in (MOD, V1):
            sys.modules.pop(name, None)
        self.mod = importlib.import_module(MOD)
        try:
            self.mod._lib()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        # Point v1 at the v2 build: it contains v1's kernels unchanged, so v1 and v2 come from one compile.
        path = next(p for p in self.mod.lib_candidates() if p.is_file())
        patch = mock.patch.dict("os.environ", {"SPARK_ERGO_FUSED_NORM_QUANT_LIB": str(path)})
        patch.start()
        self.addCleanup(patch.stop)
        self.v1 = importlib.import_module(V1)
        self.v1._lib.cache_clear()
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        self.bench = importlib.import_module("bench_wave3_dense_norm")
        self.torch = torch
        torch.manual_seed(0)

    def _same(self, a, b) -> bool:
        return self.bench.bitwise(self.torch, a, b)

    def _rn_inputs(self, m):
        torch = self.torch
        bc = torch.sigmoid(torch.randn(H, device="cuda"))
        branch = (torch.randn(m, H, device="cuda") * 0.8)
        branch[:, SINK] = 150.0
        residual = torch.randn(m, H, device="cuda") * 4
        branch, residual = branch.bfloat16(), residual
        branch[0], residual[0] = 0, 0
        return [branch, residual, 1 + 0.1 * torch.randn(H, device="cuda"), bc, torch.sqrt(1 - bc * bc),
                1 + 0.1 * torch.randn(H, device="cuda"), 1e-6]

    def test_bf16_and_b128_equal_v1(self) -> None:
        args = self._rn_inputs(300)
        pack = self.bench.bd.b128_pack(self.torch, args[0])
        for branch in (args[0], pack):
            got = self.mod.fused_residual_norm_fp8_v2(branch, *args[1:])
            ref = self.v1.fused_residual_norm_fp8(branch, *args[1:])
            self.assertTrue(all(self._same(a, b) for a, b in zip(got, ref)))

    def test_b128h_outlier_equals_unpacked(self) -> None:
        args = self._rn_inputs(300)
        for outliers in ((), (SINK, 17)):
            pack = self.bench.b128h_pack(self.torch, args[0], outliers)
            unpacked = self.bench.b128h_unpack(self.torch, pack, H, outliers)
            got = self.mod.fused_residual_norm_fp8_v2(pack, *args[1:], outliers=outliers)
            ref = self.mod.fused_residual_norm_fp8_v2(unpacked, *args[1:])
            self.assertTrue(all(self._same(a, b) for a, b in zip(got, ref)), outliers)

    def test_rotation_matches_twin(self) -> None:
        torch = self.torch
        args = self._rn_inputs(257)
        suh = ((torch.randint(0, 2, (H,), device="cuda") * 2 - 1) * (1 + 0.1 * torch.randn(H, device="cuda"))).half()
        _, n, q, s, rot, rs = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh)
        twin_rot, twin_s = self.bench.ref_rotate_shared_suh(torch, n, suh)
        self.assertTrue(self._same(rot, twin_rot) and self._same(rs, twin_s))
        self.assertEqual(rs[0].item(), 1.0)  # all-zero row
        lean = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh, want_bf16=False)
        self.assertTrue(all(self._same(a, b) for a, b in zip(lean[2:], (q, s, rot, rs))))

    def test_scaled_consumers_unit_scales_equal_v1_and_triton(self) -> None:
        torch = self.torch
        from spark_ergo.vllm_plugin.fused_prefill_ops import relu2_per_token_fp8_quant

        m, nq, nkv, bs = 300, 16, 2, 64
        n = (nq + 2 * nkv) * 128
        qkv = (torch.randn(m, n, device="cuda") * 2).bfloat16()
        qw, kw = 1 + 0.1 * torch.randn(128, device="cuda"), 1 + 0.1 * torch.randn(128, device="cuda")
        positions = torch.arange(m, device="cuda")
        freqs = positions.float()[:, None] / 10000.0 ** (torch.arange(0, 128, 2, device="cuda").float() / 128)
        cache = torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()
        slots = torch.randperm((m // bs + 2) * bs, device="cuda")[:m]
        slots[-2:] = -1
        scales = [torch.tensor([v], device="cuda") for v in (0.5, 2.0, 1.0)]
        ones_m, ones_n = torch.ones(m, device="cuda"), torch.ones(n, device="cuda")
        for rope in (True, False):
            rk = dict(positions=positions, cos_sin_cache=cache) if rope else {}
            kv_a = torch.zeros(m // bs + 2, 2, bs, nkv, 128, dtype=torch.uint8, device="cuda")
            kv_b = torch.zeros_like(kv_a)
            q_a = self.v1.fused_qk_norm_rope_kv_fp8(qkv, qw, kw, 1e-6, nq * 128, nkv * 128, *kv_a.unbind(1), slots,
                                                    scales[0], scales[1], q_scale=scales[2], **rk)
            q_b = self.mod.fused_scaled_qk_norm_rope_kv_fp8(qkv, ones_m, ones_n, qw, kw, 1e-6, nq * 128, nkv * 128,
                                                            *kv_b.unbind(1), slots, scales[0], scales[1],
                                                            q_scale=scales[2], **rk)
            self.assertTrue(self._same(q_a, q_b) and self._same(kv_a, kv_b), rope)
        pre = (torch.randn(m, 2048, device="cuda") * 3).bfloat16()
        q0, s0 = relu2_per_token_fp8_quant(pre)
        q1, s1 = self.mod.fused_scaled_relu2_fp8_quant(pre, ones_m, torch.ones(2048, device="cuda"))
        self.assertTrue(self._same(q0, q1) and self._same(s0, s1))

    def test_cudagraph_replay(self) -> None:
        torch = self.torch
        args = self._rn_inputs(2736)
        suh = torch.ones(H, device="cuda", dtype=torch.float16)
        outs = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh, want_bf16=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh, want_bf16=False)
        args[0].copy_(torch.randn_like(args[0]))
        g.replay()
        torch.cuda.synchronize()
        eager = self.mod.fused_residual_norm_fp8_v2(*args, up_suh=suh, want_bf16=False)
        self.assertTrue(all(self._same(a, b) for a, b in zip(outs, eager)))


if __name__ == "__main__":
    unittest.main()
