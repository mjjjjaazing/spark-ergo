"""Fused prefill ops: CPU dispatch/validation tests (mocked torch/triton/vLLM) plus CUDA
parity and CUDAGraph tests for ReLU^2 + per-token FP8 quant and NoPE q/k head RMSNorm."""

from __future__ import annotations

import importlib
import sys
import types
import unittest
from unittest import mock

MOD = "spark_ergo.vllm_plugin.fused_prefill_ops"
BF16, FP16, FP32, FP8 = "bfloat16", "float16", "float32", "float8_e4m3fn"


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= n
    return tuple(reversed(out))


class _T:
    """Shape/dtype/stride stand-in for a CUDA tensor."""

    def __init__(self, shape, dtype=BF16, is_cuda=True, strides=None, base=None) -> None:
        self.shape, self.dtype, self.is_cuda = tuple(shape), dtype, is_cuda
        self.device = "cuda:0" if is_cuda else "cpu"
        self._strides = tuple(strides) if strides else _contiguous_strides(self.shape)
        self.base = base

    def dim(self) -> int:
        return len(self.shape)

    def stride(self, dim: int):
        return self._strides[dim]

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def contiguous(self) -> "_T":
        return _T(self.shape, self.dtype, self.is_cuda)

    def reshape(self, *shape) -> "_T":
        known = 1
        for s in shape:
            known *= s if s != -1 else 1
        shape = tuple(self.numel() // known if s == -1 else s for s in shape)
        return _T(shape, self.dtype, self.is_cuda, base=self)

    def __getitem__(self, idx) -> "_T":
        _, cols = idx
        return _T((self.shape[0], self.shape[1] - cols.start), self.dtype, self.is_cuda, self._strides, base=self)


class _Launcher:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((grid, args, kw))


class _FakeFp8Method:
    def __init__(self, mode: str = "0") -> None:
        self.scaled_mm_mode = mode


class TestFusedPrefillOpsDispatch(unittest.TestCase):
    """Launch configs, validation, and fast-path vs fallback routing, without a GPU."""

    def setUp(self) -> None:
        torch = types.ModuleType("torch")
        torch.Tensor = _T
        torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn = BF16, FP16, FP32, FP8
        torch.empty = lambda shape, device=None, dtype=None: _T(shape, dtype)
        torch.relu = lambda x: types.SimpleNamespace(square=lambda: ("relu2", x))
        torch._scaled_mm = mock.Mock(side_effect=lambda q, w, **kw: _T((q.shape[0], w.shape[1]), kw["out_dtype"]))
        triton = types.ModuleType("triton")
        triton.jit = lambda fn: _Launcher()
        triton.cdiv = lambda a, b: -(-a // b)
        triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
        tl = types.ModuleType("triton.language")
        tl.constexpr = object
        triton.language = tl
        ops = types.ModuleType("vllm._custom_ops")
        ops.cutlass_scaled_mm = mock.Mock(
            side_effect=lambda q, w, s, ws, out_dtype: _T((q.shape[0], w.shape[1]), out_dtype)
        )
        vllm = types.ModuleType("vllm")
        vllm._custom_ops = ops
        quant = types.ModuleType("spark_ergo.vllm_plugin.ergo_exl3_quant")
        quant.fp8_per_token_linear_method_cls = lambda: _FakeFp8Method
        quant.use_torch_scaled_mm = mock.Mock(return_value=False)
        mods = {
            "torch": torch, "triton": triton, "triton.language": tl,
            "vllm": vllm, "vllm._custom_ops": ops, quant.__name__: quant,
        }
        patch = mock.patch.dict(sys.modules, mods)
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(MOD, None)
        self.mod = importlib.import_module(MOD)
        self.torch, self.ops, self.quant = torch, ops, quant

    def _fp8_layer(self, mode: str = "0", k: int = 2048, n: int = 4096, **overrides):
        layer = types.SimpleNamespace(
            quant_method=_FakeFp8Method(mode),
            weight=_T((k, n), FP8, strides=(1, k)),
            weight_scale=_T((1, n), FP32),
            bias=None,
            reduce_results=False,
            input_is_parallel=True,
        )
        for name, value in overrides.items():
            setattr(layer, name, value)
        return layer

    # relu2_per_token_fp8_quant

    def test_relu2_single_pass_launch(self) -> None:
        x = _T((8, 2048), BF16)
        q, scale = self.mod.relu2_per_token_fp8_quant(x)
        self.assertEqual((q.shape, q.dtype, scale.shape, scale.dtype), ((8, 2048), FP8, (8, 1), FP32))
        (grid, args, kw), = self.mod._relu2_fp8_quant_kernel.calls
        self.assertEqual(grid, (8,))
        self.assertEqual(args, (x, q, scale, 2048))
        self.assertEqual((kw["K"], kw["BLOCK"], kw["NUM_BLOCKS"], kw["num_warps"]), (2048, 2048, 1, 8))
        self.assertEqual((kw["FP8_MAX"], kw["MIN_SCALE"]), (448.0, 1.0 / (448.0 * 512.0)))

    def test_relu2_tiled_and_small_k_launch(self) -> None:
        for k, block, nblocks, warps in ((8192, 4096, 2, 16), (6144, 4096, 2, 16), (100, 128, 1, 1)):
            self.mod._relu2_fp8_quant_kernel.calls.clear()
            self.mod.relu2_per_token_fp8_quant(_T((3, k), FP16))
            (_, _, kw), = self.mod._relu2_fp8_quant_kernel.calls
            self.assertEqual((kw["K"], kw["BLOCK"], kw["NUM_BLOCKS"], kw["num_warps"]), (k, block, nblocks, warps))

    def test_relu2_strides(self) -> None:
        rows = _T((8, 2048), BF16, strides=(4096, 1))
        self.mod.relu2_per_token_fp8_quant(rows)
        transposed = _T((8, 2048), BF16, strides=(1, 8))
        self.mod.relu2_per_token_fp8_quant(transposed)
        (_, a0, _), (_, a1, _) = self.mod._relu2_fp8_quant_kernel.calls
        self.assertIs(a0[0], rows)
        self.assertEqual(a0[3], 4096)
        self.assertIsNot(a1[0], transposed)
        self.assertEqual((a1[0].stride(1), a1[3]), (1, 2048))

    def test_relu2_empty_batch_skips_launch(self) -> None:
        q, scale = self.mod.relu2_per_token_fp8_quant(_T((0, 2048), BF16))
        self.assertEqual((q.shape, scale.shape), ((0, 2048), (0, 1)))
        self.assertEqual(self.mod._relu2_fp8_quant_kernel.calls, [])

    def test_relu2_rejects_bad_inputs(self) -> None:
        for x in (_T((8, 2048), FP32), _T((2, 8, 2048), BF16), _T((8, 2048), BF16, is_cuda=False)):
            with self.assertRaises(ValueError):
                self.mod.relu2_per_token_fp8_quant(x)
        self.assertEqual(self.mod._relu2_fp8_quant_kernel.calls, [])

    # shared_down_proj_from_preact

    def test_shared_down_fast_path_cutlass(self) -> None:
        layer = self._fp8_layer()
        preact = _T((2, 4, 2048), BF16)
        out = self.mod.shared_down_proj_from_preact(layer, preact)
        self.assertEqual((out.shape, out.dtype), ((2, 4, 4096), BF16))
        (grid, args, _), = self.mod._relu2_fp8_quant_kernel.calls
        self.assertEqual(grid, (8,))
        q, scale = args[1], args[2]
        self.ops.cutlass_scaled_mm.assert_called_once_with(q, layer.weight, scale, layer.weight_scale, out_dtype=BF16)
        self.quant.use_torch_scaled_mm.assert_called_once_with("0", 8, 2048, 4096)
        self.torch._scaled_mm.assert_not_called()

    def test_shared_down_fast_path_torch_scaled_mm(self) -> None:
        self.quant.use_torch_scaled_mm.return_value = True
        layer = self._fp8_layer(mode="1")
        out = self.mod.shared_down_proj_from_preact(layer, _T((4096, 2048), BF16))
        self.assertEqual(out.shape, (4096, 4096))
        (_, args, _), = self.mod._relu2_fp8_quant_kernel.calls
        self.torch._scaled_mm.assert_called_once_with(
            args[1], layer.weight, scale_a=args[2], scale_b=layer.weight_scale, out_dtype=BF16
        )
        self.quant.use_torch_scaled_mm.assert_called_once_with("1", 4096, 2048, 4096)
        self.ops.cutlass_scaled_mm.assert_not_called()

    def test_shared_down_fallbacks_call_layer_unchanged(self) -> None:
        cases = {
            "other quant method": (dict(quant_method=object()), _T((8, 2048), BF16)),
            "cpu input": ({}, _T((8, 2048), BF16, is_cuda=False)),
            "fp32 input": ({}, _T((8, 2048), FP32)),
            "bias": (dict(bias=_T((4096,), BF16)), _T((8, 2048), BF16)),
            "all-reduce in layer": (dict(reduce_results=True), _T((8, 2048), BF16)),
            "input split in layer": (dict(input_is_parallel=False), _T((8, 2048), BF16)),
        }
        for name, (overrides, preact) in cases.items():
            with self.subTest(name):
                layer = mock.Mock(return_value=("out", None), **self._fp8_layer(**overrides).__dict__)
                self.assertEqual(self.mod.shared_down_proj_from_preact(layer, preact), "out")
                layer.assert_called_once_with(("relu2", preact))
        layer = mock.Mock(return_value="plain")  # layers built with return_bias=False
        self.assertEqual(self.mod.shared_down_proj_from_preact(layer, _T((8, 2048), BF16)), "plain")
        self.assertEqual(self.mod._relu2_fp8_quant_kernel.calls, [])
        self.ops.cutlass_scaled_mm.assert_not_called()

    # fused_nope_qk_norm

    def test_nope_qk_norm_launch_and_outputs(self) -> None:
        qkv = _T((8, 2560), BF16)
        qw, kw_ = _T((128,), BF16), _T((128,), FP32)
        q, k, v = self.mod.fused_nope_qk_norm(qkv, qw, kw_, 1e-5, 2048, 256)
        self.assertEqual((q.shape, q.dtype, k.shape, k.dtype), ((8, 2048), BF16, (8, 256), BF16))
        self.assertEqual((v.shape, v.base, v.stride(0)), ((8, 256), qkv, 2560))
        (grid, args, kw), = self.mod._nope_qk_norm_kernel.calls
        self.assertEqual(grid, (8,))
        self.assertEqual(args, (qkv, qw, kw_, q, k, 2560, 1e-5))
        self.assertEqual(
            (kw["NQ"], kw["NQ_PAD"], kw["NK"], kw["NK_PAD"], kw["D"], kw["D_PAD"]), (16, 16, 2, 2, 128, 128)
        )

    def test_nope_qk_norm_padded_heads_and_row_stride(self) -> None:
        qkv = _T((5, 1536 + 2 * 384), FP16, strides=(4096, 1))
        self.mod.fused_nope_qk_norm(qkv, _T((128,)), _T((128,)), 1e-6, 1536, 384)
        (_, args, kw), = self.mod._nope_qk_norm_kernel.calls
        self.assertIs(args[0], qkv)
        self.assertEqual(args[5], 4096)
        self.assertEqual((kw["NQ"], kw["NQ_PAD"], kw["NK"], kw["NK_PAD"]), (12, 16, 3, 4))

    def test_nope_qk_norm_empty_batch_skips_launch(self) -> None:
        q, k, v = self.mod.fused_nope_qk_norm(_T((0, 2560)), _T((128,)), _T((128,)), 1e-5, 2048, 256)
        self.assertEqual((q.shape, k.shape, v.shape), ((0, 2048), (0, 256), (0, 256)))
        self.assertEqual(self.mod._nope_qk_norm_kernel.calls, [])

    def test_nope_qk_norm_rejects_bad_inputs(self) -> None:
        w = _T((128,))
        cases = [
            (_T((8, 2048 + 256)), w, w, 2048, 256, 128),             # missing v
            (_T((2560,)), w, w, 2048, 256, 128),                     # 1D
            (_T((8, 2560), is_cuda=False), w, w, 2048, 256, 128),    # CPU
            (_T((8, 2000 + 512)), w, w, 2000, 256, 128),             # q_size not whole heads
            (_T((8, 2560)), _T((64,)), w, 2048, 256, 128),           # q weight size
            (_T((8, 2560)), w, _T((256,)), 2048, 256, 128),          # k weight size
            (_T((8, 2560)), w, w, 2048, 256, 0),                     # head_dim
        ]
        for qkv, qw, kw_, q_size, kv_size, head_dim in cases:
            with self.assertRaises(ValueError):
                self.mod.fused_nope_qk_norm(qkv, qw, kw_, 1e-5, q_size, kv_size, head_dim)
        self.assertEqual(self.mod._nope_qk_norm_kernel.calls, [])


class TestFusedPrefillOpsCuda(unittest.TestCase):
    """Numerical parity against the unfused PyTorch / vLLM paths, and CUDAGraph replay."""

    def setUp(self) -> None:
        try:
            import torch
            import triton  # noqa: F401
            from vllm import _custom_ops as ops
        except ImportError:
            self.skipTest("torch/triton/vllm not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required")
        if torch.cuda.get_device_capability(0) < (8, 9):
            self.skipTest("FP8 E4M3 needs SM89+")
        sys.modules.pop(MOD, None)
        self.mod = importlib.import_module(MOD)
        self.torch, self.ops = torch, ops
        torch.manual_seed(0)

    def _cos(self, a, b) -> float:
        return self.torch.nn.functional.cosine_similarity(
            a.reshape(-1).double(), b.reshape(-1).double(), dim=0
        ).item()

    def _graph_replay(self, fn, inp):
        """Capture `fn(inp)`, refill `inp` in place, replay, and return (graph outputs, eager outputs)."""
        torch = self.torch
        fn(inp)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = fn(inp)
        inp.copy_(torch.randn_like(inp) * 3)
        g.replay()
        torch.cuda.synchronize()
        return outs, fn(inp)

    # relu2_per_token_fp8_quant

    def _check_relu2(self, x) -> None:
        torch = self.torch
        ref_q, ref_s = self.ops.scaled_fp8_quant(torch.relu(x).square(), use_per_token_if_dynamic=True)
        q, s = self.mod.relu2_per_token_fp8_quant(x)
        self.assertEqual((q.dtype, q.shape, s.dtype, s.shape), (torch.float8_e4m3fn, x.shape, torch.float32, ref_s.shape))
        torch.testing.assert_close(s, ref_s, rtol=1e-3, atol=0)
        mismatch = (q.view(torch.uint8) != ref_q.view(torch.uint8)).float().mean().item()
        self.assertLessEqual(mismatch, 1e-4)
        self.assertGreaterEqual(self._cos(q.float() * s, ref_q.float() * ref_s), 0.99999)

    def test_relu2_fp8_matches_scaled_fp8_quant(self) -> None:
        torch = self.torch
        for m, k in ((8, 2048), (4096, 2048), (8192, 2048), (64, 8192), (33, 6144), (7, 320)):
            with self.subTest(m=m, k=k):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 3
                x[0] = -x[0].abs()  # all-zero activation row: exercises the scale floor
                self._check_relu2(x)
        self._check_relu2(torch.randn((64, 2048), device="cuda", dtype=torch.float16))
        wide = torch.randn((16, 4096), device="cuda", dtype=torch.bfloat16)
        self._check_relu2(wide[:, :2048])

    def test_relu2_fp8_cudagraph_replay(self) -> None:
        torch = self.torch
        x = torch.randn((4096, 2048), device="cuda", dtype=torch.bfloat16)
        (gq, gs), (eq, es) = self._graph_replay(self.mod.relu2_per_token_fp8_quant, x)
        self.assertTrue(torch.equal(gq.view(torch.uint8), eq.view(torch.uint8)))
        self.assertTrue(torch.equal(gs, es))

    def test_shared_down_proj_matches_layer_apply(self) -> None:
        torch = self.torch
        from spark_ergo.vllm_plugin.ergo_exl3_quant import fp8_per_token_linear_method_cls

        cls = fp8_per_token_linear_method_cls()
        method = object.__new__(cls)  # skip vLLM config lookups in __init__
        q_w, w_s = self.ops.scaled_fp8_quant(
            torch.randn((4096, 2048), device="cuda", dtype=torch.bfloat16) * 0.02, use_per_token_if_dynamic=True
        )
        layer = types.SimpleNamespace(
            quant_method=method, weight=q_w.t(), weight_scale=w_s.reshape(1, -1),
            bias=None, reduce_results=False, input_is_parallel=True,
        )
        for mode in ("0", "1"):
            method.scaled_mm_mode = mode
            for m in (8, 4096):
                with self.subTest(mode=mode, m=m):
                    preact = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16) * 3
                    ref = cls.apply(method, layer, torch.relu(preact).square())
                    out = self.mod.shared_down_proj_from_preact(layer, preact)
                    self.assertEqual((out.shape, out.dtype), (ref.shape, ref.dtype))
                    self.assertGreaterEqual(self._cos(out, ref), 0.99999)
        method.scaled_mm_mode = "0"
        preact = torch.randn((4096, 2048), device="cuda", dtype=torch.bfloat16)
        g_out, e_out = self._graph_replay(lambda p: self.mod.shared_down_proj_from_preact(layer, p), preact)
        self.assertTrue(torch.equal(g_out, e_out))

    # fused_nope_qk_norm

    def _ref_heads(self, x, w, eps: float, head_dim: int):
        xf = x.float().reshape(x.shape[0], -1, head_dim)
        out = xf * self.torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()
        return out.reshape(x.shape[0], -1)

    def _check_nope(self, qkv, eps: float = 1e-5) -> None:
        torch = self.torch
        qw = (1 + 0.1 * torch.randn(128, device="cuda")).to(torch.bfloat16)
        kw = 1 + 0.1 * torch.randn(128, device="cuda")
        q, k, v = self.mod.fused_nope_qk_norm(qkv, qw, kw, eps, 2048, 256)
        rq = self._ref_heads(qkv[:, :2048], qw, eps, 128)
        rk = self._ref_heads(qkv[:, 2048:2304], kw, eps, 128)
        for got, ref in ((q, rq), (k, rk)):
            self.assertEqual(got.dtype, qkv.dtype)
            self.assertTrue(got.is_contiguous())
            # vs FP32: only the final BF16 rounding (<= 2^-9 relative) separates them
            torch.testing.assert_close(got.float(), ref, rtol=1e-2, atol=1e-2)
            self.assertGreaterEqual(self._cos(got, ref), 0.99999)
        ref_v = qkv.split([2048, 256, 256], dim=-1)[2]
        self.assertEqual((v.shape, v.stride(), v.data_ptr()), (ref_v.shape, ref_v.stride(), ref_v.data_ptr()))

    def test_nope_qk_norm_matches_fp32_rmsnorm(self) -> None:
        torch = self.torch
        for m in (8, 4096, 8192):
            with self.subTest(m=m):
                self._check_nope(torch.randn((m, 2560), device="cuda", dtype=torch.bfloat16) * 2)
        wide = torch.randn((8, 4096), device="cuda", dtype=torch.bfloat16)
        self._check_nope(wide[:, :2560])
        self._check_nope(torch.randn((64, 2560), device="cuda", dtype=torch.float16), eps=1e-6)

    def test_nope_qk_norm_cudagraph_replay(self) -> None:
        torch = self.torch
        qw = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        kw = torch.ones(128, device="cuda", dtype=torch.bfloat16) * 0.5
        qkv = torch.randn((4096, 2560), device="cuda", dtype=torch.bfloat16)
        (gq, gk, _), (eq, ek, _) = self._graph_replay(
            lambda t: self.mod.fused_nope_qk_norm(t, qw, kw, 1e-5, 2048, 256), qkv
        )
        self.assertTrue(torch.equal(gq, eq))
        self.assertTrue(torch.equal(gk, ek))


if __name__ == "__main__":
    unittest.main()
