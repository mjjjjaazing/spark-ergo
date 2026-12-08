"""SM121 W8A16 FP8 GEMV: CPU dispatch tests (stubbed torch/vLLM), GB10 parity and
CUDAGraph tests, and an opt-in cold-DRAM bandwidth benchmark
(`SPARK_ERGO_GEMV_BENCH=1 python3 -m unittest tests/test_fp8_gemv_sm121.py -k Bench`)."""

from __future__ import annotations

import importlib
import math
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_fp8_dense import _FakeTensor, _stub_modules  # noqa: E402

_MOD = "spark_ergo.vllm_plugin.ergo_exl3_quant"
_GEMV = "spark_ergo.vllm_plugin.fp8_gemv_sm121"
# TP4 per-rank (K, N) of the dense FP8 layers.
_SHAPES = {
    "wqkv": (8192, 2560),
    "wo": (2048, 8192),
    "shared_up": (8192, 2048),
    "shared_down": (2048, 8192),
    "dense0": (8192, 8192),
}
_MS = (1, 6, 7, 8, 16)


class _T(_FakeTensor):
    """`_FakeTensor` with the attributes `fp8_gemv_sm121.supports` reads."""

    is_cuda = True
    device = "cuda:0"

    def __init__(self, shape, dtype="bfloat16", contiguous=True, stride=None) -> None:
        super().__init__(shape, dtype, contiguous)
        self.stride_ = stride or tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))

    def stride(self):
        return self.stride_

    def numel(self) -> int:
        return math.prod(self.shape)

    def reshape(self, *shape):
        return _T(_FakeTensor.reshape(self, *shape).shape, self.dtype)

    def view(self, *shape):
        return _T(shape, self.dtype)


class TestGemvDispatch(unittest.TestCase):
    """Env gating and which path `apply` takes with the GEMV enabled."""

    def setUp(self) -> None:
        self.mods = _stub_modules()
        torch = self.mods["torch"]
        torch.float32, torch.float8_e4m3fn = "fp32", "fp8"
        patch = mock.patch.dict(sys.modules, self.mods)
        patch.start()
        self.addCleanup(patch.stop)
        for name in (_MOD, _GEMV):
            sys.modules.pop(name, None)
        self.mod = importlib.import_module(_MOD)
        self.ops = self.mods["vllm._custom_ops"]
        self.ops.scaled_fp8_quant = mock.Mock(
            side_effect=lambda x, **_: (_T(x.shape, "fp8"), _T((x.shape[0], 1), "fp32"))
        )
        self.ops.cutlass_scaled_mm = mock.Mock(
            side_effect=lambda a, b, sa, sb, out_dtype, bias=None: _T((a.shape[0], b.shape[1]), out_dtype)
        )
        torch.ops = types.SimpleNamespace(_C=types.SimpleNamespace(cutlass_scaled_mm=mock.Mock()))
        self.launch = mock.Mock(
            side_effect=lambda x, w, s, b, out=None: out if out is not None else _T((x.shape[0], w.shape[1]))
        )
        gemv_patch = mock.patch.object(self.mod.fp8_gemv_sm121, "fp8_gemv_sm121", self.launch)
        gemv_patch.start()
        self.addCleanup(gemv_patch.stop)
        self.cls = self.mod.fp8_per_token_linear_method_cls()

    def _config(self, env: dict[str, str]):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("SPARK_ERGO_")}
        with mock.patch.dict(os.environ, {**clean, "SPARK_ERGO_FP8_DENSE": "1", **env}, clear=True):
            return self.mod.ErgoExl3Config({
                "quant_method": "exl3",
                "codebook": "mcg",
                "bits_per_weight": 2.5,
                "quantized_scope": "routed_experts_only",
                "widths": {"head": 6, "dense": [6] * 8},
            })

    def test_env_gate(self) -> None:
        linear = self.mods["vllm.model_executor.layers.linear"]
        cases = (
            ({}, 0),
            ({"SPARK_ERGO_SM121_FP8_GEMV": "0"}, 0),
            ({"SPARK_ERGO_SM121_FP8_GEMV_MAX_M": "8"}, 0),
            ({"SPARK_ERGO_SM121_FP8_GEMV": "1"}, 16),
            ({"SPARK_ERGO_SM121_FP8_GEMV": "1", "SPARK_ERGO_SM121_FP8_GEMV_MAX_M": "8"}, 8),
            ({"SPARK_ERGO_SM121_FP8_GEMV": "1", "SPARK_ERGO_SM121_FP8_GEMV_MAX_M": "64"}, 16),
        )
        for env, want in cases:
            cfg = self._config(env)
            m = cfg.get_quant_method(linear.LinearBase(), "model.layers.5.attention.wqkv")
            self.assertEqual(type(m).__name__, "ErgoFp8PerTokenLinearMethod", env)
            self.assertEqual(m.gemv_max_m, want, env)
        # Instances built without __init__ (e.g. by tests) keep the GEMV off.
        self.assertEqual(self.cls.__new__(self.cls).gemv_max_m, 0)

    def _layer(self, k: int, n: int):
        return types.SimpleNamespace(
            weight=_T((k, n), "fp8", stride=(1, k)), weight_scale=_T((1, n), "fp32")
        )

    def _apply(self, max_m: int, x, k: int, n: int, bias=None, out=None):
        self.launch.reset_mock()
        self.ops.scaled_fp8_quant.reset_mock()
        return self.cls("0", max_m).apply(self._layer(k, n), x, bias, out=out)

    def test_gemv_off_is_noop(self) -> None:
        k, n = _SHAPES["wqkv"]
        self._apply(0, _T((8, k)), k, n)
        self.launch.assert_not_called()
        self.ops.scaled_fp8_quant.assert_called_once()

    def test_gemv_small_m(self) -> None:
        k, n = _SHAPES["wqkv"]
        for m in _MS:
            for bias in (None, _T((n,))):
                got = self._apply(16, _T((m, k)), k, n, bias)
                self.assertEqual(got.shape, (m, n))
                self.ops.scaled_fp8_quant.assert_not_called()
                x, w, s, b = self.launch.call_args.args
                self.assertEqual(x.shape, (m, k))
                self.assertEqual(w.shape, (k, n))
                self.assertIs(b, bias)
        got = self._apply(16, _T((2, 4, k)), k, n)
        self.assertEqual(got.shape, (2, 4, n))
        self.launch.assert_called_once()

    def test_gemv_out(self) -> None:
        k, n = _SHAPES["wo"]
        dst = _T((8, n))
        self.assertIs(self._apply(16, _T((8, k)), k, n, out=dst), dst)
        self.assertEqual(dst.copied, [])
        self.assertEqual(self.launch.call_args.kwargs["out"].shape, (8, n))
        # Non-contiguous or wrong-dtype out: computed into a temporary, then copied in.
        for dst in (_T((8, n), contiguous=False), _T((8, n), "float16")):
            self.assertIs(self._apply(16, _T((8, k)), k, n, out=dst), dst)
            self.assertIsNone(self.launch.call_args.kwargs.get("out"))
            self.assertEqual(len(dst.copied), 1)

    def test_fallbacks(self) -> None:
        k, n = _SHAPES["wqkv"]
        fallbacks = (
            (16, _T((17, k)), k, None),  # M > 16
            (8, _T((9, k)), k, None),  # M > configured max
            (16, _T((8, k), "float16"), k, None),  # Non-BF16 activations.
            (16, _T((8, 24)), 24, None),  # K % 16 != 0
            (16, _T((8, k)), k, _T((n,), "float16")),  # Bias dtype.
        )
        for max_m, x, kk, bias in fallbacks:
            self._apply(max_m, x, kk, n, bias)
            self.launch.assert_not_called()
            self.ops.scaled_fp8_quant.assert_called_once()
        # Row-major (non-transposed) weight.
        self.launch.reset_mock()
        layer = types.SimpleNamespace(weight=_T((k, n), "fp8"), weight_scale=_T((1, n), "fp32"))
        self.cls("0", 16).apply(layer, _T((8, k)))
        self.launch.assert_not_called()


def _require_sm121(test: unittest.TestCase):
    try:
        import torch
    except ImportError:
        test.skipTest("torch not installed locally")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
        test.skipTest("SM121 CUDA is required")
    gemv = importlib.import_module(_GEMV)
    gemv._load()  # On SM121 a missing build is a failure, not a skip.
    return torch, gemv


def _fp8_weight(torch, k: int, n: int):
    """Per-channel E4M3 weight in the layout `ErgoFp8PerTokenLinearMethod` stores."""
    w = torch.randn(n, k, device="cuda") * 0.02
    scale = w.abs().amax(dim=1) / 448.0
    q = (w / scale[:, None]).to(torch.float8_e4m3fn)
    return q.t(), scale.reshape(1, n).contiguous(), q.float() * scale[:, None]


class TestGemvCuda(unittest.TestCase):
    """Parity against an FP32 reference on the dequantized FP8 weight."""

    def setUp(self) -> None:
        self.torch, self.gemv = _require_sm121(self)
        self.torch.manual_seed(0)

    def _check(self, out, x, w_deq, bias, tag: str) -> None:
        torch = self.torch
        ref = x.float() @ w_deq.t()
        if bias is not None:
            ref = ref + bias.float()
        out = out.float()
        err = (out - ref).abs()
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        msg = f"{tag}: max_abs={err.max().item():.4g} cos={cos:.8f} max|ref|={ref.abs().max().item():.3g}"
        self.assertTrue(torch.isfinite(out).all(), msg)
        # BF16 output rounding is up to half an ulp (2^-9 relative), so the bound is relative
        # past |ref| = 1: 1e-2 absolute below that.
        self.assertTrue(bool((err <= 1e-2 + 2.0**-8 * ref.abs()).all()), msg)
        self.assertGreaterEqual(cos, 0.99999, msg)

    def test_parity_ergo_shapes(self) -> None:
        torch = self.torch
        for name, (k, n) in _SHAPES.items():
            w_t, scale, w_deq = _fp8_weight(torch, k, n)
            for m in _MS:
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                for with_bias in (False, True):
                    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
                    tag = f"{name} M={m} bias={with_bias}"
                    got = self.gemv.fp8_gemv_sm121(x, w_t, scale, bias)
                    self.assertEqual((tuple(got.shape), got.dtype), ((m, n), torch.bfloat16), tag)
                    self._check(got, x, w_deq, bias, tag)
                    dst = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
                    self.assertIs(self.gemv.fp8_gemv_sm121(x, w_t, scale, bias, out=dst), dst, tag)
                    self.assertTrue(torch.equal(dst, got), f"{tag} out=")

    def test_tails_and_all_m(self) -> None:
        # K not a multiple of 512, K < 512, N not a multiple of 8, every M in 1..16.
        torch = self.torch
        for k, n in ((16, 13), (528, 24), (1040, 9), (2048, 2050)):
            w_t, scale, w_deq = _fp8_weight(torch, k, n)
            for m in range(1, 17):
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
                self._check(self.gemv.fp8_gemv_sm121(x, w_t, scale, bias), x, w_deq, bias, f"K={k} N={n} M={m}")

    def test_out_row_slice_untouched_neighbours(self) -> None:
        torch = self.torch
        k, n = _SHAPES["wo"]
        w_t, scale, w_deq = _fp8_weight(torch, k, n)
        buf = torch.full((24, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
        self.gemv.fp8_gemv_sm121(x, w_t, scale, out=buf[8:16])
        self._check(buf[8:16], x, w_deq, None, "row slice")
        self.assertTrue(torch.isnan(buf[:8]).all() and torch.isnan(buf[16:]).all())

    def test_cudagraph_replay_matches_eager(self) -> None:
        torch = self.torch
        for name in ("wqkv", "wo"):
            k, n = _SHAPES[name]
            w_t, scale, _ = _fp8_weight(torch, k, n)
            bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.gemv.fp8_gemv_sm121(x, w_t, scale, bias)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.gemv.fp8_gemv_sm121(x, w_t, scale, bias)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, self.gemv.fp8_gemv_sm121(x, w_t, scale, bias)), name)

    def test_linear_method_uses_gemv(self) -> None:
        torch = self.torch
        try:
            from vllm import _custom_ops as ops
        except ImportError:
            self.skipTest("vLLM is required")
        cls = importlib.import_module(_MOD).fp8_per_token_linear_method_cls()
        method = cls.__new__(cls)
        method.scaled_mm_mode, method.gemv_max_m = "0", 16
        k, n = _SHAPES["wqkv"]
        layer = torch.nn.Module()
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        method.process_weights_after_loading(layer)
        w_deq = layer.weight.float().t() * layer.weight_scale.reshape(-1, 1)
        no_quant = mock.patch.object(ops, "scaled_fp8_quant", side_effect=AssertionError("W8A8 path"))
        for m in (1, 8, 16):
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            with no_quant:
                self._check(method.apply(layer, x), x, w_deq, None, f"apply M={m}")
                dst = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                self.assertIs(method.apply(layer, x, out=dst), dst)
        x3 = torch.randn(2, 4, k, dtype=torch.bfloat16, device="cuda")
        with no_quant:
            got = method.apply(layer, x3)
        self.assertEqual(tuple(got.shape), (2, 4, n))
        self._check(got.reshape(8, n), x3.reshape(8, k), w_deq, None, "apply 3D")
        x17 = torch.randn(17, k, dtype=torch.bfloat16, device="cuda")
        with mock.patch.object(ops, "scaled_fp8_quant", wraps=ops.scaled_fp8_quant) as quant:
            method.apply(layer, x17)
        quant.assert_called_once()


def cold_us(run, copies: int, iters: int = 50) -> float:
    """Mean µs per `run(i)` call, cycling `i` over `copies` weight sets so each call reads cold DRAM."""
    import torch

    for i in range(copies):
        run(i)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for i in range(iters):
        run(i % copies)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


@unittest.skipUnless(os.environ.get("SPARK_ERGO_GEMV_BENCH") == "1", "set SPARK_ERGO_GEMV_BENCH=1")
class TestGemvBench(unittest.TestCase):
    """Prints cold-weight GB/s of the GEMV and of the W8A8 quant + CUTLASS path it replaces."""

    def test_bench(self) -> None:
        torch, gemv = _require_sm121(self)
        try:
            from vllm import _custom_ops as ops
        except ImportError:
            ops = None
        rotate_bytes = 256 << 20  # Well past the 24 MiB L2.
        for name, (k, n) in _SHAPES.items():
            copies = max(2, math.ceil(rotate_bytes / (k * n)))
            weights = [_fp8_weight(torch, k, n)[:2] for _ in range(copies)]
            for m in (1, 8, 16):
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                us = cold_us(lambda i: gemv.fp8_gemv_sm121(x, *weights[i], out=out), copies)
                line = f"{name:12s} M={m:2d} K={k} N={n}: gemv {us:7.1f} us {k * n / us / 1e3:6.1f} GB/s"
                if ops is not None:
                    def w8a8(i):
                        w_t, w_scale = weights[i]
                        q_x, s_x = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                        torch.ops._C.cutlass_scaled_mm(out, q_x, w_t, s_x, w_scale, None)

                    us8 = cold_us(w8a8, copies)
                    line += f" | quant+cutlass {us8:7.1f} us {k * n / us8 / 1e3:6.1f} GB/s"
                print(line, flush=True)
            del weights
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
