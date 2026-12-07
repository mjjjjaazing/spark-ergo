"""FP8 dense linear method: CPU dispatch tests (stubbed torch/vLLM) plus SM121
CUDA parity and CUDAGraph tests for the per-token / per-channel W8A8 path."""

from __future__ import annotations

import importlib
import math
import os
import sys
import types
import unittest
from unittest import mock

_MOD = "spark_ergo.vllm_plugin.ergo_exl3_quant"
_ENV_KEYS = (
    "SPARK_ERGO_FP8_DENSE",
    "SPARK_ERGO_FP8_DENSE_PER_TOKEN",
    "SPARK_ERGO_FP8_DENSE_TORCH_SCALED_MM",
)
_DENSE_PREFIXES = (
    "model.layers.0.feed_forward.up",
    "model.layers.0.feed_forward.down",
    "model.layers.5.attention.wqkv",
    "model.layers.5.attention.wo",
    "model.layers.5.feed_forward.shared_up_proj",
    "model.layers.5.feed_forward.shared_down_proj",
)
# TP4 per-rank (K, N) of the dense FP8 layers.
_SHAPES = {
    "wqkv": (8192, 2560),
    "wo": (2048, 8192),
    "shared_up": (8192, 2048),
    "shared_down": (2048, 8192),
}


def _stub_modules() -> dict[str, types.ModuleType]:
    def cls(name: str, base: type = object, **attrs) -> type:
        return type(name, (base,), attrs)

    mods = {name: types.ModuleType(name) for name in (
        "torch", "torch.nn", "vllm", "vllm._custom_ops", "vllm.model_executor",
        "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.linear", "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.online",
        "vllm.model_executor.layers.quantization.online.fp8",
        "vllm.model_executor.layers.vocab_parallel_embedding",
    )}
    torch = mods["torch"]
    torch.bfloat16, torch.float16 = "bfloat16", "float16"
    torch.nn = mods["torch.nn"]
    torch.nn.Module, torch.nn.Parameter = cls("Module"), cls("Parameter")
    mods["vllm"]._custom_ops = mods["vllm._custom_ops"]

    moe = mods["vllm.model_executor.layers.fused_moe"]
    moe.FusedMoEConfig, moe.RoutedExperts = cls("FusedMoEConfig"), cls("RoutedExperts")
    moe.FusedMoEMethodBase = cls("FusedMoEMethodBase", __init__=lambda self, moe_cfg: None)

    linear = mods["vllm.model_executor.layers.linear"]
    linear.LinearBase, linear.LinearMethodBase = cls("LinearBase"), cls("LinearMethodBase")
    linear.UnquantizedLinearMethod = cls("UnquantizedLinearMethod", linear.LinearMethodBase)

    quant = mods["vllm.model_executor.layers.quantization"]
    quant.QUANTIZATION_METHODS = []
    quant.QuantizationConfig = cls("QuantizationConfig")
    quant.register_quantization_config = lambda name: (lambda c: c)

    mods["vllm.model_executor.layers.quantization.online.fp8"].Fp8PerTensorOnlineLinearMethod = cls(
        "Fp8PerTensorOnlineLinearMethod", linear.LinearMethodBase
    )

    vocab = mods["vllm.model_executor.layers.vocab_parallel_embedding"]
    vocab.VocabParallelEmbedding = cls("VocabParallelEmbedding")
    vocab.ParallelLMHead = cls("ParallelLMHead", vocab.VocabParallelEmbedding)
    return mods


class TestFp8DenseDispatch(unittest.TestCase):
    """Which quant method each Ergo layer gets under the FP8 dense env flags."""

    def setUp(self) -> None:
        self.mods = _stub_modules()
        patch = mock.patch.dict(sys.modules, self.mods)
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(_MOD, None)
        self.mod = importlib.import_module(_MOD)
        self.linear = self.mods["vllm.model_executor.layers.linear"]
        self.per_tensor = self.mods[
            "vllm.model_executor.layers.quantization.online.fp8"
        ].Fp8PerTensorOnlineLinearMethod

    def _config(self, env: dict[str, str], scope: str = "routed_experts_only"):
        clean = {k: v for k, v in os.environ.items() if k not in _ENV_KEYS}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            return self.mod.ErgoExl3Config({
                "quant_method": "exl3",
                "codebook": "mcg",
                "bits_per_weight": 2.5,
                "quantized_scope": scope,
                "widths": {"head": 6, "dense": [6] * 8},
            })

    def _method(self, cfg, prefix: str):
        return cfg.get_quant_method(self.linear.LinearBase(), prefix)

    def test_per_token_is_default_for_fp8_dense_layers(self) -> None:
        cfg = self._config({"SPARK_ERGO_FP8_DENSE": "1"})
        for prefix in _DENSE_PREFIXES:
            m = self._method(cfg, prefix)
            self.assertEqual(type(m).__name__, "ErgoFp8PerTokenLinearMethod", prefix)
            # Inherits the online base's meta-device loading path.
            self.assertIsInstance(m, self.per_tensor, prefix)
            self.assertEqual(m.scaled_mm_mode, "0", prefix)

    def test_per_token_explicit_and_scaled_mm_mode_passthrough(self) -> None:
        cfg = self._config({
            "SPARK_ERGO_FP8_DENSE": "1",
            "SPARK_ERGO_FP8_DENSE_PER_TOKEN": "1",
            "SPARK_ERGO_FP8_DENSE_TORCH_SCALED_MM": "auto",
        })
        m = self._method(cfg, "model.layers.3.attention.wqkv")
        self.assertEqual(type(m).__name__, "ErgoFp8PerTokenLinearMethod")
        self.assertEqual(m.scaled_mm_mode, "auto")

    def test_per_token_off_falls_back_to_per_tensor(self) -> None:
        cfg = self._config({"SPARK_ERGO_FP8_DENSE": "1", "SPARK_ERGO_FP8_DENSE_PER_TOKEN": "0"})
        for prefix in _DENSE_PREFIXES:
            self.assertIs(type(self._method(cfg, prefix)), self.per_tensor, prefix)

    def test_fp8_dense_off_keeps_bf16_dense(self) -> None:
        for env in ({}, {"SPARK_ERGO_FP8_DENSE": "0"}, {"SPARK_ERGO_FP8_DENSE_PER_TOKEN": "1"}):
            cfg = self._config(env)
            for prefix in _DENSE_PREFIXES:
                self.assertIs(
                    type(self._method(cfg, prefix)), self.linear.UnquantizedLinearMethod, (env, prefix)
                )

    def test_non_dense_layers_unchanged_under_fp8_dense(self) -> None:
        cfg = self._config({"SPARK_ERGO_FP8_DENSE": "1"})
        self.assertIs(
            type(self._method(cfg, "model.layers.3.feed_forward.gate")),
            self.linear.UnquantizedLinearMethod,
        )
        vocab = self.mods["vllm.model_executor.layers.vocab_parallel_embedding"]
        self.assertIsNone(cfg.get_quant_method(vocab.ParallelLMHead(), "lm_head"))
        self.assertIsNone(cfg.get_quant_method(vocab.VocabParallelEmbedding(), "model.embed_tokens"))
        experts = self.mods["vllm.model_executor.layers.fused_moe"].RoutedExperts()
        experts.moe_config = object()
        moe = cfg.get_quant_method(experts, "model.layers.3.feed_forward.experts")
        self.assertIsInstance(moe, self.mod.ErgoExl3MoEMethod)

    def test_full_exl3_scope_ignores_fp8_dense(self) -> None:
        cfg = self._config({"SPARK_ERGO_FP8_DENSE": "1"}, scope="all")
        self.assertFalse(cfg.fp8_dense)
        for prefix in _DENSE_PREFIXES:
            m = self._method(cfg, prefix)
            self.assertIsInstance(m, self.mod.ErgoExl3LinearMethod, prefix)
            needs_scale = prefix.endswith((".feed_forward.down", ".shared_down_proj"))
            self.assertEqual(m.dynamic_fp16_scale, needs_scale, prefix)
        vocab = self.mods["vllm.model_executor.layers.vocab_parallel_embedding"]
        head = cfg.get_quant_method(vocab.ParallelLMHead(), "lm_head")
        self.assertIsInstance(head, self.mod.ErgoExl3LinearMethod)
        self.assertEqual(head.bits, 6)

    def test_torch_scaled_mm_dispatch(self) -> None:
        use = self.mod.use_torch_scaled_mm
        for (k, n) in _SHAPES.values():
            for m in (1, 8, 64, 1023, 1024, 8192):
                self.assertFalse(use("0", m, k, n))
                self.assertFalse(use("garbage", m, k, n))
                self.assertEqual(use("1", m, k, n), m >= 1024)
                self.assertEqual(use("auto", m, k, n), m >= 1024 and (k, n) == _SHAPES["wqkv"])


class _FakeTensor:
    """Shape/dtype-only tensor stand-in that records what gets copied into it."""

    def __init__(self, shape, dtype="bfloat16", contiguous: bool = True) -> None:
        self.shape, self.dtype, self.contiguous_ = tuple(shape), dtype, contiguous
        self.copied: list[_FakeTensor] = []

    def reshape(self, *shape):
        known = math.prod(s for s in shape if s != -1)
        return _FakeTensor((math.prod(self.shape) // known if s == -1 else s for s in shape), self.dtype)

    def contiguous(self):
        return self

    def is_contiguous(self) -> bool:
        return self.contiguous_

    def copy_(self, src):
        self.copied.append(src)
        return self

    def __add__(self, other):
        return _FakeTensor(self.shape, self.dtype)


class TestFp8PerTokenOutDispatch(unittest.TestCase):
    """`apply(..., out=)`: which GEMM entry point runs and whether a copy into `out` happens."""

    def setUp(self) -> None:
        mods = _stub_modules()
        patch = mock.patch.dict(sys.modules, mods)
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(_MOD, None)
        self.torch, self.ops = mods["torch"], mods["vllm._custom_ops"]
        self.ops.scaled_fp8_quant = mock.Mock(
            side_effect=lambda x, **_: (_FakeTensor(x.shape, "fp8"), _FakeTensor((x.shape[0], 1), "fp32"))
        )
        self.ops.cutlass_scaled_mm = mock.Mock(
            side_effect=lambda a, b, sa, sb, out_dtype, bias=None: _FakeTensor((a.shape[0], b.shape[1]), out_dtype)
        )
        self.torch._scaled_mm = mock.Mock(
            side_effect=lambda a, b, **kw: _FakeTensor((a.shape[0], b.shape[1]), kw["out_dtype"])
        )
        self.raw = mock.Mock()
        self.torch.ops = types.SimpleNamespace(_C=types.SimpleNamespace(cutlass_scaled_mm=self.raw))
        self.cls = importlib.import_module(_MOD).fp8_per_token_linear_method_cls()

    def _layer(self, k: int, n: int):
        return types.SimpleNamespace(weight=_FakeTensor((k, n), "fp8"), weight_scale=_FakeTensor((1, n), "fp32"))

    def test_cutlass_writes_straight_into_out(self) -> None:
        k, n = _SHAPES["wo"]
        layer = self._layer(k, n)
        for m in (8, 1024, 4096):
            for bias in (None, _FakeTensor((n,))):
                self.raw.reset_mock()
                self.ops.cutlass_scaled_mm.reset_mock()
                dst = _FakeTensor((m, n))
                got = self.cls("0").apply(layer, _FakeTensor((m, k)), bias, out=dst)
                self.assertIs(got, dst)
                self.assertEqual(dst.copied, [])
                self.ops.cutlass_scaled_mm.assert_not_called()
                out, q_x, w, s_x, s_w, b = self.raw.call_args.args
                self.assertIs(out, dst)
                self.assertEqual((q_x.shape, q_x.dtype, s_x.shape), ((m, k), "fp8", (m, 1)))
                self.assertIs(w, layer.weight)
                self.assertIs(s_w, layer.weight_scale)
                self.assertIs(b, bias)

    def test_out_none_unchanged(self) -> None:
        k, n = _SHAPES["wqkv"]
        got = self.cls("0").apply(self._layer(k, n), _FakeTensor((2, 64, k)))
        self.assertEqual(got.shape, (2, 64, n))
        self.ops.cutlass_scaled_mm.assert_called_once()
        self.raw.assert_not_called()

    def _assert_copied(self, mode: str, x_shape, k: int, n: int, dst: _FakeTensor) -> None:
        self.raw.reset_mock()
        got = self.cls(mode).apply(self._layer(k, n), _FakeTensor(x_shape), out=dst)
        self.assertIs(got, dst)
        self.raw.assert_not_called()
        self.assertEqual(len(dst.copied), 1)
        self.assertEqual(dst.copied[0].shape, dst.shape)

    def test_fallbacks_copy_into_out(self) -> None:
        k, n = _SHAPES["wo"]
        self._assert_copied("0", (64, k), k, n, _FakeTensor((64, n), contiguous=False))
        self._assert_copied("0", (64, k), k, n, _FakeTensor((64, n), "float16"))
        self._assert_copied("0", (2, 32, k), k, n, _FakeTensor((2, 32, n)))
        self._assert_copied("0", (64, 24), 24, n, _FakeTensor((64, n)))
        self._assert_copied("0", (64, k), k, 40, _FakeTensor((64, 40)))
        self.assertEqual(self.ops.cutlass_scaled_mm.call_count, 5)
        self.torch.ops = types.SimpleNamespace(_C=types.SimpleNamespace())
        self._assert_copied("0", (64, k), k, n, _FakeTensor((64, n)))
        self.torch._scaled_mm.assert_not_called()
        self._assert_copied("1", (4096, k), k, n, _FakeTensor((4096, n)))
        self.torch._scaled_mm.assert_called_once()


def _require_sm121_vllm(test: unittest.TestCase):
    try:
        import torch
    except ImportError:
        test.skipTest("torch not installed locally")
    if not torch.cuda.is_available():
        test.skipTest("CUDA is required")
    if torch.cuda.get_device_capability(0) != (12, 1):
        test.skipTest("SM121 is required")
    try:
        from vllm import _custom_ops as ops
    except ImportError:
        test.skipTest("vLLM is required")
    return torch, ops


class TestFp8PerTokenCuda(unittest.TestCase):
    """Numerics of `ErgoFp8PerTokenLinearMethod` on GB10 against BF16 and an exact FP8 reference."""

    def setUp(self) -> None:
        self.torch, self.ops = _require_sm121_vllm(self)
        self.torch.manual_seed(0)
        self.cls = importlib.import_module(_MOD).fp8_per_token_linear_method_cls()

    def _method(self, mode: str = "0"):
        # Skip the base __init__ (it needs a live vLLM config); only the mode is used.
        m = self.cls.__new__(self.cls)
        m.scaled_mm_mode = mode
        return m

    def _layer(self, k: int, n: int, method):
        torch = self.torch
        layer = torch.nn.Module()
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        method.process_weights_after_loading(layer)
        return layer, w

    def _check(self, out, x, w, bias, layer, tag: str) -> None:
        torch = self.torch
        F = torch.nn.functional
        k, n = w.shape[1], w.shape[0]
        self.assertEqual(tuple(out.shape), (*x.shape[:-1], n), tag)
        self.assertEqual(out.dtype, torch.bfloat16, tag)
        out = out.reshape(-1, n).float()
        x_2d = x.reshape(-1, k).contiguous()
        q_x, s_x = self.ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
        exact = (q_x.float() * s_x) @ (layer.weight.float() * layer.weight_scale)
        ref = F.linear(x_2d, w, bias).float()
        if bias is not None:
            exact = exact + bias.float()
        cos_exact = F.cosine_similarity(out.flatten(), exact.flatten(), dim=0).item()
        cos_bf16 = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        rel_bf16 = ((out - ref).norm() / ref.norm()).item()
        max_err = (out - ref).abs().max().item()
        msg = f"{tag}: cos_exact={cos_exact:.7f} cos_bf16={cos_bf16:.6f} rel={rel_bf16:.4f} max={max_err:.4g}"
        self.assertTrue(torch.isfinite(out).all(), msg)
        # GEMM matches the FP8 operands it was given (layout, transposes, scales).
        self.assertGreaterEqual(cos_exact, 0.99999, msg)
        # E4M3 on both operands: an exact per-token x per-channel GEMM on Gaussian
        # data lands at cos ~0.9993 / rel L2 ~0.037 vs BF16.
        self.assertGreaterEqual(cos_bf16, 0.999, msg)
        self.assertLess(rel_bf16, 0.05, msg)

    def test_weight_layout_and_idempotent_processing(self) -> None:
        torch = self.torch
        method = self._method()
        for name, (k, n) in _SHAPES.items():
            layer, _ = self._layer(k, n, method)
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn, name)
            self.assertEqual(tuple(layer.weight.shape), (k, n), name)
            self.assertEqual(layer.weight.stride(), (1, k), name)
            self.assertEqual(tuple(layer.weight_scale.shape), (1, n), name)
            self.assertEqual(layer.weight_scale.dtype, torch.float32, name)
            self.assertTrue(layer.weight_scale.is_contiguous(), name)
            weight_ptr = layer.weight.data_ptr()
            method.process_weights_after_loading(layer)
            self.assertEqual(layer.weight.data_ptr(), weight_ptr, name)

    def test_parity_cutlass_decode_and_prefill(self) -> None:
        torch = self.torch
        method = self._method("0")
        for name, (k, n) in _SHAPES.items():
            layer, w = self._layer(k, n, method)
            for m in (8, 4096):
                for with_bias in (False, True):
                    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
                    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                    tag = f"{name} M={m} bias={with_bias}"
                    self._check(method.apply(layer, x, bias), x, w, bias, layer, tag)
            x3 = torch.randn(2, 64, k, dtype=torch.bfloat16, device="cuda")
            self._check(method.apply(layer, x3), x3, w, None, layer, f"{name} 3D")

    def test_parity_torch_scaled_mm_prefill(self) -> None:
        torch = self.torch
        method = self._method("1")
        for name, (k, n) in _SHAPES.items():
            layer, w = self._layer(k, n, method)
            for with_bias in (False, True):
                bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
                x = torch.randn(4096, k, dtype=torch.bfloat16, device="cuda")
                try:
                    out = method.apply(layer, x, bias)
                except RuntimeError as exc:
                    self.skipTest(f"row-wise torch._scaled_mm unavailable on this build: {exc}")
                self._check(out, x, w, bias, layer, f"{name} scaled_mm bias={with_bias}")

    def test_direct_apply_on_row_slice(self) -> None:
        # Overlapped attention calls `wo.quant_method.apply(wo, o[lo:hi])` without bias.
        torch = self.torch
        method = self._method()
        k, n = _SHAPES["wo"]
        layer, w = self._layer(k, n, method)
        o = torch.randn(4096, k, dtype=torch.bfloat16, device="cuda")
        full = method.apply(layer, o).float()
        for lo, hi in ((0, 1024), (1024, 4096), (17, 2071)):
            part = method.apply(layer, o[lo:hi])
            self._check(part, o[lo:hi], w, None, layer, f"wo slice {lo}:{hi}")
            torch.testing.assert_close(part.float(), full[lo:hi], rtol=2e-2, atol=2e-2)

    def test_apply_out_is_bitwise_and_in_place(self) -> None:
        torch = self.torch
        method = self._method()
        no_temp = mock.patch.object(self.ops, "cutlass_scaled_mm", side_effect=AssertionError("temporary path"))
        for name, (k, n) in _SHAPES.items():
            layer, _ = self._layer(k, n, method)
            for m in (8, 4096):
                for with_bias in (False, True):
                    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
                    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                    ref = method.apply(layer, x, bias)
                    dst = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
                    with no_temp:
                        got = method.apply(layer, x, bias, out=dst)
                    tag = f"{name} M={m} bias={with_bias}"
                    self.assertIs(got, dst, tag)
                    self.assertTrue(torch.equal(dst, ref), tag)
                    # Non-contiguous out: computed normally, then copied in.
                    dst_t = torch.empty(n, m, dtype=torch.bfloat16, device="cuda").t()
                    self.assertIs(method.apply(layer, x, bias, out=dst_t), dst_t, tag)
                    self.assertTrue(torch.equal(dst_t, ref), tag)

    def test_apply_out_into_row_slices(self) -> None:
        # Overlapped attention writes each wo chunk into rows lo:hi of a persistent buffer.
        torch = self.torch
        method = self._method()
        k, n = _SHAPES["wo"]
        layer, _ = self._layer(k, n, method)
        o = torch.randn(4096, k, dtype=torch.bfloat16, device="cuda")
        buf = torch.full((4096, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        with mock.patch.object(self.ops, "cutlass_scaled_mm", side_effect=AssertionError("temporary path")):
            for lo, hi in ((0, 1024), (1024, 2071), (2071, 4096)):
                view = buf[lo:hi]
                got = method.apply(layer, o[lo:hi], out=view)
                self.assertEqual(got.data_ptr(), buf[lo:hi].data_ptr())
                self.assertTrue(torch.isnan(buf[hi:]).all(), f"rows past {hi} touched")
        for lo, hi in ((0, 1024), (1024, 2071), (2071, 4096)):
            self.assertTrue(torch.equal(buf[lo:hi], method.apply(layer, o[lo:hi])), f"{lo}:{hi}")

    def test_cudagraph_decode_matches_eager(self) -> None:
        torch = self.torch
        method = self._method()
        for name, (k, n) in _SHAPES.items():
            layer, _ = self._layer(k, n, method)
            for with_bias in (False, True):
                bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
                x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        method.apply(layer, x, bias)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = method.apply(layer, x, bias)
                x.copy_(torch.randn_like(x))
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out, method.apply(layer, x, bias)), f"{name} bias={with_bias}"
                )


if __name__ == "__main__":
    unittest.main()
