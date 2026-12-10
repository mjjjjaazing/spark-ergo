"""SM121 single-pass INT8 W8A16 MM: CPU wrapper/dispatch tests (stubbed torch/vLLM), and GB10
parity, CUDAGraph, and latency tests against the chunked `int8_gemv_sm121`."""

from __future__ import annotations

import contextlib
import importlib
import math
import os
import sys
import types
import unittest
from unittest import mock

try:
    from tests.test_dspark_fast_path import _stubbed_model
except ImportError:
    from test_dspark_fast_path import _stubbed_model

_MM = "spark_ergo.vllm_plugin.int8_mm_sm121"
_GEMV = "spark_ergo.vllm_plugin.fp8_gemv_sm121"
_FLAG = "SPARK_ERGO_SM121_INT8_MM"
_SIZES = {"bf16": 2, "fp16": 2, "fp32": 4, "i8": 1}
_K, _N = 8192, 65536  # TP4 per-rank shared LM head.


class _T:
    """Shape/dtype/pointer tensor stand-in for the wrapper's host-side checks."""

    is_cuda = True
    device = "cuda:0"

    def __init__(self, shape, dtype="bf16", ptr=1 << 12, contiguous=True, stride=None) -> None:
        self.shape, self.dtype, self.ptr, self.contiguous_ = tuple(shape), dtype, ptr, contiguous
        self.stride_ = stride or tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))

    def stride(self):
        return self.stride_

    def numel(self) -> int:
        return math.prod(self.shape)

    def is_contiguous(self) -> bool:
        return self.contiguous_

    def contiguous(self):
        return self

    def data_ptr(self) -> int:
        return self.ptr

    def element_size(self) -> int:
        return _SIZES[self.dtype]

    def new_empty(self, shape, dtype=None):
        return _T(shape, dtype or self.dtype, ptr=1 << 30)

    def clone(self):
        return _T(self.shape, self.dtype, ptr=1 << 31)

    def reshape(self, *shape):
        known = math.prod(s for s in shape if s != -1)
        return _T((self.numel() // known if s == -1 else s for s in shape), self.dtype, self.ptr)

    def __getitem__(self, rows: slice):
        start, stop, _ = rows.indices(self.shape[0])
        row_bytes = math.prod(self.shape[1:]) * self.element_size()
        return _T((stop - start, *self.shape[1:]), self.dtype, self.ptr + start * row_bytes)


def _operands(m: int, k: int = _K, n: int = _N, bias: bool = False):
    return (
        _T((m, k)),
        _T((k, n), "i8", stride=(1, k)),
        _T((1, n), "fp32"),
        _T((n,)) if bias else None,
    )


class TestInt8MmWrapper(unittest.TestCase):
    """`supports` gating and 64-row launch slicing, without CUDA."""

    def setUp(self) -> None:
        torch = types.ModuleType("torch")
        torch.bfloat16, torch.float16, torch.float32, torch.int8 = "bf16", "fp16", "fp32", "i8"
        torch.cuda = types.SimpleNamespace(
            device=lambda _: contextlib.nullcontext(),
            current_stream=lambda _: types.SimpleNamespace(cuda_stream=7),
        )
        patch = mock.patch.dict(sys.modules, {"torch": torch})
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(_MM, None)
        self.mm = importlib.import_module(_MM)
        self.run = mock.Mock(return_value=None)
        load = mock.patch.object(self.mm, "_load", return_value=self.run)
        self.load = load.start()
        self.addCleanup(load.stop)

    def test_supports(self) -> None:
        x, w, s, b = _operands(32, bias=True)
        for m in (1, 16, 17, 64, 65, 4096):
            self.assertTrue(self.mm.supports(_T((m, _K)), w, s, b), m)
        self.assertTrue(self.mm.supports(x, w, s))
        rejects = {
            "K % 64": (_T((32, 8208)), _T((8208, _N), "i8", stride=(1, 8208)), s, None),
            "fp16 x": (_T((32, _K), "fp16"), w, s, None),
            "strided x": (_T((32, _K), contiguous=False), w, s, None),
            "fp8 w": (x, _T((_K, _N), "fp8", stride=(1, _K)), s, None),
            "row-major w": (x, _T((_K, _N), "i8"), s, None),
            "bf16 scale": (x, w, _T((1, _N), "bf16"), None),
            "short scale": (x, w, _T((1, _N - 1), "fp32"), None),
            "fp16 bias": (x, w, s, _T((_N,), "fp16")),
            "short bias": (x, w, s, _T((_N - 1,))),
        }
        for name, args in rejects.items():
            self.assertFalse(self.mm.supports(*args), name)
        with self.assertRaisesRegex(ValueError, "not supported"):
            self.mm.int8_mm_sm121(*rejects["K % 64"])
        self.run.assert_not_called()

    def test_symbol_per_out_dtype(self) -> None:
        x, w, s, _ = _operands(32)
        for dtype, symbol in (
            (None, "spark_ergo_int8_mm_sm121_bf16"),
            ("bf16", "spark_ergo_int8_mm_sm121_bf16"),
            ("fp16", "spark_ergo_int8_mm_sm121_fp16"),
            ("fp32", "spark_ergo_int8_mm_sm121_fp32"),
        ):
            got = self.mm.int8_mm_sm121(x, w, s, out_dtype=dtype)
            self.assertEqual((got.shape, got.dtype), ((32, _N), dtype or "bf16"))
            self.assertEqual(self.load.call_args.args, (symbol,))
        with self.assertRaisesRegex(ValueError, "out_dtype"):
            self.mm.int8_mm_sm121(x, w, s, out_dtype="i8")

    def test_single_launch_up_to_64_rows(self) -> None:
        for m in (1, 17, 28, 32, 56, 64):
            self.run.reset_mock()
            x, w, s, b = _operands(m, bias=True)
            out = _T((m, _N), "fp16", ptr=1 << 20)
            self.assertIs(self.mm.int8_mm_sm121(x, w, s, b, out=out), out)
            self.run.assert_called_once_with(x.ptr, w.ptr, s.ptr, b.ptr, out.ptr, m, _N, _K, 7)

    def test_m_past_64_runs_in_64_row_slices(self) -> None:
        x, w, s, _ = _operands(150)
        out = self.mm.int8_mm_sm121(x, w, s, out_dtype="fp32")
        calls = [c.args for c in self.run.call_args_list]
        self.assertEqual([c[5] for c in calls], [64, 64, 22])
        self.assertEqual([c[0] - x.ptr for c in calls], [0, 64 * _K * 2, 128 * _K * 2])
        self.assertEqual([c[4] - out.ptr for c in calls], [0, 64 * _N * 4, 128 * _N * 4])
        self.assertTrue(all(c[3] is None and c[6:] == (_N, _K, 7) for c in calls))

    def test_misaligned_x_is_cloned(self) -> None:
        _, w, s, _ = _operands(32)
        x = _T((32, _K), ptr=(1 << 12) + 2)
        self.mm.int8_mm_sm121(x, w, s)
        self.assertEqual(self.run.call_args.args[0], 1 << 31)

    def test_bad_out_and_launch_error(self) -> None:
        x, w, s, _ = _operands(32)
        for out in (_T((31, _N)), _T((32, _N), contiguous=False)):
            with self.assertRaisesRegex(ValueError, "out must be"):
                self.mm.int8_mm_sm121(x, w, s, out=out)
        self.run.return_value = b"too many resources requested for launch"
        with self.assertRaisesRegex(RuntimeError, "too many resources"):
            self.mm.int8_mm_sm121(x, w, s)


class TestInt8HeadDispatch(unittest.TestCase):
    """Which kernel `_DSparkFP8LinearMethod.apply` picks for the shared INT8 LM head."""

    def setUp(self) -> None:
        self.mod, vllm = _stubbed_model()
        self.gemv = types.ModuleType(_GEMV)
        self.gemv.MAX_M = 16
        self.gemv.int8_gemv_sm121 = mock.Mock(
            side_effect=lambda x, w, s, bias=None, out=None, out_dtype=None:
            out if out is not None else _T((x.shape[0], w.shape[1]), out_dtype)
        )
        self.mm = types.ModuleType(_MM)
        self.mm.supports = mock.Mock(return_value=True)
        self.mm.int8_mm_sm121 = mock.Mock(
            side_effect=lambda x, w, s, bias=None, out_dtype=None: _T((x.shape[0], w.shape[1]), out_dtype)
        )
        patch = mock.patch.dict(sys.modules, {_GEMV: self.gemv, _MM: self.mm, "vllm": vllm})
        patch.start()
        self.addCleanup(patch.stop)
        _, self.w, self.s, _ = _operands(1)
        self.method = self.mod._DSparkFP8LinearMethod(
            self.w, self.s, out_dtype="fp16", w8a16_only=True, is_int8=True
        )

    def _apply(self, env: dict[str, str], *shape: int, bias=None):
        self.gemv.int8_gemv_sm121.reset_mock()
        self.mm.int8_mm_sm121.reset_mock()
        with mock.patch.dict(os.environ, env):
            if not env:
                os.environ.pop(_FLAG, None)
            return self.method.apply(None, _T((*shape, _K)), bias)

    def test_flag_off_keeps_chunked_gemv(self) -> None:
        for env in ({}, {_FLAG: "0"}):
            got = self._apply(env, 64)
            self.assertEqual((got.shape, got.dtype), ((64, _N), "fp16"))
            self.mm.int8_mm_sm121.assert_not_called()
            calls = self.gemv.int8_gemv_sm121.call_args_list
            self.assertEqual([c.args[0].shape[0] for c in calls], [16] * 4)

    def test_flag_on_small_m_keeps_gemv(self) -> None:
        for m in (1, 8, 16):
            self._apply({_FLAG: "1"}, m)
            self.gemv.int8_gemv_sm121.assert_called_once()
            self.mm.int8_mm_sm121.assert_not_called()

    def test_flag_on_m_past_16_streams_once(self) -> None:
        bias = _T((_N,))
        for shape in ((17,), (32,), (64,), (84,), (8, 8)):
            got = self._apply({_FLAG: "1"}, *shape, bias=bias)
            self.assertEqual((got.shape, got.dtype), ((*shape, _N), "fp16"))
            self.gemv.int8_gemv_sm121.assert_not_called()
            self.mm.int8_mm_sm121.assert_called_once()
            (x, w, s), kwargs = self.mm.int8_mm_sm121.call_args
            self.assertEqual(x.shape, (math.prod(shape), _K))
            self.assertIs(w, self.w)
            self.assertIs(s, self.s)
            self.assertEqual(kwargs, {"bias": bias, "out_dtype": "fp16"})

    def test_draft_head_out_dtype_follows_x(self) -> None:
        self.method.out_dtype = None
        self._apply({_FLAG: "1"}, 32)
        self.assertEqual(self.mm.int8_mm_sm121.call_args.kwargs["out_dtype"], "bf16")

    def test_unsupported_operands_fall_back_to_chunked_gemv(self) -> None:
        self.mm.supports.return_value = False
        self._apply({_FLAG: "1"}, 84)
        self.mm.int8_mm_sm121.assert_not_called()
        calls = self.gemv.int8_gemv_sm121.call_args_list
        self.assertEqual([c.args[0].shape[0] for c in calls], [16] * 5 + [4])

    def test_fp8_head_ignores_flag(self) -> None:
        self.method.is_int8 = False
        cutlass = mock.Mock(return_value=_T((32, _N), "fp16"))
        sys.modules["vllm"]._custom_ops.cutlass_scaled_mm = cutlass
        sys.modules["vllm"]._custom_ops.scaled_fp8_quant = mock.Mock(return_value=(_T((32, _K)), _T((32, 1))))
        self._apply({_FLAG: "1", "SPARK_ERGO_SM121_FP8_GEMV": "0"}, 32)
        self.mm.int8_mm_sm121.assert_not_called()
        cutlass.assert_called_once()


def _require_sm121():
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("torch not installed locally")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
        raise unittest.SkipTest("SM121 CUDA is required")
    mm, gemv = importlib.import_module(_MM), importlib.import_module(_GEMV)
    mm._load("spark_ergo_int8_mm_sm121_bf16")  # On SM121 a missing build is a failure, not a skip.
    return torch, mm, gemv


def _int8_weight(torch, k: int, n: int):
    """Symmetric per-channel INT8 weight in the shared LM head layout, plus FP32 dequant per row."""
    w = torch.randn(n, k, device="cuda") * 0.02
    scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    del w
    return q.t(), scale.reshape(1, n).contiguous()


def _reference(torch, x, w_t, scale, bias):
    """FP32 `x @ (q * scale) + bias`, in 8192-column slices to bound the FP32 weight temporary."""
    n = w_t.shape[1]
    ref = torch.empty(x.shape[0], n, device="cuda")
    for a in range(0, n, 8192):
        ref[:, a:a + 8192] = (x.float() @ w_t[:, a:a + 8192].float()) * scale[0, a:a + 8192]
    return ref if bias is None else ref + bias.float()


class TestInt8MmCuda(unittest.TestCase):
    """Parity against an FP32 reference and the chunked INT8 GEMV on GB10."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.torch, cls.mm, cls.gemv = _require_sm121()
        cls.torch.backends.cuda.matmul.allow_tf32 = False
        cls.torch.manual_seed(0)
        cls.w_t, cls.scale = _int8_weight(cls.torch, _K, _N)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "w_t"):
            del cls.w_t, cls.scale
            cls.torch.cuda.empty_cache()

    def _check(self, out, ref, tag: str) -> None:
        torch = self.torch
        is_bf16 = out.dtype == torch.bfloat16
        out = out.float()
        err = (out - ref).abs()
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        msg = f"{tag}: max_abs={err.max().item():.4g} cos={cos:.8f} max|ref|={ref.abs().max().item():.3g}"
        self.assertTrue(torch.isfinite(out).all(), msg)
        # Same bound as the GEMV tests: 1e-2 absolute, or 1 BF16 ULP (2**-7) when comparing BF16 outputs.
        rel = 2.0**-7 if is_bf16 else 2.0**-8
        self.assertTrue(bool((err <= 1e-2 + rel * ref.abs()).all()), msg)
        self.assertGreaterEqual(cos, 0.99999, msg)

    def _chunked_gemv(self, x, bias, out_dtype):
        out = self.torch.empty(x.shape[0], _N, dtype=out_dtype, device="cuda")
        for i in range(0, x.shape[0], 16):
            self.gemv.int8_gemv_sm121(x[i:i + 16].contiguous(), self.w_t, self.scale, bias=bias, out=out[i:i + 16])
        return out

    def test_parity_lm_head(self) -> None:
        torch = self.torch
        bias_v = torch.randn(_N, dtype=torch.bfloat16, device="cuda")
        for m in (17, 28, 32, 56, 64, 84):
            x = torch.randn(m, _K, dtype=torch.bfloat16, device="cuda")
            ref0 = _reference(torch, x, self.w_t, self.scale, None)
            for with_bias in (False, True):
                bias = bias_v if with_bias else None
                ref = ref0 if bias is None else ref0 + bias.float()
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    tag = f"M={m} bias={with_bias} out={dtype}"
                    got = self.mm.int8_mm_sm121(x, self.w_t, self.scale, bias, out_dtype=dtype)
                    self.assertEqual((tuple(got.shape), got.dtype), ((m, _N), dtype), tag)
                    self._check(got, ref, tag)
                    self._check(got, self._chunked_gemv(x, bias, dtype).float(), f"{tag} vs gemv")

    def test_tails_and_all_mt(self) -> None:
        # K % 128 == 64, K == 64, N not a multiple of the 128-row CTA, every token-tile count.
        torch = self.torch
        for k, n in ((64, 1), (192, 13), (320, 130), (8192, 129)):
            w_t, scale = _int8_weight(torch, k, n)
            bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            for m in (1, 15, 16, 17, 31, 33, 48, 49, 63, 64, 65):
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                got = self.mm.int8_mm_sm121(x, w_t, scale, bias)
                self._check(got, _reference(torch, x, w_t, scale, bias), f"K={k} N={n} M={m}")

    def test_out_row_slice_untouched_neighbours(self) -> None:
        torch = self.torch
        buf = torch.full((48, _N), float("nan"), dtype=torch.float16, device="cuda")
        x = torch.randn(32, _K, dtype=torch.bfloat16, device="cuda")
        self.assertEqual(self.mm.int8_mm_sm121(x, self.w_t, self.scale, out=buf[8:40]).data_ptr(), buf[8:40].data_ptr())
        self._check(buf[8:40], _reference(torch, x, self.w_t, self.scale, None), "row slice")
        self.assertTrue(torch.isnan(buf[:8]).all() and torch.isnan(buf[40:]).all())

    def test_cudagraph_replay_matches_eager(self) -> None:
        torch = self.torch
        bias = torch.randn(_N, dtype=torch.bfloat16, device="cuda")
        for m in (32, 84):
            x = torch.randn(m, _K, dtype=torch.bfloat16, device="cuda")
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.mm.int8_mm_sm121(x, self.w_t, self.scale, bias, out_dtype=torch.float16)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.mm.int8_mm_sm121(x, self.w_t, self.scale, bias, out_dtype=torch.float16)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            eager = self.mm.int8_mm_sm121(x, self.w_t, self.scale, bias, out_dtype=torch.float16)
            self.assertTrue(torch.equal(out, eager), f"M={m}")

    def test_latency_vs_chunked_gemv(self) -> None:
        # The 512 MiB weight is ~20x the 24 MiB L2, so every call streams it from DRAM.
        torch = self.torch
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def ms(run, iters: int = 20) -> float:
            for _ in range(3):
                run()
            torch.cuda.synchronize()
            start.record()
            for _ in range(iters):
                run()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters

        for m in (17, 32, 56, 64):
            x = torch.randn(m, _K, dtype=torch.bfloat16, device="cuda")
            out = torch.empty(m, _N, dtype=torch.float16, device="cuda")
            t_mm = ms(lambda: self.mm.int8_mm_sm121(x, self.w_t, self.scale, out=out))
            t_gemv = ms(lambda: self._chunked_gemv(x, None, torch.float16))
            print(f"int8 head M={m:2d}: mm {t_mm:6.3f} ms ({_N * _K / t_mm / 1e6:5.1f} GB/s) | "
                  f"chunked gemv {t_gemv:6.3f} ms", flush=True)
            self.assertLess(t_mm, t_gemv, f"M={m}")


if __name__ == "__main__":
    unittest.main()
