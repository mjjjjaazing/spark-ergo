"""prefill_fast_ops: CPU launch/validation/dispatch tests with mocked torch and kernel library, bench helper tests,
and CUDA parity + CUDAGraph tests (need torch, vLLM, a GPU and a build of csrc/fused_norm_quant_sm121.cu)."""

from __future__ import annotations

import contextlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD = "spark_ergo.vllm_plugin.prefill_fast_ops"
ROOT = Path(__file__).resolve().parents[1]
BF16, FP16, FP32, FP8, U8, I32, I64 = "bfloat16", "float16", "float32", "float8_e4m3fn", "uint8", "int32", "int64"
H = 8192
STREAM = 77


def _strides(shape):
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= n
    return tuple(reversed(out))


class _T:
    """Shape/dtype/stride stand-in for a CUDA tensor."""

    _next_ptr = 1 << 20

    def __init__(self, shape, dtype=BF16, is_cuda=True, strides=None, contiguous=True) -> None:
        self.shape, self.dtype, self.is_cuda = tuple(shape), dtype, is_cuda
        self.device = "cuda:0" if is_cuda else "cpu"
        self._strides = tuple(strides) if strides else _strides(self.shape)
        self._contiguous = contiguous and strides is None
        _T._next_ptr += 1 << 16
        self._ptr = _T._next_ptr

    def dim(self):
        return len(self.shape)

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr

    def contiguous(self):
        return self if self._contiguous else _T(self.shape, self.dtype, self.is_cuda)

    def float(self):
        return _T(self.shape, FP32, self.is_cuda)

    def long(self):
        return _T(self.shape, I64, self.is_cuda)


def _fake_torch():
    torch = types.ModuleType("torch")
    torch.Tensor = _T
    for name in ("bfloat16", "float16", "float32", "float8_e4m3fn", "uint8", "int32", "int64"):
        setattr(torch, name, name)
    torch.empty = lambda shape, device=None, dtype=None: _T(shape, dtype)
    torch.ones = lambda shape, device=None, dtype=None: _T(shape, dtype)
    torch.cuda = types.SimpleNamespace(
        device=lambda d: contextlib.nullcontext(),
        current_stream=lambda d: types.SimpleNamespace(cuda_stream=STREAM),
    )
    torch._scaled_mm = mock.Mock(side_effect=lambda a, b, out=None, **kw: out or _T((a.shape[0], b.shape[1]), kw["out_dtype"]))
    torch.ops = types.SimpleNamespace(_C=types.SimpleNamespace(cutlass_scaled_mm=mock.Mock()))
    return torch


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.torch = _fake_torch()
        ops = types.ModuleType("vllm._custom_ops")
        ops.cutlass_scaled_mm = mock.Mock(side_effect=lambda a, b, sa, sb, out_dtype: _T((a.shape[0], b.shape[1]), out_dtype))
        vllm = types.ModuleType("vllm")
        vllm._custom_ops = ops
        patch = mock.patch.dict(sys.modules, {"torch": self.torch, "vllm": vllm, "vllm._custom_ops": ops})
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(MOD, None)
        self.mod = importlib.import_module(MOD)
        self.ops = ops
        self.lib = types.SimpleNamespace(
            spark_ergo_fused_residual_norm_fp8=mock.Mock(return_value=None),
            spark_ergo_fused_qk_norm_rope_kv_fp8=mock.Mock(return_value=None),
        )
        lib_patch = mock.patch.object(self.mod, "_lib", lambda: self.lib)
        lib_patch.start()
        self.addCleanup(lib_patch.stop)


class TestResidualNormDispatch(_Base):
    def _inputs(self, m=8, h=H, branch_dtype=BF16):
        branch = _T((m, self.mod.b128_row_bytes(h)), U8) if branch_dtype == U8 else _T((m, h), branch_dtype)
        return [branch, _T((m, h), FP32)] + [_T((h,), FP32) for _ in range(4)] + [1e-6]

    def test_fp8_only_launch(self) -> None:
        args = self._inputs()
        r, n, q, s = self.mod.fused_residual_norm_fp8(*args, want_bf16=False)
        self.assertIsNone(n)
        self.assertEqual((r.shape, r.dtype, q.shape, q.dtype, s.shape, s.dtype),
                         ((8, H), FP32, (8, H), FP8, (8, 1), FP32))
        (call,) = self.lib.spark_ergo_fused_residual_norm_fp8.call_args_list
        branch, residual, pw, bc, rc, nw, eps = args
        self.assertEqual(call.args, (
            branch.data_ptr(), 0, None, None, pw.data_ptr(), bc.data_ptr(), rc.data_ptr(), residual.data_ptr(),
            nw.data_ptr(), r.data_ptr(), None, q.data_ptr(), s.data_ptr(), 8, H, eps, STREAM))

    def test_bf16_shared_and_given_outputs(self) -> None:
        args = self._inputs(m=4)
        shared, shared_scale = _T((4, H), BF16), _T((H,), FP32)
        outs = dict(residual_out=_T((4, H), FP32), next_bf16=_T((4, H), BF16))
        r, n, q, s = self.mod.fused_residual_norm_fp8(
            *args, shared=shared, shared_scale=shared_scale, want_fp8=False, **outs)
        self.assertIs(r, outs["residual_out"])
        self.assertIs(n, outs["next_bf16"])
        self.assertEqual((q, s), (None, None))
        a = self.lib.spark_ergo_fused_residual_norm_fp8.call_args.args
        self.assertEqual((a[2], a[3]), (shared.data_ptr(), shared_scale.data_ptr()))
        self.assertEqual((a[10], a[11], a[12]), (n.data_ptr(), None, None))

    def test_b128_branch_and_weight_cast(self) -> None:
        args = self._inputs(m=3, h=4096, branch_dtype=U8)
        args[2] = _T((4096,), BF16)  # BF16 post weight gets an FP32 copy
        self.mod.fused_residual_norm_fp8(*args)
        a = self.lib.spark_ergo_fused_residual_norm_fp8.call_args.args
        self.assertEqual((a[1], a[13], a[14]), (1, 3, 4096))
        self.assertNotEqual(a[4], args[2].data_ptr())

    def test_empty_rows_skip_launch(self) -> None:
        r, n, q, s = self.mod.fused_residual_norm_fp8(*self._inputs(m=0))
        self.assertEqual((r.shape, n.shape, q.shape, s.shape), ((0, H), (0, H), (0, H), (0, 1)))
        self.lib.spark_ergo_fused_residual_norm_fp8.assert_not_called()

    def test_kernel_error_raises(self) -> None:
        self.lib.spark_ergo_fused_residual_norm_fp8.return_value = b"misaligned"
        with self.assertRaisesRegex(RuntimeError, "misaligned"):
            self.mod.fused_residual_norm_fp8(*self._inputs())

    def test_rejects_bad_inputs(self) -> None:
        def case(**over):
            args = self._inputs()
            kw = {}
            for k, v in over.items():
                if isinstance(k, str) and k.startswith("a"):
                    args[int(k[1:])] = v
                else:
                    kw[k] = v
            return args, kw

        cases = {
            "hidden": (self._inputs(h=1024), {}),
            "fp16 residual": case(a1=_T((8, H), FP16)),
            "strided residual": case(a1=_T((8, H), FP32, strides=(2 * H, 1))),
            "cpu residual": case(a1=_T((8, H), FP32, is_cuda=False)),
            "branch rows": case(a0=_T((4, H), BF16)),
            "fp16 branch": case(a0=_T((8, H), FP16)),
            "b128 row bytes": case(a0=_T((8, H + 4), U8)),
            "weight size": case(a2=_T((H // 2,), FP32)),
            "shared without scale": case(shared=_T((8, H), BF16)),
            "shared dtype": case(shared=_T((8, H), FP32), shared_scale=_T((H,), FP32)),
            "no outputs": case(want_bf16=False, want_fp8=False),
            "out dtype": case(next_fp8=_T((8, H), U8)),
        }
        for name, (args, kw) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.mod.fused_residual_norm_fp8(*args, **kw)
        self.lib.spark_ergo_fused_residual_norm_fp8.assert_not_called()


class TestQkNormRopeKvDispatch(_Base):
    def _inputs(self, m=8, nkv=2, block=64):
        qkv = _T((m, 2048 + 2 * nkv * 128), BF16)
        kv = (2 * block * nkv * 128, nkv * 128, 128, 1)  # unbind(1) of [blocks, 2, block, nkv, 128]
        caches = [_T((10, block, nkv, 128), U8, strides=kv) for _ in range(2)]
        return dict(qkv=qkv, q_weight=_T((128,), FP32), k_weight=_T((128,), FP32), eps=1e-6, q_size=2048,
                    kv_size=nkv * 128, key_cache=caches[0], value_cache=caches[1], slot_mapping=_T((m,), I64),
                    k_scale=_T((1,), FP32), v_scale=_T((1,), FP32))

    def test_rope_fp8_q_launch(self) -> None:
        kw = self._inputs()
        kw["slot_mapping"] = _T((6,), I32)  # fewer slots than rows; int32 gets an int64 copy
        positions, cache, q_scale = _T((8,), I32), _T((4096, 128), FP32), _T((1,), FP32)
        q = self.mod.fused_qk_norm_rope_kv_fp8(**kw, positions=positions, cos_sin_cache=cache, q_scale=q_scale,
                                               kv_mul_inverse=True)
        self.assertEqual((q.shape, q.dtype), ((8, 2048), FP8))
        a = self.lib.spark_ergo_fused_qk_norm_rope_kv_fp8.call_args.args
        self.assertEqual(a[0:2], (kw["qkv"].data_ptr(), 2560))
        self.assertNotIn(a[4], (None, positions.data_ptr()))
        self.assertEqual((a[5], a[6], a[7]), (cache.data_ptr(), q.data_ptr(), q_scale.data_ptr()))
        self.assertNotEqual(a[10], kw["slot_mapping"].data_ptr())
        self.assertEqual(a[11:16], (6, 2 * 64 * 2 * 128, 256, 128, 64))
        self.assertEqual(a[18:], (1, 8, 16, 2, 128, 1e-6, STREAM))

    def test_nope_bf16_q_launch(self) -> None:
        kw = self._inputs(m=5)
        q = self.mod.fused_qk_norm_rope_kv_fp8(**kw, positions=_T((5,), I64))
        self.assertEqual((q.shape, q.dtype), ((5, 2048), BF16))
        a = self.lib.spark_ergo_fused_qk_norm_rope_kv_fp8.call_args.args
        self.assertEqual((a[4], a[5], a[7], a[18]), (None, None, None, 0))

    def test_empty_rows_skip_launch(self) -> None:
        q = self.mod.fused_qk_norm_rope_kv_fp8(**self._inputs(m=0))
        self.assertEqual(q.shape, (0, 2048))
        self.lib.spark_ergo_fused_qk_norm_rope_kv_fp8.assert_not_called()

    def test_rejects_bad_inputs(self) -> None:
        bad_strides = (1, 1, 1, 1)
        cases = {
            "q_size": dict(q_size=2000),
            "qkv width": dict(qkv=_T((8, 2048 + 256), BF16)),
            "qkv dtype": dict(qkv=_T((8, 2560), FP16)),
            "qkv col stride": dict(qkv=_T((8, 2560), BF16, strides=(1, 8))),
            "cache heads": dict(key_cache=_T((10, 64, 4, 128), U8), value_cache=_T((10, 64, 4, 128), U8)),
            "cache strides": dict(value_cache=_T((10, 64, 2, 128), U8, strides=bad_strides)),
            "cache dtype": dict(key_cache=_T((10, 64, 2, 128), BF16), value_cache=_T((10, 64, 2, 128), BF16)),
            "slot dims": dict(slot_mapping=_T((8, 1), I64)),
            "scale dtype": dict(k_scale=_T((1,), BF16)),
            "rope without positions": dict(cos_sin_cache=_T((100, 128), FP32)),
            "rope cache width": dict(cos_sin_cache=_T((100, 64), FP32), positions=_T((8,), I64)),
            "short positions": dict(cos_sin_cache=_T((100, 128), FP32), positions=_T((4,), I64)),
        }
        for name, over in cases.items():
            kw = {**self._inputs(), **over}
            with self.subTest(name), self.assertRaises(ValueError):
                self.mod.fused_qk_norm_rope_kv_fp8(**kw)
        self.lib.spark_ergo_fused_qk_norm_rope_kv_fp8.assert_not_called()


class TestDenseDispatcher(_Base):
    def test_table_lookup_and_decode_default(self) -> None:
        d = self.mod.ErgoPrefillDenseDispatcher({"8192x2560": [[4096, "torch"], [1024, "torch_fast"]]})
        self.assertEqual([d.backend(m, 8192, 2560) for m in (1, 512, 1024, 4095, 4096, 8192)],
                         ["cutlass", "cutlass", "torch_fast", "torch_fast", "torch", "torch"])
        self.assertEqual(d.backend(8192, 2048, 8192), "cutlass")
        with self.assertRaises(ValueError):
            self.mod.ErgoPrefillDenseDispatcher({"8192x2560": [[1, "flashinfer"]]})

    def test_from_json_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dispatch.json"
            path.write_text(json.dumps({"table": {"2048x8192": [[2048, "torch"]]}}))
            self.assertEqual(self.mod.ErgoPrefillDenseDispatcher.from_json(path).backend(4096, 2048, 8192), "torch")
            with mock.patch.dict("os.environ", {self.mod.ENV_DISPATCH: str(path)}):
                self.assertEqual(self.mod.ErgoPrefillDenseDispatcher.from_env().table, {(2048, 8192): [(2048, "torch")]})
        with mock.patch.dict("os.environ", {self.mod.ENV_DISPATCH: ""}):
            self.assertEqual(self.mod.ErgoPrefillDenseDispatcher.from_env().table, {})

    def test_gemm_routes_to_backend(self) -> None:
        x, xs = _T((4096, 8192), FP8), _T((4096, 1), FP32)
        w, ws = _T((8192, 2560), FP8, strides=(1, 8192)), _T((1, 2560), FP32)
        out = _T((4096, 2560), BF16)

        def table(b):
            return self.mod.ErgoPrefillDenseDispatcher({"8192x2560": [[1024, b]]})

        self.assertIs(table("cutlass").gemm(x, w, xs, ws, BF16, out), out)
        self.torch.ops._C.cutlass_scaled_mm.assert_called_once_with(out, x, w, xs, ws, None)
        y = table("cutlass").gemm(x, w, xs, ws, BF16)
        self.assertEqual(y.shape, (4096, 2560))
        self.ops.cutlass_scaled_mm.assert_called_once_with(x, w, xs, ws, out_dtype=BF16)
        for b, fast in (("torch", False), ("torch_fast", True)):
            self.torch._scaled_mm.reset_mock()
            self.assertIs(table(b).gemm(x, w, xs, ws, BF16, out), out)
            self.torch._scaled_mm.assert_called_once_with(
                x, w, out=out, scale_a=xs, scale_b=ws, out_dtype=BF16, use_fast_accum=fast)

    def test_dense_fp8_gemm_checks_layer(self) -> None:
        d = self.mod.ErgoPrefillDenseDispatcher()
        x, xs = _T((8, 2048), FP8), _T((8, 1), FP32)
        ok = types.SimpleNamespace(weight=_T((2048, 8192), FP8, strides=(1, 2048)), weight_scale=_T((1, 8192), FP32),
                                   bias=None)
        self.assertEqual(self.mod.dense_fp8_gemm(ok, x, xs, dispatcher=d).shape, (8, 8192))
        for bad in (types.SimpleNamespace(weight=_T((2048, 8192), BF16), weight_scale=None, bias=None),
                    types.SimpleNamespace(**{**ok.__dict__, "bias": _T((8192,), BF16)})):
            with self.assertRaises(ValueError):
                self.mod.dense_fp8_gemm(bad, x, xs, dispatcher=d)


class TestBenchHelpers(unittest.TestCase):
    def setUp(self) -> None:
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        self.bench = importlib.import_module("bench_dense_attn_norm")

    def test_parse_ptxas(self) -> None:
        text = (
            "ptxas info    : Compiling entry function '_Z3fooPf' for 'sm_121a'\n"
            "ptxas info    : Function properties for _Z3fooPf\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 72 registers, used 1 barriers, 64 bytes smem\n"
            "ptxas info    : Compiling entry function '_Z3barv' for 'sm_121a'\n"
            "ptxas info    : Function properties for _Z3barv\n"
            "    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n"
            "ptxas info    : Used 255 registers\n"
        )
        with mock.patch.object(self.bench.shutil, "which", return_value=None):
            got = {k["name"]: k for k in self.bench.parse_ptxas(text)}
        self.assertEqual((got["_Z3fooPf"]["registers"], got["_Z3fooPf"]["spill_stores"]), (72, 0))
        self.assertEqual((got["_Z3barv"]["registers"], got["_Z3barv"]["spill_loads"], got["_Z3barv"]["stack_bytes"]),
                         (255, 8, 16))

    def test_triton_config_proxy_rewrites_2d_prefill_launch(self) -> None:
        calls = []

        class Kernel:
            def __getitem__(self, grid):
                return lambda **kw: calls.append((grid, kw))

        tua = types.SimpleNamespace(kernel_unified_attention=Kernel())
        q = types.SimpleNamespace(shape=(4096, 16, 128))
        base = dict(IS_3D=False, BLOCK_M=64, BLOCK_Q=8, TILE_SIZE=64, num_warps=4, num_stages=2,
                    num_queries_per_kv=8, query_ptr=q, num_seqs=1)
        with self.bench.triton_attn_config(tua, 128, 32, 8, 3):
            tua.kernel_unified_attention[(513, 2)](**base)
            tua.kernel_unified_attention[(5, 2, 32)](**{**base, "IS_3D": True})
        self.assertIsInstance(tua.kernel_unified_attention, Kernel)
        (g0, kw0), (g1, kw1) = calls
        self.assertEqual(g0, (4096 // 16 + 1, 2))
        self.assertEqual((kw0["BLOCK_M"], kw0["BLOCK_Q"], kw0["TILE_SIZE"], kw0["num_warps"], kw0["num_stages"]),
                         (128, 16, 32, 8, 3))
        self.assertEqual((g1, kw1["BLOCK_M"], kw1["TILE_SIZE"]), ((5, 2, 32), 64, 64))


class TestPrefillFastOpsCuda(unittest.TestCase):
    """Parity against the unfused upstream ops and CUDAGraph replay; needs the kernel build (the bench makes one)."""

    def setUp(self) -> None:
        try:
            import torch
            from vllm import _custom_ops as ops
        except ImportError:
            self.skipTest("torch/vllm not installed locally")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9):
            self.skipTest("CUDA GPU with FP8 (SM89+) required")
        sys.modules.pop(MOD, None)
        self.mod = importlib.import_module(MOD)
        try:
            self.mod._lib()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.torch, self.ops = torch, ops
        torch.manual_seed(0)

    def _mismatch(self, a, b) -> float:
        view = self.torch.int16 if a.element_size() == 2 else self.torch.uint8
        return (a.reshape(-1).view(view) != b.reshape(-1).view(view)).float().mean().item()

    def _rn_inputs(self, m):
        torch = self.torch
        s = torch.randn(H, device="cuda")
        bc = torch.sigmoid(s)
        branch = (torch.randn(m, H, device="cuda") * 0.8).bfloat16()
        residual = torch.randn(m, H, device="cuda") * 4
        branch[0], residual[0] = 0, 0  # all-zero row: FP8 scale floor
        return (branch, residual, 1 + 0.1 * torch.randn(H, device="cuda"), bc, torch.sqrt(1 - bc * bc),
                1 + 0.1 * torch.randn(H, device="cuda"), 1e-6)

    def test_residual_norm_fp8_matches_upstream(self) -> None:
        torch = self.torch
        try:
            from vllm.models.ergo.model import residual_norm
        except ImportError:
            from vllm.models.ergo.nvidia.ops.norm import residual_norm
        for m in (1, 7, 4096):
            args = self._rn_inputs(m)
            shared = (torch.randn(m, H, device="cuda") * 3).bfloat16()
            shared_scale = 0.5 + 0.1 * torch.randn(H, device="cuda")
            for name, kw in (("plain", {}), ("shared", dict(shared=shared, shared_scale=shared_scale))):
                with self.subTest(m=m, variant=name):
                    r0, n0 = residual_norm(*args, **kw)
                    q0, s0 = self.ops.scaled_fp8_quant(n0, use_per_token_if_dynamic=True)
                    r1, n1, q1, s1 = self.mod.fused_residual_norm_fp8(*args, **kw)
                    torch.testing.assert_close(r1, r0, rtol=1e-5, atol=1e-5)
                    self.assertLessEqual(self._mismatch(n1, n0), 1e-3)
                    self.assertLessEqual(self._mismatch(q1, q0), 1e-3)
                    torch.testing.assert_close(s1, s0, rtol=1e-2, atol=0)

    def test_b128_branch_equals_bf16_unpack(self) -> None:
        torch = self.torch
        args = list(self._rn_inputs(64))
        m = 64
        xb = args[0].float().view(m, H // 128, 128)
        amax = xb.abs().amax(-1, keepdim=True)
        sc = torch.where(amax > 1e-12, amax / 240.0, torch.ones_like(amax))
        codes = (xb * (1.0 / sc)).half().to(torch.float8_e4m3fn)
        pack = torch.cat([codes.view(m, H).view(torch.uint8), sc.view(m, -1).contiguous().view(torch.uint8)], 1)
        unpacked = (codes.float() * sc).view(m, H).bfloat16()
        ref = self.mod.fused_residual_norm_fp8(unpacked, *args[1:])
        got = self.mod.fused_residual_norm_fp8(pack.contiguous(), *args[1:])
        for a, b in zip(got, ref):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_qk_norm_rope_kv_matches_reference(self) -> None:
        torch = self.torch
        m, nq, nkv, bs = 300, 16, 2, 64
        qkv = (torch.randn(m, (nq + 2 * nkv) * 128, device="cuda") * 2).bfloat16()
        qw, kw = 1 + 0.1 * torch.randn(128, device="cuda"), 1 + 0.1 * torch.randn(128, device="cuda")
        positions = torch.arange(1000, 1000 + m, device="cuda")
        inv_freq = 1.0 / 10000.0 ** (torch.arange(0, 128, 2, device="cuda").float() / 128)
        freqs = torch.arange(1000 + m, device="cuda").float()[:, None] * inv_freq
        cache = torch.cat([freqs.cos(), freqs.sin()], -1).contiguous()
        blocks = -(-m // bs) + 1
        slots = torch.randperm(blocks * bs, device="cuda")[:m]
        slots[-2:] = -1
        k_scale, v_scale, q_scale = (torch.tensor([v], device="cuda") for v in (0.5, 2.0, 1.0))
        for rope in (True, False):
            with self.subTest(rope=rope):
                kv = torch.zeros(blocks, 2, bs, nkv, 128, dtype=torch.uint8, device="cuda")
                k_c, v_c = kv.unbind(1)
                q8 = self.mod.fused_qk_norm_rope_kv_fp8(
                    qkv, qw, kw, 1e-6, nq * 128, nkv * 128, k_c, v_c, slots, k_scale, v_scale,
                    positions=positions if rope else None, cos_sin_cache=cache if rope else None, q_scale=q_scale)
                x = qkv[:, : (nq + nkv) * 128].float().view(m, nq + nkv, 128)
                w = torch.cat([qw.expand(nq, 128), kw.expand(nkv, 128)])
                if rope:
                    y = (x * torch.rsqrt(x.square().sum(-1, keepdim=True) / 128 + 1e-6) * w).bfloat16().float()
                    c, s = cache[positions][:, None, :64], cache[positions][:, None, 64:]
                    y = torch.stack([y[..., 0::2] * c - y[..., 1::2] * s, y[..., 0::2] * s + y[..., 1::2] * c], -1)
                else:
                    y = x / torch.sqrt(x.square().sum(-1, keepdim=True) / 128 + 1e-6) * w
                y = y.reshape(m, nq + nkv, 128).bfloat16().float()
                ref_q = y[:, :nq].clamp(-448, 448).to(torch.float8_e4m3fn).reshape(m, -1)
                self.assertLessEqual(self._mismatch(q8, ref_q), 1e-3)
                ok = slots >= 0
                ref_k = (y[ok, nq:] / k_scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
                v = qkv[:, (nq + nkv) * 128:].float().view(m, nkv, 128)
                ref_v = (v[ok] / v_scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
                got_k = k_c[slots[ok] // bs, slots[ok] % bs]
                got_v = v_c[slots[ok] // bs, slots[ok] % bs]
                self.assertLessEqual(self._mismatch(got_k, ref_k), 1e-3)
                self.assertTrue(torch.equal(got_v, ref_v))
                written = torch.zeros(blocks * bs, dtype=torch.bool, device="cuda")
                written[slots[ok]] = True
                self.assertEqual(int((k_c.reshape(blocks * bs, -1)[~written] != 0).sum()), 0)

    def test_cudagraph_replay(self) -> None:
        torch = self.torch
        args = self._rn_inputs(4096)
        outs = self.mod.fused_residual_norm_fp8(*args, want_bf16=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = self.mod.fused_residual_norm_fp8(*args, want_bf16=False)
        args[0].copy_(torch.randn_like(args[0]))
        g.replay()
        torch.cuda.synchronize()
        eager = self.mod.fused_residual_norm_fp8(*args, want_bf16=False)
        for a, b in zip(outs, eager):
            if a is not None:
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
