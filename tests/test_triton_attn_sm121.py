"""SM121 unified Triton attention: CPU dispatch tests (mocked torch/triton/vLLM)
plus CUDA parity and CUDAGraph tests for the FP8 and BF16 KV paths."""

from __future__ import annotations

import enum
import os
import sys
import types
import unittest
from unittest import mock

BF16, FP16, FP32, FP8, I32 = "bfloat16", "float16", "float32", "float8_e4m3fn", "int32"


class _T:
    """Shape/dtype/stride stand-in for a contiguous CUDA tensor."""

    def __init__(self, shape: tuple[int, ...], dtype: str, is_cuda: bool = True) -> None:
        self.shape, self.dtype, self.is_cuda, self.device = tuple(shape), dtype, is_cuda, "cuda:0"

    def stride(self, dim: int) -> int:
        out = 1
        for n in self.shape[dim + 1 :]:
            out *= n
        return out

    def to(self, dtype: str) -> "_T":
        return _T(self.shape, dtype, self.is_cuda)


class _Launcher:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], dict]] = []

    def __getitem__(self, grid):
        return lambda **kw: self.calls.append((grid, kw))


class KVQuantMode(enum.IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3


class TestSm121Dispatch(unittest.TestCase):
    """Which calls take the SM121 path and with which kernel constexprs."""

    def setUp(self) -> None:
        self.capability = (12, 1)
        torch = types.ModuleType("torch")
        torch.Tensor = _T
        torch.bfloat16, torch.float16, torch.float32 = BF16, FP16, FP32
        torch.cuda = types.SimpleNamespace(get_device_capability=lambda dev=None: self.capability)
        torch.ones = lambda shape, dtype=None, device=None: _T(shape, dtype)
        triton = types.ModuleType("triton")
        triton.cdiv = lambda a, b: -(-a // b)
        self.tua = types.ModuleType("vllm.v1.attention.ops.triton_unified_attention")
        self.tua.KVQuantMode = KVQuantMode
        self.tua.MAX_3D_QUERY_LEN = 8
        self.tua.kernel_unified_attention = _Launcher()
        self.tua.reduce_segments = _Launcher()
        mods = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.platforms", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"
        )}
        mods["vllm.platforms"].current_platform = types.SimpleNamespace(fp8_dtype=lambda: FP8)
        mods["vllm.v1.attention.ops"].triton_unified_attention = self.tua
        mods.update({"torch": torch, "triton": triton, self.tua.__name__: self.tua})
        patches = [
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_ATTN": "1"}),
        ]
        from spark_ergo.vllm_plugin import triton_attn_sm121 as mod

        self.mod = mod
        patches.append(mock.patch.dict(mod._UNIT_SCALES, clear=True))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("SPARK_ERGO_SM121_TRITON_BF16_KV", None)
        os.environ.pop("SPARK_ERGO_SM121_TRITON_FP8_Q", None)

    def _kw(self, t: int, kv: str = BF16, q: str | None = None, block: int = 16,
            h_q: int = 16, h_kv: int = 2, d: int = 128, sw=(-1, -1), **extra) -> dict:
        q_dtype = q or (kv if kv in (BF16, FP16) else BF16)
        kw = dict(
            q=_T((t, h_q, d), q_dtype),
            k=_T((1200, block, h_kv, d), kv),
            v=_T((1200, block, h_kv, d), extra.pop("v_dtype", kv)),
            out=_T((t, h_q, d), BF16),
            cu_seqlens_q=_T((2,), I32), max_seqlen_q=t, seqused_k=_T((1,), I32),
            max_seqlen_k=70388, softmax_scale=d ** -0.5, causal=True, window_size=sw,
            block_table=_T((1, 4400), I32), softcap=0.0, q_descale=None,
            k_descale=_T((1, h_kv), FP32), v_descale=_T((1, h_kv), FP32),
            seq_threshold_3D=48, num_par_softmax_segments=32,
            softmax_segm_output=_T((t, h_q, 32, d), FP32),
            softmax_segm_max=_T((t, h_q, 32), FP32),
            softmax_segm_expsum=_T((t, h_q, 32), FP32),
        )
        kw.update(extra)
        return kw

    def _run(self, kw: dict):
        orig = mock.Mock(return_value="stock")
        ret = self.mod._sm121_fast_unified_attention(orig, **kw)
        return ret, orig, self.tua.kernel_unified_attention.calls, self.tua.reduce_segments.calls

    def _assert_fast(self, kw: dict):
        ret, orig, launches, reduces = self._run(kw)
        self.assertIsNone(ret)
        orig.assert_not_called()
        self.assertEqual(len(launches), 1)
        return launches[0][0], launches[0][1], reduces

    def _assert_stock(self, kw: dict) -> None:
        ret, orig, launches, reduces = self._run(kw)
        self.assertEqual(ret, "stock")
        orig.assert_called_once()
        self.assertEqual((launches, reduces), ([], []))

    def test_bf16_decode_t1(self) -> None:
        kw = self._kw(1, sw=(32767, 0), k_descale=None, v_descale=None)
        grid, k, reduces = self._assert_fast(kw)
        self.assertEqual((k["BLOCK_M"], k["BLOCK_Q"], k["TILE_SIZE"], k["BLOCK_SIZE"]), (16, 2, 64, 16))
        self.assertEqual(k["KV_QUANT_MODE"], KVQuantMode.NONE)
        self.assertFalse(k["Q_IS_FP8"])
        self.assertFalse(k["USE_FP8"])
        self.assertIsNone(k["q_scale"])
        self.assertIsNone(k["k_scale"])
        self.assertIsNone(k["v_scale"])
        self.assertIs(k["query_ptr"], kw["q"])
        self.assertTrue(k["IS_3D"])
        self.assertTrue(k["WINDOW_SEGMENTS"])
        self.assertEqual(k["SLIDING_WINDOW"], 32768)
        self.assertEqual(grid, (1 // 2 + 1, 2, 32))
        self.assertEqual(len(reduces), 1)
        r = reduces[0][1]
        self.assertEqual((r["TILE_SIZE"], r["BLOCK_Q"], r["NUM_SEGMENTS_PER_SEQ"]), (64, 2, 32))
        self.assertEqual((r["WINDOW_SEGMENTS"], r["SLIDING_WINDOW"]), (True, 32768))

    def test_bf16_spec_verify_t7_t8_one_kv_walk(self) -> None:
        for t in (7, 8):
            self.tua.kernel_unified_attention.calls.clear()
            self.tua.reduce_segments.calls.clear()
            kw = self._kw(t, sw=(32767, 0))
            grid, k, reduces = self._assert_fast(kw)
            self.assertEqual((k["BLOCK_M"], k["BLOCK_Q"], k["TILE_SIZE"]), (64, 8, 64))
            self.assertEqual(k["KV_QUANT_MODE"], KVQuantMode.NONE)
            self.assertIsNone(k["k_scale"])
            self.assertTrue(k["IS_3D"])
            # T>1 never uses the window split (see the WINDOW_SEGMENTS comment).
            self.assertFalse(k["WINDOW_SEGMENTS"])
            self.assertEqual(k["SLIDING_WINDOW"], 32768)
            self.assertEqual(grid, (t // 8 + 1, 2, 32))
            r = reduces[0][1]
            self.assertEqual((r["WINDOW_SEGMENTS"], r["SLIDING_WINDOW"], r["BLOCK_Q"]), (False, 0, 8))

    def test_bf16_prefill_t4096_is_2d(self) -> None:
        grid, k, reduces = self._assert_fast(self._kw(4096, block=64))
        self.assertEqual((k["BLOCK_M"], k["BLOCK_Q"], k["TILE_SIZE"]), (64, 8, 64))
        self.assertFalse(k["IS_3D"])
        self.assertIsNone(k["segm_output_ptr"])
        self.assertEqual(k["NUM_SEGMENTS_PER_SEQ"], 1)
        self.assertEqual(grid, (4096 // 8 + 1, 2))
        self.assertEqual(reduces, [])

    def test_short_sliding_window_multi_query_prefers_2d(self) -> None:
        grid, k, reduces = self._assert_fast(self._kw(8, kv=FP8, block=64, sw=(511, 0)))
        self.assertFalse(k["IS_3D"])
        self.assertEqual(k["SLIDING_WINDOW"], 512)
        self.assertEqual(k["NUM_SEGMENTS_PER_SEQ"], 1)
        self.assertEqual(grid, (8 // 8 + 1, 2))
        self.assertEqual(reduces, [])

    def test_fp16_and_any_block_size(self) -> None:
        for block in (16, 32, 64, 128):
            self.tua.kernel_unified_attention.calls.clear()
            _, k, _ = self._assert_fast(self._kw(8, kv=FP16, block=block))
            self.assertEqual((k["BLOCK_SIZE"], k["TILE_SIZE"]), (block, 64))
            self.assertEqual(k["KV_QUANT_MODE"], KVQuantMode.NONE)

    def test_fp8_path_unchanged(self) -> None:
        for t, block_m, ws in ((1, 16, True), (6, 64, False)):
            self.tua.kernel_unified_attention.calls.clear()
            kw = self._kw(t, kv=FP8, block=64, sw=(511, 0))
            _, k, _ = self._assert_fast(kw)
            self.assertEqual((k["BLOCK_M"], k["TILE_SIZE"]), (block_m, 64))
            self.assertEqual(k["KV_QUANT_MODE"], KVQuantMode.FP8_PER_TENSOR)
            self.assertTrue(k["Q_IS_FP8"])
            self.assertFalse(k["USE_FP8"])
            self.assertEqual(k["query_ptr"].dtype, FP8)
            self.assertEqual(k["q_scale"].dtype, FP32)
            self.assertIs(k["k_scale"], kw["k_descale"])
            self.assertIs(k["v_scale"], kw["v_descale"])
            self.assertEqual(k["WINDOW_SEGMENTS"], ws)

    def test_fp8_gates_unchanged(self) -> None:
        self._assert_stock(self._kw(1, kv=FP8, block=16))
        self._assert_stock(self._kw(1, kv=FP8, block=64, k_descale=None))
        self._assert_stock(self._kw(1, kv=FP8, block=64, kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD))

    def test_bf16_toggle_off(self) -> None:
        os.environ["SPARK_ERGO_SM121_TRITON_BF16_KV"] = "0"
        self._assert_stock(self._kw(8))
        self._assert_stock(self._kw(1, kv=FP16))
        # FP8 KV stays on the SM121 path.
        self._assert_fast(self._kw(1, kv=FP8, block=64))

    def test_master_toggle_and_device_gates(self) -> None:
        os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "0"
        self._assert_stock(self._kw(8))
        os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "1"
        self.capability = (12, 0)
        self._assert_stock(self._kw(8))
        self.capability = (12, 1)
        kw = self._kw(8)
        kw["q"] = _T((8, 16, 128), BF16, is_cuda=False)
        self._assert_stock(kw)

    def test_bf16_unsupported_cases_fall_back(self) -> None:
        cases = {
            "fp32 kv": self._kw(8, kv=FP32),
            "q dtype != kv": self._kw(8, kv=BF16, q=FP16),
            "v dtype != k": self._kw(8, v_dtype=FP16),
            "head 64": self._kw(8, d=64),
            "gqa 4": self._kw(8, h_kv=4),
            "kv quant mode": self._kw(8, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD),
            "alibi": self._kw(8, alibi_slopes=_T((16,), FP32)),
            "qq_bias": self._kw(8, qq_bias=_T((8, 8), FP32)),
            "output_scale": self._kw(8, output_scale=_T((), FP32)),
            "mm_prefix": self._kw(8, mm_prefix_range=_T((1, 1, 2), I32)),
            "rswa": self._kw(8, rswa_prefix_lens=_T((1,), I32)),
            "chunk_lookback": self._kw(8, sw=(1023, 0), chunk_lookback=0),
            "non-causal": self._kw(8, causal=False),
            "per-seq causal tensor": self._kw(8, causal=_T((1,), "bool")),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                self.tua.kernel_unified_attention.calls.clear()
                self._assert_stock(kw)

    def test_bf16_kv_quant_mode_none_explicit(self) -> None:
        _, k, _ = self._assert_fast(self._kw(8, kv_quant_mode=KVQuantMode.NONE))
        self.assertEqual(k["KV_QUANT_MODE"], KVQuantMode.NONE)


class TestTritonAttnSm121(unittest.TestCase):
    def test_sm121_fp8_prefill_and_decode_match_reference(self) -> None:
        try:
            import torch
            from vllm.v1.attention.ops import triton_unified_attention as tua
        except ImportError:
            self.skipTest("torch/vllm not installed locally")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
            self.skipTest("SM121 GPU required")

        from spark_ergo.vllm_plugin.triton_attn_sm121 import _sm121_fast_unified_attention

        dev = torch.device("cuda")
        h_q, h_kv, head_dim, blk = 16, 2, 128, 64
        kv_len = 2048
        n_blks = kv_len // blk + 2
        torch.manual_seed(11)
        k_cache = (torch.randn((n_blks, blk, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
        v_cache = (torch.randn((n_blks, blk, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
        k_desc = torch.ones((1, h_kv), dtype=torch.float32, device=dev)
        v_desc = torch.ones((1, h_kv), dtype=torch.float32, device=dev)
        bt = torch.arange(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)

        old = os.environ.get("SPARK_ERGO_SM121_TRITON_ATTN")
        os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = "1"
        try:
            for q_len, segs, sw in ((512, None, (-1, -1)), (512, None, (255, 0)), (6, 32, (-1, -1)), (6, 32, (255, 0))):
                q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
                out_ref = torch.empty_like(q)
                out_got = torch.empty_like(q)
                cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
                seq_k = torch.tensor([kv_len], dtype=torch.int32, device=dev)
                kw = dict(
                    q=q, k=k_cache, v=v_cache,
                    cu_seqlens_q=cu_q, max_seqlen_q=q_len, seqused_k=seq_k, max_seqlen_k=kv_len,
                    softmax_scale=head_dim ** -0.5, causal=True, window_size=sw,
                    block_table=bt, softcap=0.0, q_descale=None, k_descale=k_desc, v_descale=v_desc,
                )
                if segs is not None:
                    kw.update(
                        seq_threshold_3D=48,
                        num_par_softmax_segments=segs,
                        softmax_segm_output=torch.empty((q_len, h_q, segs, head_dim), dtype=torch.float32, device=dev),
                        softmax_segm_max=torch.empty((q_len, h_q, segs), dtype=torch.float32, device=dev),
                        softmax_segm_expsum=torch.empty((q_len, h_q, segs), dtype=torch.float32, device=dev),
                    )
                tua.unified_attention(out=out_ref, **kw)
                _sm121_fast_unified_attention(tua.unified_attention, out=out_got, **kw)
                cos = torch.nn.functional.cosine_similarity(
                    out_got.float().reshape(-1), out_ref.float().reshape(-1), dim=0
                )
                self.assertTrue(torch.isfinite(out_got).all())
                self.assertGreater(cos.item(), 0.998)

            # Verify CUDAGraph capture & replay on T=6 decode
            q6 = torch.randn((6, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
            out_g = torch.empty_like(q6)
            out_e = torch.empty_like(q6)
            cu_q = torch.tensor([0, 6], dtype=torch.int32, device=dev)
            seq_k = torch.tensor([kv_len], dtype=torch.int32, device=dev)
            kw6 = dict(
                q=q6, k=k_cache, v=v_cache,
                cu_seqlens_q=cu_q, max_seqlen_q=6, seqused_k=seq_k, max_seqlen_k=kv_len,
                softmax_scale=head_dim ** -0.5, causal=True, window_size=(-1, -1),
                block_table=bt, softcap=0.0, q_descale=None, k_descale=k_desc, v_descale=v_desc,
                seq_threshold_3D=48, num_par_softmax_segments=32,
                softmax_segm_output=torch.empty((6, h_q, 32, head_dim), dtype=torch.float32, device=dev),
                softmax_segm_max=torch.empty((6, h_q, 32), dtype=torch.float32, device=dev),
                softmax_segm_expsum=torch.empty((6, h_q, 32), dtype=torch.float32, device=dev),
            )
            _sm121_fast_unified_attention(tua.unified_attention, out=out_e, **kw6)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _sm121_fast_unified_attention(tua.unified_attention, out=out_g, **kw6)
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(float((out_g - out_e).abs().max()), 0.0)
        finally:
            if old is None:
                os.environ.pop("SPARK_ERGO_SM121_TRITON_ATTN", None)
            else:
                os.environ["SPARK_ERGO_SM121_TRITON_ATTN"] = old

    def test_sm121_bf16_kv_matches_reference(self) -> None:
        """DSpark-shaped BF16 KV (block 16) vs stock vLLM, decode/verify/prefill."""
        try:
            import torch
            from vllm.v1.attention.ops import triton_unified_attention as tua
        except ImportError:
            self.skipTest("torch/vllm not installed locally")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
            self.skipTest("SM121 GPU required")

        from spark_ergo.vllm_plugin.triton_attn_sm121 import _sm121_fast_unified_attention

        dev = torch.device("cuda")
        h_q, h_kv, head_dim, blk = 16, 2, 128, 16
        kv_len = 2001  # tail tile not 64-aligned
        n_blks = -(-kv_len // 64) * (64 // blk) + 2
        torch.manual_seed(13)
        k_cache = torch.randn((n_blks, blk, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
        v_cache = torch.randn((n_blks, blk, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
        ones = torch.ones((1, h_kv), dtype=torch.float32, device=dev)
        bt = torch.randperm(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)

        env = {"SPARK_ERGO_SM121_TRITON_ATTN": "1", "SPARK_ERGO_SM121_TRITON_BF16_KV": "1"}
        with mock.patch.dict(os.environ, env):
            for q_len, segs, sw in (
                (1, 32, (-1, -1)), (1, 32, (255, 0)), (7, 32, (255, 0)),
                (8, 32, (-1, -1)), (8, 32, (1023, 0)), (512, None, (255, 0)),
            ):
                with self.subTest(q_len=q_len, sw=sw):
                    q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.5
                    out_ref = torch.empty_like(q)
                    out_got = torch.empty_like(q)
                    kw = dict(
                        q=q, k=k_cache, v=v_cache,
                        cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32, device=dev),
                        max_seqlen_q=q_len,
                        seqused_k=torch.tensor([kv_len], dtype=torch.int32, device=dev),
                        max_seqlen_k=kv_len, softmax_scale=head_dim ** -0.5, causal=True,
                        window_size=sw, block_table=bt, softcap=0.0,
                        q_descale=None, k_descale=ones, v_descale=ones,
                    )
                    if segs is not None:
                        kw.update(
                            seq_threshold_3D=48,
                            num_par_softmax_segments=segs,
                            softmax_segm_output=torch.empty((q_len, h_q, segs, head_dim), dtype=torch.float32, device=dev),
                            softmax_segm_max=torch.empty((q_len, h_q, segs), dtype=torch.float32, device=dev),
                            softmax_segm_expsum=torch.empty((q_len, h_q, segs), dtype=torch.float32, device=dev),
                        )
                    tua.unified_attention(out=out_ref, **kw)
                    launches: list = []
                    orig_kernel = tua.kernel_unified_attention

                    class _Spy:
                        def __getitem__(self, grid):
                            def run(**k):
                                launches.append(k)
                                return orig_kernel[grid](**k)

                            return run

                    with mock.patch.object(tua, "kernel_unified_attention", _Spy()):
                        _sm121_fast_unified_attention(tua.unified_attention, out=out_got, **kw)
                    self.assertEqual(len(launches), 1, "BF16 KV must take the SM121 path")
                    self.assertEqual(launches[0]["TILE_SIZE"], 64)
                    cos = torch.nn.functional.cosine_similarity(
                        out_got.float().reshape(-1), out_ref.float().reshape(-1), dim=0
                    )
                    self.assertTrue(torch.isfinite(out_got).all())
                    self.assertGreater(cos.item(), 0.9995)
                    self.assertLess(float((out_got.float() - out_ref.float()).abs().max()), 2e-2)


if __name__ == "__main__":
    unittest.main()
