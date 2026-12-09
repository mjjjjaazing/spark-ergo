"""M23 Decode Turbo unit tests: Arm C (non-causal DSpark Triton + exact cdiv grid)
and Arm B (shared target/DSpark FP8 LM head)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

from tests.test_dspark_fast_path import _stubbed_model
from tests.test_triton_attn_sm121 import BF16, FP8, I32, _T, TestSm121Dispatch


class TestArmCNonCausalAndExactGrid(TestSm121Dispatch):
    """Arm C: opt-in non-causal BF16 DSpark fast path + exact cdiv grid for num_seqs=1."""

    def setUp(self) -> None:
        super().setUp()
        os.environ.pop("SPARK_ERGO_SM121_TRITON_NONCAUSAL", None)
        os.environ.pop("SPARK_ERGO_SM121_TRITON_NONCAUSAL_WS", None)

    def test_noncausal_falls_back_by_default(self) -> None:
        self._assert_stock(self._kw(t=7, kv=BF16, causal=False, sw=(32767, 0)))

    def test_noncausal_bf16_dspark_uses_fast_path_with_window_segments(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_NONCAUSAL": "1"}):
            grid, kw, reduces = self._assert_fast(
                self._kw(t=7, kv=BF16, causal=False, sw=(32767, 0))
            )
        self.assertEqual(grid, (1, 2, 32))
        self.assertFalse(kw["USE_CAUSAL"])
        self.assertTrue(kw["WINDOW_SEGMENTS"])
        self.assertEqual(kw["BLOCK_M"], 64)
        self.assertEqual(kw["SLIDING_WINDOW"], 32768)
        self.assertEqual(len(reduces), 1)
        self.assertTrue(reduces[0][1]["WINDOW_SEGMENTS"])

    def test_noncausal_ws_can_be_disabled(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "SPARK_ERGO_SM121_TRITON_NONCAUSAL": "1",
                "SPARK_ERGO_SM121_TRITON_NONCAUSAL_WS": "0",
            },
        ):
            grid, kw, reduces = self._assert_fast(
                self._kw(t=7, kv=BF16, causal=False, sw=(32767, 0))
            )
        self.assertEqual(grid, (1, 2, 32))
        self.assertFalse(kw["USE_CAUSAL"])
        self.assertFalse(kw["WINDOW_SEGMENTS"])
        self.assertFalse(reduces[0][1]["WINDOW_SEGMENTS"])

    def test_noncausal_fp8_still_falls_back(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_NONCAUSAL": "1"}):
            self._assert_stock(self._kw(t=7, kv=FP8, block=64, causal=False, sw=(32767, 0)))

    def test_noncausal_prefill_falls_back_to_stock(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_NONCAUSAL": "1"}):
            self._assert_stock(self._kw(t=256, kv=BF16, causal=False, sw=(32767, 0)))

    def test_exact_cdiv_grid_removes_empty_q_block_for_single_seq(self) -> None:
        with mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_NONCAUSAL": "1"}):
            grid_1, kw_1, _ = self._assert_fast(self._kw(t=8, kv=FP8, block=64, causal=True))
            self.tua.kernel_unified_attention.calls.clear()
            self.tua.reduce_segments.calls.clear()
            # Multi-seq keeps conservative upper bound: total_tokens // block_q + num_seqs.
            grid_2, _, _ = self._assert_fast(
                self._kw(
                    t=16,
                    kv=FP8,
                    block=64,
                    causal=True,
                    max_seqlen_q=8,
                    cu_seqlens_q=_T((3,), I32),
                    seqused_k=_T((2,), I32),
                    block_table=_T((2, 4400), I32),
                )
            )
        self.assertEqual(grid_1, (1, 2, 32))
        self.assertTrue(kw_1["USE_CAUSAL"])
        self.assertEqual(grid_2, (4, 2, 32))


class TestArmBSharedFP8LMHead(unittest.TestCase):
    """Arm B: DSpark reuses shared target FP8 LM head with zero duplicate quantization."""

    def test_dspark_reuses_target_fp8_method_without_requantizing(self) -> None:
        mod, vllm_stub = _stubbed_model()
        existing_method = mod._DSparkFP8LinearMethod(
            "w_int8_t", "w_scale_t", out_dtype="fp16", w8a16_only=True, is_int8=True
        )
        head = mod.ParallelLMHead()
        head.weight = mock.Mock(dtype="bf16", is_cuda=True)
        head._spark_ergo_fp8_method = existing_method

        draft = object.__new__(mod.ErgoDSparkExl3ForCausalLM)
        draft.logits_processor = types.SimpleNamespace(head_dtype=None)
        draft._draft_fp8_logits_dtype = None

        with mock.patch.dict(sys.modules, {"vllm": vllm_stub, "vllm._custom_ops": vllm_stub._custom_ops}):
            copied = draft._copy_fp8_lm_head(head)

        self.assertIsNot(copied, head)
        self.assertIs(copied.quant_method.w_fp8_t, existing_method.w_fp8_t)
        self.assertIs(copied.quant_method.w_scale_t, existing_method.w_scale_t)
        self.assertIsNone(copied.quant_method.out_dtype)
        self.assertTrue(copied.quant_method.is_int8)
        vllm_stub._custom_ops.scaled_fp8_quant.assert_not_called()

    def test_dspark_caches_fp8_method_on_target_head_when_not_shared(self) -> None:
        mod, vllm_stub = _stubbed_model()
        q_w = mock.Mock()
        q_w.t.return_value = "w_fp8_t"
        q_w.numel.return_value = 65536 * 8192
        q_w.shape = (65536, 8192)
        scale = mock.Mock()
        scale.reshape.return_value = "scale_t"
        vllm_stub._custom_ops.scaled_fp8_quant.return_value = (q_w, scale)

        head = mod.ParallelLMHead()
        head.weight = mock.Mock(dtype="bf16", is_cuda=True)
        head.weight.contiguous.return_value = head.weight

        draft = object.__new__(mod.ErgoDSparkExl3ForCausalLM)
        draft.logits_processor = types.SimpleNamespace(head_dtype=None)
        draft._draft_fp8_logits_dtype = None

        with mock.patch.dict(sys.modules, {"vllm": vllm_stub, "vllm._custom_ops": vllm_stub._custom_ops}):
            copied = draft._copy_fp8_lm_head(head)

        vllm_stub._custom_ops.scaled_fp8_quant.assert_called_once()
        self.assertIs(head._spark_ergo_fp8_method, copied.quant_method)
        self.assertIsInstance(copied.quant_method, mod._DSparkFP8LinearMethod)


if __name__ == "__main__":
    unittest.main()
