"""Unit tests for M20 Lever 3 raw cuBLASLt + fused scaled epilogue wiring."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@unittest.skipIf(torch is None, "torch not installed")
class Lever3RawCublasTests(unittest.TestCase):
    def test_install_raw_cublas_wqkv_disabled_by_default(self) -> None:
        from spark_ergo.vllm_plugin import ergo_exl3_model as em

        with mock.patch.dict(os.environ, {"SPARK_ERGO_RAW_CUBLAS_WQKV": "0"}, clear=False):
            self.assertEqual(em._install_raw_cublas_wqkv([]), 0)

    def test_shared_down_m2736_opt_uses_torch_scaled_mm(self) -> None:
        from spark_ergo.vllm_plugin.ergo_exl3_quant import use_torch_scaled_mm

        # `auto` alone only selects wqkv (k>=8192, n==2560), not shared_down (k=2048, n=8192).
        self.assertFalse(use_torch_scaled_mm("auto", 2736, 2048, 8192))
        self.assertTrue(use_torch_scaled_mm("auto", 2048, 8192, 2560))

        # Check fused_prefill_ops uses torch._scaled_mm for shared_down when SPARK_ERGO_DENSE_M2736_OPT=1.
        from spark_ergo.vllm_plugin import fused_prefill_ops as fpo

        fake_q = torch.zeros((2736, 2048), dtype=torch.float8_e4m3fn)
        fake_s = torch.ones((2736, 1), dtype=torch.float32)
        fake_w = torch.zeros((2048, 8192), dtype=torch.float8_e4m3fn)
        fake_ws = torch.ones((1, 8192), dtype=torch.float32)
        fake_layer = SimpleNamespace(
            weight=fake_w,
            weight_scale=fake_ws,
            quant_method=SimpleNamespace(scaled_mm_mode="auto"),
        )
        fake_preact = torch.zeros((2736, 2048), dtype=torch.bfloat16)
        sentinel = torch.zeros((2736, 8192), dtype=torch.bfloat16)

        with (
            mock.patch.dict(os.environ, {"SPARK_ERGO_DENSE_M2736_OPT": "1"}, clear=False),
            mock.patch.object(fpo, "_fp8_fast_path_ok", return_value=True),
            mock.patch.object(fpo, "relu2_per_token_fp8_quant", return_value=(fake_q, fake_s)),
            mock.patch.object(torch, "_scaled_mm", return_value=sentinel) as m_tsm,
            mock.patch.object(fpo.ops, "cutlass_scaled_mm", side_effect=AssertionError("should use _scaled_mm")),
        ):
            out = fpo.shared_down_proj_from_preact(fake_layer, fake_preact)
            self.assertIs(out, sentinel)
            m_tsm.assert_called_once()


if __name__ == "__main__":
    unittest.main()
