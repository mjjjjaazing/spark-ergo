"""M26 tests: M=4096 shared_up cutlass_scaled_mm routing and cluster.json promotion."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


class M26DenseM4096HostTests(unittest.TestCase):
    def test_quant_source_routes_only_shared_up_m4096_to_cutlass(self) -> None:
        src = (ROOT / "spark_ergo/vllm_plugin/ergo_exl3_quant.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("SPARK_ERGO_DENSE_M4096_OPT", "0") != "1"', src)
        # wo and shared_down (k == 2048, n == 8192) stay on torch._scaled_mm
        self.assertIn("elif k == 2048 and n == 8192 and m >= 2048:\n                    want_tsm = True", src)

    def test_cluster_json_promotes_m4096_opt(self) -> None:
        cfg = json.loads((ROOT / "config/cluster.json").read_text(encoding="utf-8"))
        prof = cfg["profiles"]["tp4-ring-exl3-250"]
        self.assertEqual(prof["environment"]["SPARK_ERGO_DENSE_M4096_OPT"], "1")


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "requires CUDA")
class M26DenseM4096CudaTests(unittest.TestCase):
    def test_shared_up_m4096_cutlass_vs_tsm_parity(self) -> None:
        from vllm import _custom_ops as ops

        torch.manual_seed(0)
        m, k, n = 4096, 8192, 2048
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
        qx, sx = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        qw, sw = ops.scaled_fp8_quant(w, use_per_token_if_dynamic=True)
        wt = qw.t()
        sw_r = sw.reshape(1, -1)
        out_cut = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        torch.ops._C.cutlass_scaled_mm(out_cut, qx, wt, sx, sw_r, None)
        out_tsm = torch._scaled_mm(qx, wt, scale_a=sx, scale_b=sw_r, out_dtype=torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            out_cut.float().flatten(), out_tsm.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.99999)


if __name__ == "__main__":
    unittest.main()
