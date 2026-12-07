"""Unit tests for spark-ergo configuration, KV math, and 4x DGX Spark memory budgets."""

from __future__ import annotations

import unittest

from spark_ergo.budget import (
    compute_ergo_kv_metrics,
    compute_ergo_param_breakdown,
    compute_profile_budget,
)
from spark_ergo.config import (
    load_cluster_config,
    load_upstreams_lock,
    validate_cluster_config,
)


class TestSparkErgoRecipe(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_cluster_config()
        self.lock = load_upstreams_lock()

    def test_cluster_config_validates_cleanly(self) -> None:
        self.assertEqual(validate_cluster_config(self.cfg), [])

    def test_upstreams_lock_has_core_sources(self) -> None:
        sources = self.lock["sources"]
        for key in ("ergo_mxfp4", "ergo_bf16", "ergo_dspark", "sparknet", "tilelang", "exl3_fast_quant"):
            self.assertIn(key, sources)

    def test_ergo_kv_cache_math_tp4_fp8(self) -> None:
        # 64 layers, global every 4 -> 16 global layers, 48 local layers (window=512).
        # 8 KV heads / TP4 = 2 KV heads/rank, head_dim = 128, FP8 = 1 byte.
        # Global bytes/tok/rank = 16 * 2 * 2 * 128 * 1 = 8192 bytes (8 KiB).
        # Local bytes/seq/rank = 48 * 512 * (2 * 2 * 128 * 1) = 12 MiB.
        global_b, local_mib = compute_ergo_kv_metrics(self.cfg["architecture"], tp_size=4, kv_dtype="fp8")
        self.assertEqual(global_b, 8192)
        self.assertAlmostEqual(local_mib, 12.0, places=6)

    def test_all_profiles_fit_112gib_container_limit(self) -> None:
        for name in self.cfg["profiles"]:
            budget = compute_profile_budget(self.cfg, name)
            self.assertTrue(
                budget.fits_container_limit,
                f"Profile {name} exceeded 112 GiB container limit: used={budget.total_used_gib_per_rank:.2f} GiB",
            )
            self.assertGreaterEqual(budget.free_headroom_gib_per_rank, 1.0)

    def test_ergo_param_breakdown_matches_hf_safetensors(self) -> None:
        params = compute_ergo_param_breakdown(self.cfg["architecture"])
        reported = self.cfg["architecture"]["reported_total_params"]
        rel_err = abs(params["total_params"] - reported) / reported
        self.assertLess(rel_err, 0.001)  # within 0.1% of 1,105,550,933,760
        self.assertAlmostEqual(params["active_params"] / 1e9, 54.76, delta=0.5)

    def test_250bpw_target_holds_multi_256k_bf16_contexts(self) -> None:
        budget = compute_profile_budget(self.cfg, "tp4-ring-exl3-250")
        self.assertEqual(budget.resident_expert_fraction, 1.0)
        self.assertAlmostEqual(budget.resident_weights_gib_per_rank, 90.75, places=2)
        self.assertGreaterEqual(budget.full_256k_contexts_held, 2.0)
        self.assertGreaterEqual(budget.free_headroom_gib_per_rank, 5.0)
        self.assertGreater(budget.raw_decode_roofline_tok_s, 25.0)

    def test_mxfp4_streaming_keeps_majority_experts_resident(self) -> None:
        budget = compute_profile_budget(self.cfg, "tp4-ring-mxfp4-stream")
        self.assertGreaterEqual(budget.resident_expert_fraction, 0.60)
        self.assertLess(budget.resident_expert_fraction, 1.0)
        self.assertGreaterEqual(budget.full_256k_contexts_held, 3.5)


if __name__ == "__main__":
    unittest.main()
