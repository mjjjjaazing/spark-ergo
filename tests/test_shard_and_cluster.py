"""Unit tests for per-rank EP4 sharding planner, 4k kernel profile, and cluster safety guard."""

from __future__ import annotations

import unittest

from spark_ergo.budget import compute_profile_budget
from spark_ergo.cli import main as cli_main
from spark_ergo.cluster import build_bringup_plan, detect_protected_conflicts
from spark_ergo.config import REPO_ROOT, load_cluster_config, load_json
from spark_ergo.shard import compute_rank_shard_plan


class TestShardAndCluster(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_cluster_config()
        self.nodes = load_json(REPO_ROOT / "config" / "nodes.example.json")

    def test_mxfp4_sharding_fits_460gib_free_nvme(self) -> None:
        plan = compute_rank_shard_plan(self.cfg, "tp4-ring-mxfp4-stream")
        self.assertEqual(plan.local_experts_per_rank, 64)
        self.assertEqual(len(plan.expert_id_ranges), 4)
        self.assertEqual(plan.expert_id_ranges[0], (0, 63))
        self.assertEqual(plan.expert_id_ranges[3], (192, 255))
        self.assertLess(plan.sharded_disk_gib_per_rank, 190.0)
        self.assertTrue(plan.fits_460gib_free_nvme)

    def test_250bpw_4k_kernel_profile_fits_105gib_with_full_1m_kv(self) -> None:
        b = compute_profile_budget(self.cfg, "tp4-ring-exl3-250-4k")
        self.assertEqual(b.container_limit_gib, 105.0)
        self.assertTrue(b.fits_container_limit)
        self.assertAlmostEqual(b.full_1m_contexts_held, 1.0, places=4)

    def test_protected_container_conflict_guard(self) -> None:
        conflicts = detect_protected_conflicts(["prod-vllm:latest", "sparkDash:latest"])
        self.assertEqual(conflicts, ["prod-vllm:latest"])
        self.assertEqual(detect_protected_conflicts(["sparkDash:latest"]), [])

    def test_bringup_plan_contains_all_five_ordered_steps(self) -> None:
        plan = build_bringup_plan(self.cfg, self.nodes, "tp4-ring-mxfp4-stream")
        self.assertEqual(len(plan["steps"]), 5)
        self.assertEqual(plan["head_ip"], "192.0.2.71")
        self.assertIn("--sharded-disk", plan["steps"][0]["command"])
        self.assertIn("eval", plan["steps"][4]["command"])

    def test_cli_shard_and_cluster_plan(self) -> None:
        self.assertEqual(cli_main(["shard-plan"]), 0)
        self.assertEqual(
            cli_main(["cluster", "plan", "--nodes", str(REPO_ROOT / "config" / "nodes.example.json")]),
            0,
        )


if __name__ == "__main__":
    unittest.main()
