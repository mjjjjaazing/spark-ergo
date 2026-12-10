"""Unit tests for spark-ergo doctor and deterministic launch renderer."""

from __future__ import annotations

import copy
import json
import shlex
import unittest

from spark_ergo.cli import main as cli_main
from spark_ergo.config import REPO_ROOT, load_cluster_config, load_json
from spark_ergo.doctor import run_offline_doctor, validate_nodes_topology
from spark_ergo.render import kv_transfer_config_json, render_cluster_plan

KV_FLAG = "--kv-transfer-config"
LMCACHE_KTC = {"kv_role": "kv_both", "kv_connector": "LMCacheConnectorV1"}
OFFLOAD_KTC = {
    "kv_connector_extra_config": {"num_cpu_blocks": 1024, "block_size": 64},
    "kv_role": "kv_both",
    "kv_connector": "OffloadingConnector",
}


def _without_kv_flag(argv: list[str]) -> list[str]:
    i = argv.index(KV_FLAG)
    return argv[:i] + argv[i + 2:]


class TestDoctorAndRender(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_cluster_config()
        self.nodes = load_json(REPO_ROOT / "config" / "nodes.example.json")

    def test_offline_doctor_passes_for_all_profiles(self) -> None:
        for name in self.cfg["profiles"]:
            results = run_offline_doctor(self.cfg, self.nodes, name)
            failed = [r for r in results if not r.ok]
            self.assertEqual(failed, [], f"Doctor failed for {name}: {failed}")

    def test_doctor_detects_asymmetric_roce_ring(self) -> None:
        broken = copy.deepcopy(self.nodes)
        broken["nodes"][1]["roce_peer_hcas"].pop("0")
        results = validate_nodes_topology(broken, expected_tp=4)
        sym = [r for r in results if r.name == "topology.roce_symmetry"][0]
        self.assertFalse(sym.ok)
        self.assertIn("missing reverse peer", sym.detail)

    def test_doctor_detects_missing_head(self) -> None:
        broken = copy.deepcopy(self.nodes)
        for n in broken["nodes"]:
            n["head"] = False
        results = validate_nodes_topology(broken, expected_tp=4)
        head = [r for r in results if r.name == "topology.head_node"][0]
        self.assertFalse(head.ok)

    def test_render_vllm_mxfp4_streaming_flags(self) -> None:
        plan = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-mxfp4-stream")
        self.assertEqual(len(plan), 4)
        r0 = plan[0]
        self.assertEqual(r0["node"], "dgx1")
        self.assertTrue(r0["head"])
        argv = r0["argv"]
        self.assertIn("--enable-expert-parallel", argv)
        self.assertIn("--tool-call-parser", argv)
        self.assertIn("ergo", argv)
        self.assertIn("--reasoning-parser", argv)
        self.assertIn("--draft-kv-pool", argv)
        self.assertIn("SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=1048576", argv)
        self.assertIn("-e", argv)
        self.assertTrue(any(a == "SPARK_ERGO_EXPERT_STREAMING=1" for a in argv))
        spec_idx = argv.index("--speculative-config") + 1
        spec = json.loads(argv[spec_idx])
        self.assertEqual(spec["method"], "dspark")
        self.assertEqual(spec["num_speculative_tokens"], 8)
        self.assertEqual(spec["model"], "Amazon-FMR/Ergo-dspark")

    def test_render_resident_exl3_uses_direct_loader(self) -> None:
        plan = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-exl3-250")
        argv = plan[0]["argv"]
        self.assertEqual(plan[0]["image"], "spark-ergo-exl3:dev")
        self.assertNotIn("--enable-expert-parallel", argv)
        self.assertIn("--load-format", argv)
        self.assertIn("direct", argv)
        self.assertIn("--no-enable-flashinfer-autotune", argv)
        self.assertIn("--attention-config", argv)
        self.assertEqual(
            json.loads(argv[argv.index("--attention-config") + 1]),
            {"backend": "TRITON_ATTN"},
        )
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        self.assertEqual(spec["method"], "dspark")
        self.assertEqual(spec["num_speculative_tokens"], 7)
        self.assertEqual(spec["attention_backend"], "TRITON_ATTN")
        self.assertEqual(spec["kv_cache_dtype"], "bfloat16")
        self.assertIn("SPARK_ERGO_FAST_LOADER=1", argv)
        self.assertIn("SPARK_ERGO_EMBED_BF16=1", argv)
        self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=4096", argv)
        self.assertIn("VLLM_HOST_IP=192.0.2.71", argv)
        self.assertIn("--host", argv)
        self.assertIn("--headless", plan[1]["argv"])
        self.assertIn("VLLM_HOST_IP=192.0.2.72", plan[1]["argv"])
        self.assertFalse(any(a.startswith("SPARK_ERGO_EXPERT_STREAMING=") for a in argv))

    def test_render_mia_uses_local_rank_shards_and_explicit_memory(self) -> None:
        profile = "tp4-ring-exl3-250"
        cfg = copy.deepcopy(self.cfg)
        for rank, plan in enumerate(render_cluster_plan(cfg, self.nodes, profile)):
            argv = plan["argv"]
            self.assertIn(f"/rank-{rank}:/model:ro", " ".join(argv))
            self.assertIn("/model", argv)
            self.assertIn("--enable-prefix-caching", argv)
            self.assertNotIn("--disable-hybrid-kv-cache-manager", argv)
            self.assertIn("--draft-kv-pool", argv)
            self.assertEqual(argv[argv.index("--prefix-cache-retention-interval") + 1], "8192")
            self.assertEqual(argv[argv.index("--max-model-len") + 1], "524288")
            self.assertIn("SPARK_ERGO_FP8_DENSE=1", argv)
            self.assertEqual(int(argv[argv.index("--kv-cache-memory-bytes") + 1]), int(8.0 * 2**30))
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "fp8")
            self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "8192")
            self.assertIn("SPARK_ERGO_EP4_MOE=0", argv)
            self.assertIn("SPARK_ERGO_DECODE_MOE_SM121=1", argv)
            self.assertIn("SPARK_ERGO_DECODE_SHARED_MOE_OVERLAP=1", argv)
            self.assertIn("SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS=1", argv)
            self.assertIn("SPARK_ERGO_DSPARK_DIST_TOPK=1", argv)
            self.assertIn("SPARK_ERGO_DSPARK_DIST_TOPK_MIN_REQS=2", argv)
            self.assertIn("SPARK_ERGO_FP8_PREFILL=1", argv)
            self.assertIn("SPARK_ERGO_FP8_RING_RS=1", argv)
            self.assertIn("SPARK_ERGO_SM121_INT8_MM=1", argv)
            self.assertIn("SPARK_ERGO_SM121_TRITON_ATTN=1", argv)
            self.assertIn("SPARK_ERGO_SM121_TRITON_NONCAUSAL=1", argv)
            self.assertIn("SPARK_ERGO_TARGET_FP8_LM_HEAD=1", argv)
            self.assertIn("SPARK_ERGO_TARGET_FP8_LM_HEAD_DTYPE=fp16", argv)
            self.assertIn("SPARK_ERGO_TARGET_FP8_LM_HEAD_FREE_BF16=1", argv)
            self.assertIn("SPARK_ERGO_TARGET_FP8_LM_HEAD_QUANT=int8", argv)
            self.assertIn("SPARK_ERGO_TP_MOE_COOP=1", argv)
            self.assertIn("SPARKNET_ROCE_TIMEOUT_MS=30000", argv)
            self.assertIn("SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS=64", argv)
            self.assertIn("SPARK_ERGO_TP_MOE_PREFILL_RS=1", argv)
            self.assertNotIn("--chat-template", argv)
            self.assertIn("GLOO_SOCKET_IFNAME=enP7s7", argv)
            self.assertIn("NCCL_SOCKET_IFNAME==enP7s7", argv)
            self.assertIn("NCCL_NET=IB", argv)
            self.assertFalse(any(arg.startswith("--cpuset-cpus=") for arg in argv))
            spec = json.loads(argv[argv.index("--speculative-config") + 1])
            self.assertEqual(spec["model"], "/dspark")
            self.assertEqual(spec["num_speculative_tokens"], 7)
            self.assertTrue(spec["enable_adaptive_verification"])

    def test_render_one_shot_env_uses_each_ranks_roce_wiring(self) -> None:
        profile = "tp4-ring-exl3-308"
        plan = render_cluster_plan(self.cfg, self.nodes, profile)
        for node, rank in zip(self.nodes["nodes"], plan):
            with self.subTest(rank=rank["rank"]):
                argv = rank["argv"]
                self.assertNotIn("--enable-expert-parallel", argv)
                env = dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "-e")
                self.assertEqual(env["SPARK_ERGO_SPARKNET"], "1")
                self.assertEqual(env["TILELANG_CACHE_DIR"], "/cache/tilelang")
                self.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], self.nodes["topology"])
                self.assertEqual(json.loads(env["SPARKNET_ROCE_PEER_HCAS"]), node["roce_peer_hcas"])
                self.assertEqual(json.loads(env["SPARKNET_ROCE_SUBNETS"]), node["roce_subnets"])
                self.assertEqual(env["SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES"], "2097152")
                self.assertEqual(env["SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES"], "2097152")
                self.assertEqual(env["SPARKNET_ROCE_ALLGATHER_MAX_BYTES"], "2097152")
                self.assertEqual(env["SPARKNET_ROCE_TIMEOUT_MS"], "10000")
                self.assertEqual(env["SPARKNET_ROCE_PROXY_CPU"], "fast")

        reordered = copy.deepcopy(self.nodes)
        reordered["nodes"].reverse()
        for node in reordered["nodes"]:
            for key in ("roce_peer_hcas", "roce_subnets"):
                node[key] = dict(reversed(list(node[key].items())))
        self.assertEqual(render_cluster_plan(self.cfg, reordered, profile), plan)

    def test_render_exl3_308_uses_decode_settings(self) -> None:
        for rank in render_cluster_plan(self.cfg, self.nodes, "tp4-ring-exl3-308"):
            with self.subTest(rank=rank["rank"]):
                argv = rank["argv"]
                self.assertIn("--enable-prefix-caching", argv)
                self.assertIn("GLOO_SOCKET_IFNAME=enP7s7", argv)
                self.assertIn("NCCL_SOCKET_IFNAME==enP7s7", argv)
                self.assertIn("SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS=0", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS=8", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_COOP=1", argv)
                self.assertIn("SPARK_ERGO_TRITON_EXPERT_NORM=1", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_REDUCE_SCATTER=0", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS=2048", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=2048", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_GROUPED_PREFILL=1", argv)
                self.assertIn("SPARK_ERGO_TP_MOE_PREFILL_RS=1", argv)
                self.assertIn("VLLM_USE_RUST_FRONTEND=1", argv)
                self.assertIn(f"/rank-{rank['rank']}:/model:ro", " ".join(argv))
                self.assertFalse(any(arg.startswith("--cpuset-cpus=") for arg in argv))
                self.assertEqual(argv[argv.index("--kv-cache-memory-bytes") + 1], "1879048192")
                self.assertEqual(argv[argv.index("--max-model-len") + 1], "131072")
                self.assertEqual(argv[argv.index("--load-format") + 1], "auto")
                compile_config = json.loads(argv[argv.index("--compilation-config") + 1])
                self.assertEqual(compile_config["mode"], 0)
                self.assertEqual(compile_config["cudagraph_mode"], "FULL_DECODE_ONLY")
                spec = json.loads(argv[argv.index("--speculative-config") + 1])
                self.assertEqual(spec["model"], "/dspark")
                self.assertEqual(spec["num_speculative_tokens"], 5)
                self.assertFalse(spec.get("enable_adaptive_verification", False))
                self.assertEqual(
                    json.loads(argv[argv.index("--override-generation-config") + 1]),
                    {"max_new_tokens": 131072, "temperature": 0.7, "top_p": 0.95},
                )
                self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "2048")
                self.assertNotIn("--chat-template", argv)

        cfg_no_pc = copy.deepcopy(self.cfg)
        cfg_no_pc["profiles"]["tp4-ring-exl3-308"]["enable_prefix_caching"] = False
        self.assertIn(
            "--no-enable-prefix-caching",
            render_cluster_plan(cfg_no_pc, self.nodes, "tp4-ring-exl3-308")[0]["argv"],
        )

    def test_render_profile_sampling_and_batch_overrides(self) -> None:
        argv = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-exl3-250-4k")[0]["argv"]
        self.assertEqual(argv[argv.index("--override-generation-config") + 1], '{"max_new_tokens":131072}')
        cfg = copy.deepcopy(self.cfg)
        prof = cfg["profiles"]["tp4-ring-exl3-308"]
        prof["max_num_batched_tokens"] = 2048
        prof["override_generation_config"] = {"max_new_tokens": 4096, "top_k": 20}
        prof["disable_hybrid_kv_cache_manager"] = True
        argv = render_cluster_plan(cfg, self.nodes, "tp4-ring-exl3-308")[0]["argv"]
        self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "2048")
        self.assertIn("--disable-hybrid-kv-cache-manager", argv)
        self.assertEqual(
            json.loads(argv[argv.index("--override-generation-config") + 1]),
            {"max_new_tokens": 4096, "top_k": 20},
        )

    def test_render_without_kv_transfer_config_has_no_flag(self) -> None:
        for name in self.cfg["profiles"]:
            with self.subTest(profile=name):
                self.assertNotIn("kv_transfer_config", self.cfg["profiles"][name])
                for rank in render_cluster_plan(self.cfg, self.nodes, name):
                    self.assertNotIn(KV_FLAG, rank["argv"])

    def test_render_kv_transfer_config_shapes(self) -> None:
        profile = "tp4-ring-exl3-250"
        base = render_cluster_plan(self.cfg, self.nodes, profile)
        cases = {
            "lmcache": (LMCACHE_KTC, '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'),
            "offloading": (
                OFFLOAD_KTC,
                '{"kv_connector":"OffloadingConnector","kv_connector_extra_config":'
                '{"block_size":64,"num_cpu_blocks":1024},"kv_role":"kv_both"}',
            ),
        }
        for label, (ktc, expected) in cases.items():
            cfg = copy.deepcopy(self.cfg)
            prof = cfg["profiles"][profile]
            prof["kv_transfer_config"] = ktc
            prof["environment"]["LMCACHE_LOCAL_DISK"] = "file:///cache/kv-cache/"
            for rank, (plan, base_rank) in enumerate(zip(render_cluster_plan(cfg, self.nodes, profile), base)):
                with self.subTest(shape=label, rank=rank):
                    argv = plan["argv"]
                    self.assertEqual(argv.count(KV_FLAG), 1)
                    self.assertEqual(argv[argv.index(KV_FLAG) + 1], expected)
                    self.assertEqual(json.loads(expected), ktc)
                    self.assertIn(f"{KV_FLAG} {shlex.quote(expected)}", plan["shell"])
                    self.assertIn("$HOME/spark-ergo-cache:/cache:rw", argv)
                    # Only the flag pair and the added "-e LMCACHE_..." pair differ from the base render.
                    stripped = _without_kv_flag(argv)
                    j = stripped.index("LMCACHE_LOCAL_DISK=file:///cache/kv-cache/")
                    self.assertEqual(stripped[j - 1], "-e")
                    self.assertEqual(stripped[:j - 1] + stripped[j + 1:], base_rank["argv"])

    def test_kv_transfer_config_validation(self) -> None:
        for ok in (LMCACHE_KTC, OFFLOAD_KTC, {"kv_connector": "X", "kv_role": "kv_consumer"}):
            with self.subTest(ok=ok):
                self.assertEqual(json.loads(kv_transfer_config_json(ok)), ok)
        bad_cases = (
            ["LMCacheConnectorV1"],
            "LMCacheConnectorV1",
            {"kv_role": "kv_both"},
            {"kv_connector": "", "kv_role": "kv_both"},
            {"kv_connector": 7, "kv_role": "kv_both"},
            {"kv_connector": "LMCacheConnectorV1"},
            {"kv_connector": "LMCacheConnectorV1", "kv_role": "both"},
            {"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": [1]},
        )
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    kv_transfer_config_json(bad)
        cfg = copy.deepcopy(self.cfg)
        cfg["profiles"]["tp4-ring-exl3-250"]["kv_transfer_config"] = {"kv_connector": "LMCacheConnectorV1"}
        with self.assertRaises(ValueError):
            render_cluster_plan(cfg, self.nodes, "tp4-ring-exl3-250")

    def test_render_one_shot_allows_node_maps_without_roce_subnets(self) -> None:
        self.nodes["nodes"][0].pop("roce_subnets")
        plan = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-exl3-308")
        self.assertIn("SPARKNET_ROCE_SUBNETS=", plan[0]["argv"])

    def test_render_dgpp_fastpath(self) -> None:
        plan = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-dgpp-exl3-308-4k")
        self.assertEqual(len(plan), 4)
        self.assertIn("scripts/dgpp-cluster", plan[0]["argv"])
        self.assertIn("HawkBearPig/Ergo-EXL3-3.08bpw", plan[0]["argv"])

    def test_render_tensorfold_phase2(self) -> None:
        plan = render_cluster_plan(self.cfg, self.nodes, "tp4-ring-tensorfold")
        self.assertEqual(len(plan), 4)
        self.assertIn("tensorfold-server", plan[0]["argv"])
        self.assertEqual(plan[0]["image"], "spark-ergo-tensorfold:dev")
        self.assertFalse(any(arg.startswith("SPARK_ERGO_SPARKNET=") for arg in plan[0]["argv"]))

    def test_render_management_ifname_override(self) -> None:
        custom = copy.deepcopy(self.nodes)
        custom["management_ifname"] = "wlP9s9"
        custom["nodes"][1]["management_ifname"] = "eth0"
        plan = render_cluster_plan(self.cfg, custom, "tp4-ring-exl3-250")
        self.assertIn("GLOO_SOCKET_IFNAME=wlP9s9", plan[0]["argv"])
        self.assertIn("NCCL_SOCKET_IFNAME==wlP9s9", plan[0]["argv"])
        self.assertIn("TP_SOCKET_IFNAME=wlP9s9", plan[0]["argv"])
        self.assertIn("GLOO_SOCKET_IFNAME=eth0", plan[1]["argv"])
        self.assertIn("NCCL_SOCKET_IFNAME==eth0", plan[1]["argv"])
        self.assertIn("TP_SOCKET_IFNAME=eth0", plan[1]["argv"])

    def test_draft_kv_pool_and_prefix_retention_render_and_validate(self) -> None:
        from spark_ergo.config import validate_cluster_config

        cfg = copy.deepcopy(self.cfg)
        prof = cfg["profiles"]["tp4-ring-exl3-250"]
        prof["disable_hybrid_kv_cache_manager"] = False
        prof["draft_kv_pool"] = True
        prof["draft_kv_pool_cache_fraction"] = 0.5
        prof["prefix_cache_retention_interval"] = 8192
        prof["max_model_len"] = 524288
        self.assertEqual(validate_cluster_config(cfg), [])
        argv = render_cluster_plan(cfg, self.nodes, "tp4-ring-exl3-250")[0]["argv"]
        self.assertNotIn("--disable-hybrid-kv-cache-manager", argv)
        self.assertIn("--draft-kv-pool", argv)
        self.assertEqual(argv[argv.index("--draft-kv-pool-cache-fraction") + 1], "0.5")
        self.assertEqual(argv[argv.index("--prefix-cache-retention-interval") + 1], "8192")
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "524288")

        bad = copy.deepcopy(cfg)
        bad["profiles"]["tp4-ring-exl3-250"]["disable_hybrid_kv_cache_manager"] = True
        errs = validate_cluster_config(bad)
        self.assertTrue(any("draft_kv_pool" in e for e in errs))

        bad_ret = copy.deepcopy(cfg)
        bad_ret["profiles"]["tp4-ring-exl3-250"]["prefix_cache_retention_interval"] = -1
        errs_ret = validate_cluster_config(bad_ret)
        self.assertTrue(any("prefix_cache_retention_interval" in e for e in errs_ret))

        fp8_cfg = copy.deepcopy(cfg)
        fp8_cfg["profiles"]["tp4-ring-exl3-250"]["dspark_kv_cache_dtype"] = "fp8"
        self.assertEqual(validate_cluster_config(fp8_cfg), [])
        fp8_argv = render_cluster_plan(fp8_cfg, self.nodes, "tp4-ring-exl3-250")[0]["argv"]
        fp8_spec = json.loads(fp8_argv[fp8_argv.index("--speculative-config") + 1])
        self.assertEqual(fp8_spec["kv_cache_dtype"], "fp8")

        bad_dkv = copy.deepcopy(cfg)
        bad_dkv["profiles"]["tp4-ring-exl3-250"]["dspark_kv_cache_dtype"] = "int4"
        errs_dkv = validate_cluster_config(bad_dkv)
        self.assertTrue(any("dspark_kv_cache_dtype" in e for e in errs_dkv))

    def test_default_profile_is_recommended_exl3_250(self) -> None:
        self.assertEqual(self.cfg["default_profile"], "tp4-ring-exl3-250")

    def test_cli_subcommands_exit_zero(self) -> None:
        self.assertEqual(cli_main(["validate"]), 0)
        self.assertEqual(cli_main(["budget", "--profile", "tp4-ring-exl3-250"]), 0)
        self.assertEqual(cli_main(["doctor", "--nodes", str(REPO_ROOT / "config" / "nodes.example.json")]), 0)
        self.assertEqual(cli_main(["render", "--nodes", str(REPO_ROOT / "config" / "nodes.example.json"), "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
