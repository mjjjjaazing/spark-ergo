"""CPU contracts and CUDA smoke tests for the standalone C1 benchmark."""

from __future__ import annotations

from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from random import Random
from statistics import mean, median
import unittest
from unittest import mock

from scripts import bench_c1_decode_ops as bench

try:
    import torch
except ImportError:
    torch = None


class TestCli(unittest.TestCase):
    def test_default_and_explicit_suite_names(self):
        self.assertEqual(bench.parse_args([]).suite, "all")
        for suite in ("all", "dense-fp8", "lm-head", "markov", "combine", "decode-moe"):
            with self.subTest(suite=suite):
                self.assertEqual(bench.parse_args(["--suite", suite]).suite, suite)

    def test_output_device_and_real_layer_options(self):
        args = bench.parse_args([
            "--suite", "decode-moe", "--real-layer-dir", "weights/tp4-r0", "--json-out", "result.json",
            "--device", "cuda:2", "--calls-per-replay", "4", "--seed", "42",
        ])
        self.assertEqual(args.real_layer_dir, Path("weights/tp4-r0"))
        self.assertEqual(args.json_out, Path("result.json"))
        self.assertEqual((args.device, args.calls_per_replay, args.seed), ("cuda:2", 4, 42))

    def test_rejects_invalid_args(self):
        for argv in (["--suite", "typo"], ["--calls-per-replay", "1"],
                     ["--suite", "markov", "--real-layer-dir", "layer"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                bench.parse_args(argv)
            self.assertEqual(exc.exception.code, 2)


class TestAccounting(unittest.TestCase):
    def test_fp8_counts_quant_write_and_gemm_read_separately(self):
        self.assertEqual(bench.fp8_traffic_bytes(2, 16, 32), {
            "quant_only": 104, "gemm_only": 808, "quant_and_gemm": 912,
        })
        self.assertEqual(bench.bf16_linear_bytes(2, 16, 32), 1216)

    def test_expert_payload_includes_all_four_scale_vectors(self):
        self.assertEqual(bench.expert_payload_bytes(8192, 1024, 2, 3), 5_279_744)

    def test_effective_bandwidth_uses_decimal_gigabytes(self):
        self.assertEqual(bench.effective_gb_s(273_000_000, 1.0), 273)
        self.assertEqual(bench.bandwidth_metrics(273_000_000, 1.0)["percent_of_gb10_peak"], 100)
        self.assertEqual(bench.effective_gb_s(0, 1), 0)
        for nbytes, ms in ((-1, 1), (100, 0), (100, -1)):
            with self.subTest(nbytes=nbytes, ms=ms), self.assertRaises(ValueError):
                bench.effective_gb_s(nbytes, ms)

    def test_unique_experts_ignore_padding_and_repeated_routes(self):
        self.assertEqual(bench.unique_expert_count([[0, 1, 1, -1], [1, 2, -1, 0]]), 3)
        self.assertEqual(bench.unique_expert_count([[-1], [-1]]), 0)
        self.assertEqual(bench.unique_expert_count([]), 0)

    def test_route_fixture_matches_expected_occupancy(self):
        for pool in (bench.EXPERTS, bench.CORRELATED_POOL):
            with self.subTest(pool=pool):
                rng = Random(bench.SEED)
                counts = []
                for _ in range(512):
                    routes = bench.sample_routes(rng, 8, bench.EXPERTS, bench.TOP_K, pool)
                    self.assertTrue(all(len(set(row)) == bench.TOP_K for row in routes))
                    counts.append(bench.unique_expert_count(routes))
                expected = pool * (1 - (1 - bench.TOP_K / pool) ** 8)
                self.assertAlmostEqual(mean(counts), expected, delta=0.5)

    def test_json_report_schema_round_trips(self):
        args = bench.parse_args(["--suite", "dense-fp8"])
        results = {"dense-fp8": {"cases": [{"m": 1, "cuda_graph": {"gemm_only": {"ms_per_call": 0.1}}}]}}
        device = {"name": "GB10 test fixture", "capability": (12, 1)}
        report = json.loads(json.dumps(bench.make_report(args, device, results), allow_nan=False))
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["suite"], "dense-fp8")
        self.assertEqual(report["device"], {"name": "GB10 test fixture", "capability": [12, 1]})
        self.assertEqual(report["seed"], bench.SEED)
        self.assertEqual(report["timing"], {"trials": 7, "calls_per_replay": 8, "clock": "cuda_event"})
        self.assertEqual(report["gb10_peak_gb_s"], 273)
        self.assertEqual(report["results"], results)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is required")
class TestCuda(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(bench.SEED)
        self.device = torch.device("cuda:0")

    def assert_timed(self, result, ms_key="ms_per_call"):
        samples = result["samples_ms"]
        self.assertEqual(len(samples), bench.TRIALS)
        self.assertGreater(min(samples), 0)
        self.assertEqual(result[ms_key], median(samples))
        self.assertEqual(result["range_ms"], [min(samples), max(samples)])

    def test_graph_and_eager_profile_timing(self):
        x = torch.arange(64, device=self.device, dtype=torch.float32)
        for graphed in (True, False):
            with self.subTest(graphed=graphed):
                result = bench.profile_cuda(torch, {"add": lambda i: x + i, "mul": lambda i: x * (i + 1)},
                                            3, graphed=graphed)
                self.assertEqual(set(result), {"add", "mul"})
                for timing in result.values():
                    self.assert_timed(timing)

    @unittest.skipUnless(find_spec("vllm"), "Ergo vLLM is required")
    def test_fp8_quant_gemm_and_bf16_agreement(self):
        if torch.cuda.get_device_capability(self.device) < (8, 9):
            self.skipTest("CUTLASS FP8 CUDA is required")
        x = torch.randn((7, 128), device=self.device, dtype=torch.bfloat16)
        weight = torch.randn((256, 128), device=self.device, dtype=torch.bfloat16)
        ops = bench.fp8_candidates(torch, x, *bench.quantize_weight(weight))
        combined = ops["quant_and_gemm"](0).clone()
        torch.testing.assert_close(combined, ops["gemm_only"](0), atol=0, rtol=0)
        quality = bench.logit_agreement(torch, torch.nn.functional.linear(x, weight), combined)
        self.assertGreater(quality["min_cosine_similarity"], 0.99)
        for result in bench.profile_cuda(torch, ops, 2).values():
            self.assert_timed(result)

    @unittest.skipUnless(find_spec("vllm"), "Ergo vLLM is required")
    def test_markov_subset_runs_native_gathered_bias(self):
        args = bench.parse_args(["--suite", "markov", "--calls-per-replay", "2"])
        with mock.patch.multiple(bench, MARKOV_RANK=32, MARKOV_VOCAB=256, MARKOV_TOP_K=(16, 32)):
            result = bench.bench_markov(torch, args, self.device)
        self.assertEqual(result["passes_per_step"], 7)
        self.assertEqual(set(result["cuda_graph"]), {"full", "topk_16", "topk_32"})
        self.assertEqual(result["cuda_graph"]["topk_32"]["logical_bytes"], 7 * 32 * 32 * 2)
        for timing in result["cuda_graph"].values():
            self.assert_timed(timing, "ms_per_step")

    @unittest.skipUnless(find_spec("triton"), "Triton is required")
    def test_combine_compares_equivalent_outputs(self):
        from spark_ergo.vllm_plugin import expert_norm_triton

        packed = torch.randn((2, 3, 128), device=self.device, dtype=torch.bfloat16)
        expert_scale = torch.rand((4, 128), device=self.device) + 0.5
        shared_scale = torch.rand(128, device=self.device) + 0.5
        ids = torch.tensor([[0, 1], [1, 3]], device=self.device, dtype=torch.int32)
        weights = torch.full((2, 2), 0.5, device=self.device)
        ops = bench.combine_candidates(torch, packed, expert_scale, shared_scale, ids, weights, 1e-12)
        expected_paths = {"eager", "eager_shared_only", "triton"}
        if hasattr(expert_norm_triton, "fused_shared_and_routed_rmsnorm_combine"):
            expected_paths.add("fused_triton")
        self.assertEqual(set(ops), expected_paths)
        reference = ops["eager"](0)
        for op in ops.values():
            torch.testing.assert_close(reference, op(0), atol=0.02, rtol=0.02)
        for result in bench.profile_cuda(torch, ops, 2).values():
            self.assert_timed(result)

    def test_decode_uses_packed_2bit_up_and_3bit_down(self):
        if torch.cuda.get_device_capability(self.device) != (12, 1):
            self.skipTest("SM121 CUDA is required")
        up = bench.synthetic_projection(torch, self.device, 8, 128, 128, 2)
        down = bench.synthetic_projection(torch, self.device, 8, 128, 128, 3)
        decode, owners, up_bits, down_bits = bench.prepare_decode_moe(torch, up, down, False)
        self.assertEqual((up_bits, down_bits), (2, 3))
        self.assertEqual(sum(t.nbytes for proj in owners for t in proj), 8 * bench.expert_payload_bytes(128, 128, 2, 3))
        x = torch.randn((2, 128), device=self.device, dtype=torch.bfloat16) * 0.05
        routes = torch.tensor([[0, 1], [2, 0]], device=self.device, dtype=torch.int32)
        result = decode(x, routes)
        self.assertEqual(result.shape, (2, 2, 128))
        bench.require_finite_output(torch, "decode", result)
        timing = bench.profile_cuda(torch, {"decode": lambda i: decode(x, (routes + i) % 8)}, 2)
        self.assert_timed(timing["decode"])


if __name__ == "__main__":
    unittest.main()
