"""Prefill profiler env gating and trace-parser accounting on a synthetic Chrome trace."""

from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spark_ergo.vllm_plugin.prefill_profiler import (
    _module_tag,
    install_prefill_profiler,
    parse_steps,
    trace_config,
)

_SPEC = importlib.util.spec_from_file_location(
    "parse_prefill_trace", Path(__file__).resolve().parents[1] / "scripts" / "parse_prefill_trace.py"
)
ppt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ppt)

MAIN, COMM = 7, 20


def ann(name, ts, dur):
    return {"ph": "X", "cat": "user_annotation", "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": dur}


def launch(corr, ts):
    return {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1,
            "ts": ts, "dur": 1, "args": {"correlation": corr}}


def kernel(corr, name, stream, ts, dur, cat="kernel"):
    return {"ph": "X", "cat": cat, "name": name, "pid": 0, "tid": stream, "ts": ts, "dur": dur,
            "args": {"correlation": corr, "device": 0, "stream": stream}}


def _synthetic_events() -> list[dict]:
    """One layer-ish step: 1000 us wall, 900 us main busy, 50 us exposed AllGather, 50 us host gap.

    Main stream 7:  wqkv 1000-1100, attn.global 1100-1300, attn.local 1300-1400, moe.up 1400-1700,
                    idle 1700-1800, moe.down 1800-1950, norm 1950-2000.
    Comm stream 20: SendRecv 1450-1650 (hidden under moe.up), AllGather 1650-1750 (50 us exposed).
    """
    return [
        ann("execute_model", 0, 400),
        ann("dense.wqkv", 0, 50), launch(1, 10),
        ann("attn.global", 50, 30), launch(2, 60),
        ann("attn.local", 80, 20), launch(3, 90),
        ann("moe", 100, 200), launch(4, 110), launch(5, 120),
        ann("comm.all_gather", 130, 10), launch(6, 135),
        launch(7, 150),
        ann("norm_residual", 300, 20), launch(8, 310),
        kernel(1, "sm90_xmma_gemm_bf16bf16_bf16f32", MAIN, 1000, 100),
        kernel(2, "kernel_unified_attention_2d", MAIN, 1100, 200),
        kernel(3, "kernel_unified_attention_2d", MAIN, 1300, 100),
        kernel(4, "void grouped_fp8_projection<2, true, false>(unsigned char const*)", MAIN, 1400, 300),
        kernel(5, "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)", COMM, 1450, 200),
        kernel(6, "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)", COMM, 1650, 100),
        kernel(7, "void grouped_fp8_projection<2, false, true>(unsigned char const*)", MAIN, 1800, 150),
        kernel(8, "void vllm::rms_norm_kernel<c10::BFloat16>(c10::BFloat16*)", MAIN, 1950, 50),
    ]


def _stage_b_events() -> list[dict]:
    """Overlapped wo + MoE ring step with no "moe" tag open at any launch: 700 us wall.

    Main stream 7:  quant 1000-1050, wo GEMM 1050-1250, Memcpy DtoD 1250-1300, clamp 1300-1320,
                    pow 1320-1340, idle 1340-1400, ring add 1400-1500, final combine 1500-1600,
                    idle 1600-1650, residual norm 1650-1700.
    Comm stream 20: AllReduce 1260-1400 (60 us exposed), SendRecv 1400-1550 (hidden),
                    ReduceScatter 1550-1620 (20 us exposed), AllGather 1620-1640 (exposed),
                    host gap 1640-1650.
    """
    nccl = "(ncclDevKernelArgsStorage<4096ul>)"
    return [
        ann("dense.wo", 0, 30), launch(1, 5), launch(2, 10),
        launch(3, 40), launch(4, 50), launch(5, 60), launch(6, 70), launch(7, 80),
        launch(8, 90), launch(9, 100), launch(10, 110), launch(11, 120), launch(12, 130),
        kernel(1, "void vllm::dynamic_per_token_scaled_fp8_quant_kernel_strided<c10::BFloat16>", MAIN, 1000, 50),
        kernel(2, "void cutlass::device_kernel<cutlass::gemm::kernel::GemmUniversal<>>", MAIN, 1050, 200),
        kernel(3, "Memcpy DtoD (Device -> Device)", MAIN, 1250, 50, cat="gpu_memcpy"),
        kernel(4, "void at::native::vectorized_elementwise_kernel<4, at::native::clamp_scalar_kernel_impl>",
               MAIN, 1300, 20),
        kernel(5, "void at::native::vectorized_elementwise_kernel<4, at::native::pow_tensor_scalar_kernel_impl>",
               MAIN, 1320, 20),
        kernel(6, "ncclDevKernel_AllReduce_Sum_bf16_RING_LL" + nccl, COMM, 1260, 140),
        kernel(7, "void fp8_b128_add_inplace_kernel(unsigned char*)", MAIN, 1400, 100),
        kernel(8, "ncclDevKernel_SendRecv" + nccl, COMM, 1400, 150),
        kernel(9, "void fp8_b128_final_rmsnorm_combine_kernel(c10::BFloat16*)", MAIN, 1500, 100),
        kernel(10, "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL" + nccl, COMM, 1550, 70),
        kernel(11, "ncclDevKernel_AllGather_RING_LL" + nccl, COMM, 1620, 20),
        kernel(12, "void _residual_norm_kernel<c10::BFloat16>(c10::BFloat16*)", MAIN, 1650, 50),
    ]


class TestProfilerConfig(unittest.TestCase):
    def test_install_is_noop_when_env_unset_or_empty(self):
        env = {k: v for k, v in os.environ.items() if k != "SPARK_ERGO_PREFILL_TRACE"}
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(install_prefill_profiler())
            self.assertIsNone(trace_config())
        with patch.dict(os.environ, {"SPARK_ERGO_PREFILL_TRACE": "  "}):
            self.assertFalse(install_prefill_profiler())

    def test_step_selection_and_defaults(self):
        self.assertEqual(parse_steps("1,2,12"), frozenset({1, 2, 12}))
        self.assertEqual(parse_steps(" 3 , 5 ,"), frozenset({3, 5}))
        for bad in ("", "0,2", "x"):
            with self.assertRaises(ValueError):
                parse_steps(bad)
        self.assertEqual(
            trace_config({"SPARK_ERGO_PREFILL_TRACE": "/cache/profiles"}),
            ("/cache/profiles", frozenset({1, 2, 12}), 4096),
        )
        self.assertEqual(
            trace_config({"SPARK_ERGO_PREFILL_TRACE": "/t", "SPARK_ERGO_PREFILL_TRACE_STEPS": "4",
                          "SPARK_ERGO_PREFILL_TRACE_MIN_TOKENS": "8192"}),
            ("/t", frozenset({4}), 8192),
        )

    def test_module_tags(self):
        def fake(cls, **attrs):
            return type(cls, (), attrs)()

        self.assertEqual(_module_tag("layers.0.attention.wqkv", fake("QKVParallelLinear")), "dense.wqkv")
        self.assertEqual(_module_tag("layers.0.attention.wo", fake("RowParallelLinear")), "dense.wo")
        self.assertEqual(_module_tag("layers.0.feed_forward.shared_down_proj", fake("RowParallelLinear")), "dense.shared")
        self.assertEqual(_module_tag("layers.0.feed_forward.shared_up_proj", fake("ColumnParallelLinear")), "dense.shared")
        self.assertEqual(_module_tag("x.attn", fake("Attention", sliding_window=4096)), "attn.local")
        self.assertEqual(_module_tag("x.attn", fake("Attention", sliding_window=None)), "attn.global")
        self.assertEqual(_module_tag("x.ffn", fake("ErgoExl3TPMoEFeedForward")), "moe")
        self.assertEqual(_module_tag("x.norm", fake("RMSNorm")), "norm_residual")
        self.assertIsNone(_module_tag("x.embed", fake("VocabParallelEmbedding")))


class TestTraceParser(unittest.TestCase):
    def test_bucket_overlap_gap_and_conservation(self):
        r = ppt.analyze(_synthetic_events())
        self.assertEqual(r["main_stream"], (0, MAIN))
        self.assertEqual(r["comm_streams"], [(0, COMM)])
        self.assertEqual(r["wall_us"], 1000)
        self.assertEqual(r["busy_us"], {
            "dense.wqkv": 100, "attn.global": 200, "attn.local": 100,
            "moe.up": 300, "moe.down": 150, "norm_residual": 50,
        })
        self.assertEqual(r["gap_us"], {"comm.moe_ag": 50, ppt.HOST_GAP: 50})
        self.assertEqual(r["side_comm_us"], {"comm.moe_ring": 200, "comm.moe_ag": 100})
        self.assertEqual(r["comm_busy_us"], 300)
        self.assertEqual(r["comm_overlap_us"], 250)
        self.assertAlmostEqual(r["overlap_frac"], 250 / 300)
        self.assertLess(r["conservation_err"], ppt.TOLERANCE)
        self.assertEqual(r["conservation_err"], 0.0)

    def test_double_counted_main_kernel_fails_conservation(self):
        events = _synthetic_events()
        events.append(dict(events[-8]))  # duplicate the 100 us wqkv kernel
        self.assertGreater(ppt.analyze(events)["conservation_err"], ppt.TOLERANCE)

    def test_classifier_rules(self):
        c = ppt.classify
        self.assertEqual(c("void vllm::scaled_fp8_quant_kernel<float>", ("dense.shared",)), "dense.quant")
        self.assertEqual(c("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", ("dense.wo", "comm.all_reduce")), "comm.wo_ar")
        self.assertEqual(c("rotate_quant_permute_input", ("moe",)), "moe.rot")
        self.assertEqual(c("fp8_b128_add_inplace_kernel", ("moe",)), "moe.ring_compute")
        self.assertEqual(c("void fp8_b128_final_rmsnorm_combine_kernel", ()), "moe.ring_compute")
        self.assertEqual(c("void pack_bf16_to_fp8_b128_kernel", ("moe",)), "moe.pack_combine")
        self.assertEqual(c("void fp8_b128_add_to_bf16_kernel", ("moe",)), "moe.pack_combine")
        self.assertEqual(c("void vllm::dynamic_per_token_scaled_fp8_quant_kernel", ()), "dense.quant")
        self.assertEqual(c("void vllm::scaled_fp8_quant_kernel<float>", ("moe",)), "dense.quant")
        self.assertEqual(c("void _residual_norm_kernel<c10::BFloat16>", ()), "norm_residual")
        self.assertEqual(c("Memcpy DtoD (Device -> Device)", ()), "memcpy_dtod")
        self.assertEqual(c("Memcpy DtoD (Device -> Device)", ("moe", "comm.all_gather")), "memcpy_dtod")
        for kern in ("clamp_scalar_kernel_impl", "clamp_min_scalar_kernel_impl", "pow_tensor_scalar_kernel_impl"):
            name = f"void at::native::vectorized_elementwise_kernel<4, {kern}>"
            self.assertEqual(c(name, ()), "dense.shared_act", kern)
            self.assertEqual(c(name, ("moe",)), "dense.shared_act", kern)
            self.assertEqual(c(name, ("norm_residual",)), "norm_residual", kern)
            self.assertEqual(c(name, ("attn.local",)), "attn.local", kern)
        self.assertEqual(c("void at::native::sbtopk::gatherTopK<float>", ("moe",)), "moe.router_sort")
        self.assertEqual(c("void vllm::rotary_embedding_kernel<c10::BFloat16>", ()), "attn.rope_kv")
        self.assertEqual(c("void at::native::vectorized_elementwise_kernel<4>", ()), "other")

    def test_nccl_kernels_bucket_by_name(self):
        c = ppt.classify
        nccl = "(ncclDevKernelArgsStorage<4096ul>)"
        cases = {
            "ncclDevKernel_SendRecv": "comm.moe_ring",
            "ncclDevKernel_AllGather_RING_LL": "comm.moe_ag",
            "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL": "comm.moe_rs",
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL": "comm.wo_ar",
        }
        for chain in ((), ("dense.wo",), ("dense.wo", "comm.all_reduce"), ("comm.all_gather",)):
            for name, bucket in cases.items():
                self.assertEqual(c(name + nccl, chain), bucket, (name, chain))
        for name, bucket in cases.items():
            in_moe = "comm.moe_ring" if bucket == "comm.wo_ar" else bucket
            self.assertEqual(c(name + nccl, ("moe", "comm.all_reduce")), in_moe, name)
        # Non-NCCL collectives keep the tag-based split.
        self.assertEqual(c("cross_device_reduce_1stage", ("dense.wo",)), "comm.wo_ar")
        self.assertEqual(c("sparknet_allgather", ("moe",)), "comm.moe_ag")
        self.assertEqual(c("oneshot_allreduce", ("moe",)), "comm.moe_ring")

    def test_stage_b_trace_buckets_and_conservation(self):
        r = ppt.analyze(_stage_b_events())
        self.assertEqual(r["main_stream"], (0, MAIN))
        self.assertEqual(r["comm_streams"], [(0, COMM)])
        self.assertEqual(r["wall_us"], 700)
        self.assertEqual(r["busy_us"], {
            "dense.quant": 50, "dense.wo": 200, "memcpy_dtod": 50, "dense.shared_act": 40,
            "moe.ring_compute": 200, "norm_residual": 50,
        })
        self.assertEqual(r["side_comm_us"], {
            "comm.wo_ar": 140, "comm.moe_ring": 150, "comm.moe_rs": 70, "comm.moe_ag": 20,
        })
        self.assertEqual(r["gap_us"], {"comm.wo_ar": 60, "comm.moe_rs": 20, "comm.moe_ag": 20, ppt.HOST_GAP: 10})
        self.assertEqual(r["comm_busy_us"], 380)
        self.assertEqual(r["comm_overlap_us"], 280)
        self.assertEqual(r["conservation_err"], 0.0)

    def test_cli_reads_gzip_and_prints_table(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r0_step12_T8192.json.gz")
            with gzip.open(path, "wt") as f:
                json.dump({"traceEvents": _synthetic_events()}, f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = ppt.main([path, "--layers", "2"])
        text = out.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("| moe.up | 0.300 | 0.1500 | 30.0 |", text)
        self.assertIn("| exposed: comm.moe_ag | 0.050 | 0.0250 | 5.0 |", text)
        self.assertIn("(83.3%)", text)
        self.assertIn("error 0.00% OK", text)


if __name__ == "__main__":
    unittest.main()
