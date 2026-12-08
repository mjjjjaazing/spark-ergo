"""Decode profiler gating, step/ring bookkeeping with fakes, and decode trace-parser accounting."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from spark_ergo.vllm_plugin import decode_profiler as dp

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("parse_decode_trace", ROOT / "scripts" / "parse_decode_trace.py")
pdt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pdt)

MAIN, SIDE = 7, 20


# ---------------------------------------------------------------- tracer fakes


class FakeGpu:
    def __init__(self, log):
        self.t, self.synced, self.log = 0.0, False, log

    def sync(self):
        self.synced = True
        self.log.append("sync")


class FakeEvent:
    def __init__(self, gpu):
        self.gpu, self.t = gpu, None

    def record(self):
        self.gpu.t += 1.0
        self.t = self.gpu.t
        self.gpu.log.append("record")

    def elapsed_time(self, other):
        assert self.gpu.synced, "ring read before the single sync"
        return other.t - self.t


class FakeProfiler:
    def __init__(self, steps, on_ready, log):
        self.steps, self.on_ready, self.log, self.n = steps, on_ready, log, 0

    def start(self):
        self.log.append("prof.start")

    def step(self):
        self.n += 1
        self.log.append("prof.step")
        if self.n == dp.WARMUP + self.steps:
            self.on_ready(self)

    def stop(self):
        self.log.append("prof.stop")

    def export_chrome_trace(self, path):
        self.log.append("export")
        with open(path, "w") as f:
            json.dump({"traceEvents": []}, f)


def make_tracer(out_dir, start=3, steps=2, ring=4, events=True):
    log, annotations = [], []
    gpu = FakeGpu(log)
    clock = iter(range(0, 10**12, 1_000_000))

    @contextlib.contextmanager
    def annotate(name):
        annotations.append(name)
        yield

    tr = dp.DecodeTracer(
        out_dir, start, steps, rank=lambda: 2,
        make_profiler=lambda n, cb: FakeProfiler(n, cb, log), synchronize=gpu.sync,
        make_event=(lambda: FakeEvent(gpu)) if events else None, annotate=annotate,
        clock=lambda: next(clock), ring=ring,
    )
    return tr, log, annotations


def run_step(tr, reqs, toks):
    """Mimic execute_model + sample_tokens with sample -> rejection -> propose."""
    noop = lambda: None  # noqa: E731
    tr.begin_step(reqs, toks)
    tr.run("target_forward", noop)
    tr.stamp("t_exec1")
    tr.stamp("t_samp0")
    tr.run("sample", lambda: tr.run("rejection_sampler", noop))
    tr.run("propose", noop)
    tr.end_step()


SEQUENCE = [(1, 500), (1, 5), (1, 5), (2, 10), (1, 5), (1, 5), (1, 5), (1, 1), (1, 5)]


def read_cadence(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class TestConfigAndOffPath(unittest.TestCase):
    def test_trace_config(self):
        self.assertIsNone(dp.trace_config({}))
        self.assertIsNone(dp.trace_config({"SPARK_ERGO_DECODE_TRACE": "  "}))
        self.assertEqual(dp.trace_config({"SPARK_ERGO_DECODE_TRACE": "/t"}), ("/t", 20, 6, True))
        self.assertEqual(
            dp.trace_config({"SPARK_ERGO_DECODE_TRACE": "/t", "SPARK_ERGO_DECODE_TRACE_START": "5",
                             "SPARK_ERGO_DECODE_TRACE_STEPS": "3", "SPARK_ERGO_DECODE_TRACE_EVENTS": "0"}),
            ("/t", 5, 3, False),
        )
        for bad in ({"SPARK_ERGO_DECODE_TRACE_START": "0"}, {"SPARK_ERGO_DECODE_TRACE_STEPS": "0"}):
            with self.assertRaises(ValueError):
                dp.trace_config({"SPARK_ERGO_DECODE_TRACE": "/t", **bad})

    def test_qualifying_filter(self):
        self.assertTrue(dp.qualifies(1, 2))
        self.assertTrue(dp.qualifies(1, 16))
        for reqs, toks in ((1, 1), (1, 17), (2, 4), (0, 4), (1, 500)):
            self.assertFalse(dp.qualifies(reqs, toks), (reqs, toks))

    def test_off_path_imports_and_patches_nothing(self):
        code = (
            "import sys\n"
            "from spark_ergo.vllm_plugin.decode_profiler import install_decode_profiler\n"
            "assert install_decode_profiler() is False\n"
            "bad = [m for m in ('torch', 'vllm') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('clean')\n"
        )
        for value in (None, "", "   "):
            env = {k: v for k, v in os.environ.items() if not k.startswith("SPARK_ERGO_DECODE_TRACE")}
            if value is not None:
                env["SPARK_ERGO_DECODE_TRACE"] = value
            env["PYTHONPATH"] = str(ROOT)
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.strip(), "clean")

    def test_register_installs_next_to_prefill_profiler(self):
        src = (ROOT / "spark_ergo" / "vllm_plugin" / "__init__.py").read_text()
        self.assertIn("    install_prefill_profiler()\n    install_decode_profiler()\n", src)


class TestDecodeTracer(unittest.TestCase):
    def test_window_ring_and_single_sync(self):
        with tempfile.TemporaryDirectory() as d:
            tr, log, annotations = make_tracer(d)
            for reqs, toks in SEQUENCE:
                run_step(tr, reqs, toks)
            self.assertTrue(tr.done)
            self.assertEqual(log.count("sync"), 1)
            self.assertEqual(log.count("prof.start"), 1)
            # sync after the last recorded event, before the profiler's last step and the export
            sync = log.index("sync")
            self.assertNotIn("record", log[sync:])
            self.assertEqual(log[sync:], ["sync", "prof.step", "export", "prof.stop"])
            self.assertEqual(log.count("prof.step"), dp.WARMUP + 2)
            # record_function only while the profiler window runs: 4 window steps x 4 regions
            self.assertEqual(len(annotations), 16)
            self.assertEqual(annotations[:4], ["ergo.target_forward", "ergo.sample", "ergo.rejection_sampler",
                                               "ergo.propose"])

            self.assertTrue(os.path.exists(os.path.join(d, "r2_trace.json")))
            self.assertEqual([p for p in os.listdir(d) if "tmp" in p], [])
            rows = read_cadence(os.path.join(d, "r2_cadence.jsonl"))
        meta, steps = rows[0], rows[1:]
        self.assertEqual((meta["kind"], meta["rank"], meta["start"], meta["steps"]), ("meta", 2, 3, 2))
        self.assertEqual([r["step"] for r in steps], list(range(1, 9)))  # the 9th step ran after done
        self.assertEqual([r["q"] for r in steps], [None, 1, 2, None, 3, 4, 5, None])
        self.assertEqual([r.get("window") for r in steps], [None] * 4 + [0, 1, 2, 3])
        for r in steps:
            self.assertLess(r["t_exec0"], r["t_exec1"])
            self.assertLess(r["t_samp0"], r["t_samp1"])
        # ring of 4: q5 reused q1's slot, so steps 3, 5, 6, 7 keep GPU times; non-qualifying steps record none
        gpu = {r["step"]: r["gpu"] for r in steps if "gpu" in r}
        self.assertEqual(sorted(gpu), [3, 5, 6, 7])
        base = {"target_forward_ms": 1.0, "sample_ms": 3.0, "rejection_sampler_ms": 1.0, "propose_ms": 1.0,
                "compute_logits_ms": 1.0}
        self.assertEqual(gpu[3], base)
        self.assertEqual(gpu[5], base)
        self.assertEqual(gpu[6], {**base, "gpu_cadence_ms": 8.0})
        self.assertEqual(gpu[7], {**base, "gpu_cadence_ms": 8.0})
        self.assertIsNone(tr.cur)

    def test_events_off_still_syncs_once_and_writes_cadence(self):
        with tempfile.TemporaryDirectory() as d:
            tr, log, _ = make_tracer(d, start=1, steps=1, events=False)
            for _ in range(5):
                run_step(tr, 1, 4)
            rows = read_cadence(os.path.join(d, "r2_cadence.jsonl"))
        self.assertEqual(log.count("sync"), 1)
        self.assertEqual(len(rows), 1 + dp.WARMUP + 1)
        self.assertFalse(any("gpu" in r for r in rows))

    def test_step_without_sample_tokens_is_closed_by_next_step(self):
        with tempfile.TemporaryDirectory() as d:
            tr, _, _ = make_tracer(d, start=100)
            tr.begin_step(1, 4)
            first = tr.cur
            tr.begin_step(1, 4)
            self.assertIn("t_samp1", first)
            self.assertEqual(tr.step, 2)

    def test_no_marks_outside_open_step(self):
        with tempfile.TemporaryDirectory() as d:
            tr, log, annotations = make_tracer(d)
            self.assertEqual(tr.run("propose", lambda: 7), 7)  # e.g. dummy-run propose during capture
            tr.end_step()
            self.assertEqual((log, annotations), ([], []))


# ---------------------------------------------------------------- synthetic Chrome trace


def ann(name, ts, dur):
    return {"ph": "X", "cat": "user_annotation", "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": dur}


def launch(corr, ts, name="cudaGraphLaunch"):
    return {"ph": "X", "cat": "cuda_runtime", "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": 1,
            "args": {"correlation": corr}}


def kernel(corr, name, ts, dur, stream=MAIN):
    return {"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": stream, "ts": ts, "dur": dur,
            "args": {"correlation": corr, "device": 0, "stream": stream}}


GEMM = "void exl3_gemm_kernel<4, 128>(half const*)"
ATTN = "kernel_unified_attention_2d"
# (corr, name, start, end, expected bucket) on the main stream; one decode step, 620 us wall.
MAIN_OPS = [
    (1, "void vllm::rms_norm_kernel<c10::BFloat16>", 1000, 1010, "attn_norms_rope_kv"),
    (1, GEMM, 1010, 1060, "attn_qkv_wo_gemm"),                      # QKV
    (1, "void vllm::rotary_embedding_kernel<bf16>", 1060, 1070, "attn_norms_rope_kv"),
    (1, ATTN, 1070, 1090, "attn_kernel"),
    (1, GEMM, 1090, 1130, "attn_qkv_wo_gemm"),                      # WO
    (1, "sparknet_oneshot_allreduce_kernel", 1130, 1150, "comm_wo_small"),
    (1, "void vllm::rms_norm_kernel<c10::BFloat16>", 1150, 1155, "attn_norms_rope_kv"),
    (1, GEMM, 1155, 1160, "router"),                                # gate GEMM after the WO reduce
    (1, "void at::native::sbtopk::gatherTopK<float>", 1160, 1165, "router"),
    (1, GEMM, 1165, 1185, "shared_expert"),
    (1, "_relu2_fp8_quant_kernel", 1185, 1190, "shared_expert"),
    (1, GEMM, 1190, 1210, "shared_expert"),
    (1, "exl3_moe_coop_kernel", 1220, 1320, "routed_moe"),           # 1210-1220 intra-graph gap
    (1, "pack_bf16_to_fp8_b128_kernel", 1320, 1325, "expert_norm_combine"),
    (1, "sparknet_reduce_kernel", 1325, 1365, "comm_moe"),
    (1, "_expert_inv_rms", 1365, 1370, "expert_norm_combine"),
    (1, "_combine_experts", 1370, 1380, "expert_norm_combine"),
    (1, GEMM, 1380, 1390, "attn_qkv_wo_gemm"),                      # next layer QKV
    (2, "gemv_bf16_lm_head", 1400, 1440, "target_lm_head_gather"),   # 1390-1400 host gap
    (3, "sparknet_gather_kernel", 1440, 1450, "target_lm_head_gather"),
    (4, "rejection_greedy_sample_kernel", 1460, 1470, "rejection_sampler"),
    (5, GEMM, 1500, 1520, "dspark_fc_kv"),
    (5, "sparknet_allgather_kernel", 1520, 1530, "dspark_comm"),
    (5, "reshape_and_cache_flash_kernel", 1530, 1535, "dspark_fc_kv"),
    (5, ATTN, 1535, 1545, "dspark_layers"),
    (5, GEMM, 1545, 1575, "dspark_layers"),
    (5, GEMM, 1575, 1605, "dspark_lm_head"),
    (5, "draft_markov_kernel", 1605, 1615, "dspark_markov"),
    (5, "argmax_kernel", 1615, 1620, "dspark_markov"),
]
SIDE_OP = (1, "sparknet_reduce_kernel", 1205, 1215)  # covers 5 us of shared GEMM and 5 us of the gap


def synthetic_events(shift=0.0, late=0.0, warm=False, clip=0.0):
    """Rank trace; `shift` moves the GPU clock, `late` delays every collective's start (same end).

    `warm` prepends the same step 1000 us earlier with no tagged launch (a profiler warmup step whose
    launches fell outside the trace); `clip` drops warmup kernels starting before warm-step time `clip`.
    """
    events = [
        ann("ProfilerStep#2", 0, 1000),
        ann("ergo.target_forward", 10, 90), launch(1, 20),
        ann("ergo.sample", 110, 90), launch(2, 120, "cudaLaunchKernel"), launch(3, 130, "cudaLaunchKernel"),
        ann("ergo.rejection_sampler", 150, 30), launch(4, 160, "cudaLaunchKernel"),
        ann("ergo.propose", 210, 90), launch(5, 220),
    ]
    for corr, name, t0, t1, _ in MAIN_OPS:
        d = late if pdt.COMM_RE.search(name) else 0.0
        events.append(kernel(corr, name, t0 + shift + d, t1 - t0 - d))
        if warm and t0 - 1000 >= clip:
            events.append(kernel(corr + 100, name, t0 - 1000 + shift + d, t1 - t0 - d))
    corr, name, t0, t1 = SIDE_OP
    events.append(kernel(corr, name, t0 + shift + late, t1 - t0 - late, stream=SIDE))
    if warm:
        events.append(kernel(corr + 100, name, t0 - 1000 + shift + late, t1 - t0 - late, stream=SIDE))
    return events


class TestDecodeTraceParser(unittest.TestCase):
    def test_classification_of_every_kernel(self):
        streams = pdt.gpu_ops(synthetic_events())
        pdt.classify_main(streams[(0, MAIN)])
        got = [op["bucket"] for op in streams[(0, MAIN)]]
        self.assertEqual(got, [b for *_, b in MAIN_OPS])
        self.assertTrue(set(got) <= set(pdt.BUCKETS))

    def test_buckets_gaps_and_conservation(self):
        r = pdt.analyze(synthetic_events())
        self.assertEqual(r["main_stream"], [0, MAIN])
        self.assertEqual(r["steps"], 1)
        self.assertEqual(r["wall_us"], 620)
        self.assertEqual(r["gap_us"], {"comm_moe": 5, "intra_graph_gap": 5, "host_inter_launch_gap": 50})
        self.assertEqual(r["side_busy_us"], {"comm_moe": 10})
        self.assertEqual(r["bucket_us"], {
            "routed_moe": 100, "shared_expert": 45, "router": 10, "expert_norm_combine": 20, "comm_moe": 45,
            "comm_wo_small": 20, "attn_qkv_wo_gemm": 100, "attn_kernel": 20, "attn_norms_rope_kv": 25,
            "target_lm_head_gather": 50, "rejection_sampler": 10, "dspark_fc_kv": 25, "dspark_layers": 40,
            "dspark_lm_head": 30, "dspark_markov": 15, "dspark_comm": 10, "intra_graph_gap": 5,
            "host_inter_launch_gap": 50,
        })
        self.assertEqual(sum(r["bucket_us"].values()), r["wall_us"])
        self.assertEqual(r["conservation_err"], 0.0)

    def test_double_counted_kernel_fails_conservation(self):
        events = synthetic_events()
        events.append(dict(events[-5]))
        self.assertGreater(pdt.analyze(events)["conservation_err"], pdt.TOLERANCE)

    def test_multi_rank_alignment_wait_and_transfer(self):
        ranks = {0: pdt.analyze(synthetic_events()), 1: pdt.analyze(synthetic_events(shift=5000, late=4))}
        self.assertEqual(ranks[1]["conservation_err"], 0.0)
        a = pdt.align(ranks)
        self.assertEqual((a["matched"], a["steps"]), (5, 1))
        self.assertEqual(a["offset_us"], {0: 0.0, 1: 5000.0})
        self.assertEqual(a["drift_us"], {0: 0.0, 1: 0.0})
        self.assertEqual(a["end_residual_us_max"], 0.0)
        self.assertEqual(a["wait_us_per_step"][0], {"comm_wo_small": 4, "comm_moe": 8,
                                                   "target_lm_head_gather": 4, "dspark_comm": 4})
        self.assertEqual(set(a["wait_us_per_step"][1].values()), {0})
        self.assertEqual(a["late_us_per_step"][1], a["wait_us_per_step"][0])
        self.assertEqual(a["transfer_us_per_step"], {"comm_wo_small": 16, "comm_moe": 42,
                                                     "target_lm_head_gather": 6, "dspark_comm": 6})

    def test_untagged_warmup_step_is_inferred_and_counted(self):
        r = pdt.analyze(synthetic_events(warm=True))
        self.assertEqual(r["steps"], 2)
        self.assertEqual(r["wall_us"], 1620)
        self.assertNotIn("other", r["bucket_us"])
        self.assertEqual(r["bucket_us"]["routed_moe"], 200)
        self.assertEqual(r["bucket_us"]["router"], 20)
        self.assertEqual(r["bucket_us"]["dspark_lm_head"], 60)
        self.assertEqual(r["bucket_us"]["target_lm_head_gather"], 100)  # eager kernels matched by name
        self.assertEqual(r["bucket_us"]["host_inter_launch_gap"], 100 + 380)
        self.assertEqual(r["conservation_err"], 0.0)
        self.assertEqual(sorted({c[3] for c in r["collectives"]}), [-2, -1])

    def test_real_layer_order_shared_before_router_and_dense_layer(self):
        fp8 = "_ZN7cutlass13device_kernelI19enable_sm120_familyINS_4gemm6kernel13GemmUniversal"
        quant = "void vllm::dynamic_per_token_scaled_fp8_quant_kernel_strided<c10::BFloat16>"
        ar = "oneshot_allreduce_kernel"
        attn = ["_residual_norm_kernel", quant, fp8, "_qk_norm_rope_kernel", "reshape_and_cache_kernel_flash",
                "kernel_unified_attention", "reduce_segments", quant, fp8, ar, "_residual_norm_kernel"]
        attn_b = ["attn_norms_rope_kv", "attn_qkv_wo_gemm", "attn_qkv_wo_gemm", "attn_norms_rope_kv",
                  "attn_norms_rope_kv", "attn_kernel", "attn_kernel", "attn_qkv_wo_gemm", "attn_qkv_wo_gemm",
                  "comm_wo_small", "attn_norms_rope_kv"]
        mlp = [quant, fp8, "pow_tensor_scalar_kernel", "launch_clamp_scalar", quant, fp8]
        rows = [
            ("_combine_sampled_and_draft_tokens_kernel", "other"),
            ("vocab_parallel_embedding_kernel", "other"),
            (ar, "comm_wo_small"),                                   # embedding reduce
            *zip(attn, attn_b),
            *zip(mlp, ["shared_expert"] * 6), (ar, "comm_wo_small"),  # dense layer 0: MLP reduce
            *zip(attn, attn_b),
            *zip(mlp, ["shared_expert"] * 6),
            ("void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_16x16_128x2_tn_align8>", "router"),
            ("void cublasLt::splitKreduce_kernel<32, 16>", "router"),
            ("void vllm::moe::topkGating<8, 256>", "router"),
            ("void (anonymous namespace)::build_decode_worklist<int, 128, 128>", "routed_moe"),
            ("void (anonymous namespace)::decode_up_relu2_sm121<1, 128>", "routed_moe"),
            ("void (anonymous namespace)::decode_down_scatter_sm121<1, 256>", "routed_moe"),
            (ar, "comm_moe"),
            ("_expert_inv_rms", "expert_norm_combine"), ("_combine_experts", "expert_norm_combine"),
            ("direct_copy_kernel_cuda", "attn_norms_rope_kv"),
            ("_residual_norm_kernel", "attn_norms_rope_kv"), (quant, "attn_qkv_wo_gemm"), (fp8, "attn_qkv_wo_gemm"),
        ]
        ops = [{"ts": i, "end": i + 1, "name": n, "corr": 1, "phase": "target"} for i, (n, _) in enumerate(rows)]
        pdt.classify_main(ops)
        self.assertEqual([op["bucket"] for op in ops], [b for _, b in rows])

    def test_dspark_fc_layers_lm_head_markov(self):
        rows = [  # (name, dur, bucket)
            ("_prepare_dflash_inputs_kernel", 1, "dspark_fc_kv"),
            ("_ZN7cutlass13device_kernelI19enable_sm120_family", 50, "dspark_fc_kv"), ("oneshot_allgather_kernel", 2, "dspark_comm"),
            ("reshape_and_cache_kernel_flash", 1, "dspark_fc_kv"),
            ("oneshot_allreduce_kernel", 5, "dspark_comm"), ("rms_norm_kernel", 1, "dspark_fc_kv"),
            ("exl3_gemv_kernel qkv", 7, "dspark_layers"), ("kernel_unified_attention", 1, "dspark_layers"),
            ("exl3_gemv_kernel wo", 5, "dspark_layers"), ("oneshot_allreduce_kernel", 3, "dspark_comm"),
            ("exl3_gemm_kernel up", 9, "dspark_layers"),
            ("cutlass_80_wmma_tensorop_s161616gemm_bf16_16x16_128x2", 500, "dspark_lm_head"),
            ("oneshot_allgather_kernel", 5, "dspark_comm"),
            ("cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1", 65, "dspark_markov"),
            ("_gumbel_sample_kernel", 1, "dspark_markov"),
            ("cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1", 57, "dspark_markov"),
        ]
        ops = [{"ts": 10 * i, "end": 10 * i + d, "name": n} for i, (n, d, _) in enumerate(rows)]
        self.assertEqual(pdt.dspark_buckets(ops), [b for *_, b in rows])

    def test_alignment_uses_complete_steps_only(self):
        # rank 1's trace starts later: its warmup step lost its first collective (the WO reduce)
        ranks = {0: pdt.analyze(synthetic_events(warm=True)),
                 1: pdt.analyze(synthetic_events(shift=5000, late=4, warm=True, clip=140))}
        self.assertEqual((len(ranks[0]["collectives"]), len(ranks[1]["collectives"])), (10, 9))
        a = pdt.align(ranks)
        self.assertEqual((a["matched"], a["steps"], a["per_step"]), (5, 1, 5))
        self.assertEqual(a["offset_us"], {0: 0.0, 1: 5000.0})
        self.assertEqual(a["end_residual_us_max"], 0.0)
        self.assertEqual(a["wait_us_per_step"][0], {"comm_wo_small": 4, "comm_moe": 8,
                                                   "target_lm_head_gather": 4, "dspark_comm": 4})

    def test_cli_directory_with_tracer_cadence_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            tr, _, _ = make_tracer(d, start=1, steps=2, ring=8)
            for _ in range(6):
                run_step(tr, 1, 5)
            for rank, kw in ((2, {}), (3, {"shift": 777, "late": 2})):
                with open(os.path.join(d, f"r{rank}_trace.json"), "w") as f:  # overwrite the fake export
                    json.dump({"traceEvents": synthetic_events(**kw)}, f)
            out_json = os.path.join(d, "summary.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pdt.main([d, "--json-out", out_json])
            text = buf.getvalue()
            with open(out_json) as f:
                report = json.load(f)
        self.assertEqual(rc, 0, text)
        self.assertIn("| routed_moe | 0.100 | 16.1 |", text)
        self.assertIn("| host_inter_launch_gap | 0.050 | 8.1 |", text)
        self.assertIn("error 0.00% OK", text)
        self.assertIn("## cross-rank collectives", text)
        self.assertEqual(sorted(report["ranks"]), ["2", "3"])
        cad = report["ranks"]["2"]["cadence"]
        self.assertEqual((cad["steps"], cad["qualifying"], cad["window_steps"]), (4, 4, 4))
        self.assertEqual(cad["gpu_ms"]["target_forward_ms"], 1.0)
        self.assertEqual(cad["gpu_ms"]["gpu_cadence_ms"], 8.0)
        self.assertGreater(cad["host_cadence_ms"], 0)
        self.assertIsNone(report["ranks"]["3"]["cadence"])
        self.assertEqual(report["alignment"]["offset_us"], {"2": 0.0, "3": 777.0})


if __name__ == "__main__":
    unittest.main()
