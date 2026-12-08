"""DSpark fast-path config, target head isolation, and FP8 projection."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
import unittest
from unittest import mock

from spark_ergo.config import REPO_ROOT, load_cluster_config, load_json, validate_cluster_config
from spark_ergo.render import render_cluster_plan


_FP8_FLAG = "SPARK_ERGO_DSPARK_FP8_LM_HEAD"
_MODEL = "spark_ergo.vllm_plugin.dspark_exl3_model"


class TestDSparkFastPathConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_cluster_config()
        self.nodes = load_json(REPO_ROOT / "config" / "nodes.example.json")
        self.profile = "tp4-ring-exl3-250"
        self.prof = self.cfg["profiles"][self.profile]

    def test_topk_requires_a_positive_integer(self) -> None:
        for value in (None, True, False, 0, -1, 16.0, "16", []):
            with self.subTest(value=value):
                self.prof["dspark_draft_topk"] = value
                self.assertEqual(validate_cluster_config(self.cfg), [
                    f"Profile '{self.profile}': dspark_draft_topk must be a positive integer",
                ])
        self.prof["dspark_draft_topk"] = 16
        self.assertEqual(validate_cluster_config(self.cfg), [])

    def test_topk_only_changes_speculative_config(self) -> None:
        for profile in ("tp4-ring-exl3-250", "tp4-ring-mxfp4-stream"):
            with self.subTest(profile=profile):
                self.cfg["profiles"][profile].pop("dspark_draft_topk", None)
                ranks = render_cluster_plan(self.cfg, self.nodes, profile)
                self.cfg["profiles"][profile]["dspark_draft_topk"] = 32
                enabled = render_cluster_plan(self.cfg, self.nodes, profile)
                for rank, feature_rank in zip(ranks, enabled):
                    argv = rank["argv"]
                    pos = argv.index("--speculative-config") + 1
                    spec = json.loads(argv[pos])
                    self.assertNotIn("dspark_draft_topk", spec)
                    spec["dspark_draft_topk"] = 32
                    self.assertEqual(json.loads(feature_rank["argv"][pos]), spec)
                    self.assertEqual(feature_rank["argv"][:pos], argv[:pos])
                    self.assertEqual(feature_rank["argv"][pos + 1:], argv[pos + 1:])

    def test_m18_flags_render_on_all_ranks(self) -> None:
        common_flags = (
            "SPARK_ERGO_DECODE_FUSED_NOPE_NORM=1",
            "SPARK_ERGO_DECODE_MOE_V4=1",
            "SPARK_ERGO_DECODE_ROUTER_OVERLAP=1",
            "SPARK_ERGO_DECODE_RS_MIN_TOKENS=8",
            "SPARK_ERGO_FUSED_SHARED_ROUTED_NORM=1",
            "SPARK_ERGO_SM121_FP8_GEMV=1",
            "SPARK_ERGO_SM121_FP8_GEMV_MAX_M=8",
            "SPARK_ERGO_SPARKNET_REDUCE_SCATTER=1",
        )
        for profile, extra in ((self.profile, (f"{_FP8_FLAG}=1",)), ("tp4-ring-exl3-250-4k", ())):
            for rank in render_cluster_plan(self.cfg, self.nodes, profile):
                with self.subTest(profile=profile, rank=rank["rank"]):
                    argv = rank["argv"]
                    env = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-e"]
                    for flag in common_flags + extra:
                        name, _, _ = flag.partition("=")
                        options = [option for option in env if option.startswith(f"{name}=")]
                        self.assertEqual(options, [flag])


def _stubbed_model() -> tuple[types.ModuleType, types.ModuleType]:
    """Load the model in a private module with minimal CPU-only vLLM stand-ins."""
    modules = {}
    for package, names in {
        "torch.nn": ("Module",),
        "torch.nn.functional": (),
        "vllm": (),
        "vllm._custom_ops": (),
        "vllm.config": ("VllmConfig",),
        "vllm.distributed": ("get_tensor_model_parallel_rank", "get_tensor_model_parallel_world_size"),
        "vllm.model_executor.layers.linear": (
            "ColumnParallelLinear", "LinearBase", "LinearMethodBase", "QKVParallelLinear",
            "RowParallelLinear",
        ),
        "vllm.model_executor.layers.quantization": ("QuantizationConfig",),
        "vllm.model_executor.layers.vocab_parallel_embedding": ("ParallelLMHead",),
        "vllm.model_executor.model_loader.weight_utils": ("default_weight_loader",),
        "vllm.model_executor.models.qwen3_dspark": ("Qwen3DSparkForCausalLM",),
        "vllm.model_executor.models.utils": ("maybe_prefix",),
        "spark_ergo.vllm_plugin.ergo_exl3_quant": ("ErgoExl3LinearMethod",),
    }.items():
        module = modules[package] = types.ModuleType(package)
        for name in names:
            setattr(module, name, type(name, (), {}))
    torch = modules["torch"] = types.ModuleType("torch")
    torch.nn = modules["torch.nn"]
    torch.nn.functional = modules["torch.nn.functional"]
    torch.inference_mode = lambda: (lambda fn: fn)
    torch.bfloat16 = "bf16"
    modules["vllm.model_executor.models.qwen3_dspark"].Qwen3DSparkForCausalLM.process_weights_after_loading = (
        lambda self: None
    )
    modules["vllm"]._custom_ops = modules["vllm._custom_ops"]
    modules["vllm._custom_ops"].scaled_fp8_quant = mock.Mock()
    spec = importlib.util.spec_from_file_location(
        "_dspark_fast_path_test_model", REPO_ROOT / (_MODEL.replace(".", "/") + ".py"),
    )
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, modules["vllm"]


class TestDSparkFP8HeadAlias(unittest.TestCase):
    def setUp(self) -> None:
        self.module, vllm = _stubbed_model()
        self.ops = vllm._custom_ops
        patch = mock.patch.dict(sys.modules, {"vllm": vllm, "vllm._custom_ops": self.ops})
        patch.start()
        self.addCleanup(patch.stop)
        model_cls = self.module.ErgoDSparkExl3ForCausalLM
        self.draft = model_cls.__new__(model_cls)
        self.draft.config = types.SimpleNamespace(draft_vocab_size=4)
        self.draft.target_vocab_size = 4
        self.draft.logits_processor = types.SimpleNamespace(head_dtype="bf16")
        self.draft.has_own_lm_head = False
        self.target_head = self.module.ParallelLMHead()
        self.target_head.weight = mock.Mock(dtype="bf16", is_cuda=True)
        self.target_head.quant_method = object()

    def test_default_and_explicit_zero_keep_the_target_alias(self) -> None:
        for env in ({}, {_FP8_FLAG: "0"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                self.draft.process_weights_after_loading()
                self.draft.lm_head = self.target_head
                self.assertIs(self.draft.lm_head, self.target_head)
                self.ops.scaled_fp8_quant.assert_not_called()

    def test_opt_in_only_quantizes_on_post_load_alias(self) -> None:
        weight_fp8, scale = mock.Mock(), mock.Mock()
        self.ops.scaled_fp8_quant.return_value = (weight_fp8, scale)
        placeholder = self.module.ParallelLMHead()
        target_method = self.target_head.quant_method
        with mock.patch.dict(os.environ, {_FP8_FLAG: "1"}):
            self.draft.lm_head = placeholder
            self.draft.process_weights_after_loading()
            self.ops.scaled_fp8_quant.assert_not_called()
            del self.draft.lm_head
            self.draft.lm_head = self.target_head
        self.ops.scaled_fp8_quant.assert_called_once_with(
            self.target_head.weight.contiguous(), use_per_token_if_dynamic=True,
        )
        self.assertIs(self.target_head.quant_method, target_method)
        self.assertIsNot(self.draft.lm_head, self.target_head)
        self.assertIs(self.draft.lm_head.quant_method.w_fp8_t, weight_fp8.t())
        self.assertIs(self.draft.lm_head.quant_method.w_scale_t, scale.reshape(1, -1))

    def test_pruned_and_private_heads_are_ineligible(self) -> None:
        for vocab, own_head in ((3, False), (4, True)):
            with self.subTest(vocab=vocab, own_head=own_head):
                self.draft.config.draft_vocab_size = vocab
                self.draft.has_own_lm_head = own_head
                with mock.patch.dict(os.environ, {_FP8_FLAG: "1"}):
                    with self.assertRaisesRegex(ValueError, "shares the target"):
                        self.draft.process_weights_after_loading()
                self.ops.scaled_fp8_quant.assert_not_called()

    def test_cpu_reference_exercises_per_channel_and_per_token_scaling(self) -> None:
        # E4M3FN codes represented as floats so this fixture also runs without torch.
        levels = [
            math.ldexp((1 if exponent else 0) + mantissa / 8, max(1, exponent) - 7)
            for exponent, mantissa in (divmod(code, 8) for code in range(127))
        ]

        def quantize(matrix, *, use_per_token_if_dynamic):
            self.assertTrue(use_per_token_if_dynamic)
            codes, scales = [], []
            for row in matrix.rows:
                scale = max(max(map(abs, row)) / 448, 1 / (448 * 512))
                scales.append([scale])
                codes.append([
                    math.copysign(min(levels, key=lambda level: abs(abs(x) / scale - level)), x)
                    for x in row
                ])
            return _ReferenceMatrix(codes), _ReferenceMatrix(scales)

        def scaled_mm(x, w_t, x_scale, w_scale, *, out_dtype, bias):
            self.assertEqual(out_dtype, "bf16")
            self.assertIsNone(bias)
            return _ReferenceMatrix([
                [
                    sum(a * b for a, b in zip(row, channel)) * scale * channel_scale
                    for channel, channel_scale in zip(zip(*w_t.rows), w_scale.rows[0])
                ]
                for row, (scale,) in zip(x.rows, x_scale.rows)
            ])

        self.ops.scaled_fp8_quant.side_effect = quantize
        self.ops.cutlass_scaled_mm = scaled_mm
        self.target_head.weight = _ReferenceMatrix([[448, 128], [112, -56], [0, 0]])
        with mock.patch.dict(os.environ, {_FP8_FLAG: "1"}):
            self.draft.process_weights_after_loading()
            self.draft.lm_head = self.target_head
        method = self.draft.lm_head.quant_method
        self.assertEqual(method.w_scale_t.rows, [[1, 0.25, 1 / (448 * 512)]])
        self.assertEqual(method.w_fp8_t.rows, [(448, 448, 0), (128, -224, 0)])
        logits = method.apply(self.draft.lm_head, _ReferenceMatrix([[224, 65], [0, 0]]))
        self.assertEqual(logits.rows, [[108544, 21504, 0], [0, 0, 0]])


class _ReferenceMatrix:
    """Tiny 2-D CPU matrix for the custom-op reference backend."""

    dtype = "bf16"
    is_cuda = True

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def contiguous(self):
        return self

    def t(self):
        return _ReferenceMatrix(list(zip(*self.rows)))

    def reshape(self, rows, columns):
        flat = [value for row in self.rows for value in row]
        columns = len(flat) // rows if columns == -1 else columns
        return _ReferenceMatrix([flat[i:i + columns] for i in range(0, len(flat), columns)])


class TestDSparkFP8HeadCuda(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is unavailable")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        try:
            from vllm import _custom_ops as ops
            from vllm.model_executor.layers import logits_processor
            from spark_ergo.vllm_plugin import dspark_exl3_model as model
        except ImportError:
            self.skipTest("vLLM is unavailable")
        major, minor = torch.cuda.get_device_capability()
        if not ops.cutlass_scaled_mm_supports_fp8(major * 10 + minor):
            self.skipTest("CUTLASS FP8 GEMM is unavailable on this device")

        self.torch = torch
        generator = torch.Generator(device="cuda").manual_seed(7)
        self.hidden = torch.randn(7, 64, generator=generator, dtype=torch.bfloat16, device="cuda")
        self.weight = torch.randn(32, 64, generator=generator, dtype=torch.bfloat16, device="cuda")
        self.weight[-1].zero_()

        draft = self.draft = model.ErgoDSparkExl3ForCausalLM.__new__(model.ErgoDSparkExl3ForCausalLM)
        torch.nn.Module.__init__(draft)
        draft.config = types.SimpleNamespace(draft_vocab_size=63)
        draft.target_vocab_size = 63
        draft.has_own_lm_head = False
        target_head = self.target_head = model.ParallelLMHead.__new__(model.ParallelLMHead)
        torch.nn.Module.__init__(target_head)
        target_head.weight = torch.nn.Parameter(self.weight.clone(), requires_grad=False)
        target_head.tp_size = 2
        target_head.quant_method = types.SimpleNamespace(
            apply=lambda head, x, bias: torch.nn.functional.linear(x, head.weight, bias),
        )
        cfg = types.SimpleNamespace(model_config=types.SimpleNamespace(head_dtype=torch.bfloat16))
        with mock.patch.object(logits_processor, "get_current_vllm_config", return_value=cfg):
            draft.logits_processor = logits_processor.LogitsProcessor(63, scale=0.75)
        # Exercise the real logits processor around a synthetic second rank.
        # Its CUDA operations are captured along with the projection.
        draft.logits_processor._gather_logits = lambda local: torch.cat((local, -local), dim=-1)
        with (
            mock.patch.dict(os.environ, {_FP8_FLAG: "1"}),
            mock.patch.object(model.Qwen3DSparkForCausalLM, "process_weights_after_loading"),
        ):
            draft.process_weights_after_loading()
        draft.lm_head = target_head

    def _cpu_quantize(self, x):
        torch = self.torch
        x = x.float().cpu()
        scale = (x.abs().amax(dim=-1, keepdim=True) / 448).clamp_min(1 / (448 * 512))
        return (x / scale).to(torch.float8_e4m3fn), scale

    def test_cutlass_and_logit_layout_match_cpu_reference(self) -> None:
        torch = self.torch
        method = self.draft.lm_head.quant_method
        q_w, w_scale = self._cpu_quantize(self.weight)
        q_x, x_scale = self._cpu_quantize(self.hidden)
        self.assertEqual(method.w_fp8_t.dtype, torch.float8_e4m3fn)
        self.assertEqual(method.w_fp8_t.stride(), (1, 64))
        torch.testing.assert_close(method.w_fp8_t.t().float().cpu(), q_w.float(), rtol=0, atol=0)
        torch.testing.assert_close(method.w_scale_t.cpu(), w_scale.t())
        raw = ((q_x.float() * x_scale) @ (q_w.float() * w_scale).t()).to(torch.bfloat16)
        local = self.draft.compute_draft_logits_local(self.hidden)
        full = self.draft.compute_draft_logits(self.hidden)
        self.assertEqual(full.dtype, torch.bfloat16)
        self.assertEqual(full.shape, (7, 63))
        torch.testing.assert_close(local.cpu(), raw * 0.75, rtol=0.01, atol=0.01)
        torch.testing.assert_close(full, torch.cat((local, -local), dim=-1)[..., :63], rtol=0, atol=0)
        target_logits = self.target_head.quant_method.apply(self.target_head, self.hidden, bias=None)
        torch.testing.assert_close(self.target_head.weight, self.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            target_logits, torch.nn.functional.linear(self.hidden, self.weight), rtol=0, atol=0,
        )

    def test_graph_replay_matches_eager_on_new_input(self) -> None:
        torch = self.torch
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            self.draft.compute_draft_logits(self.hidden)
        torch.cuda.current_stream().wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self.draft.compute_draft_logits(self.hidden)
        graph.replay()
        first = captured.clone()
        self.hidden.neg_()
        expected = self.draft.compute_draft_logits(self.hidden)
        graph.replay()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        self.assertFalse(torch.equal(captured, first))
