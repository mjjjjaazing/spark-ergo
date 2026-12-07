"""Unit tests for `ergoq-1` EXL3 Hadamard-aligned TP4 slicing, key parsing, and config resolution."""

from __future__ import annotations

import os
from tempfile import TemporaryFile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin.ergoq_loader import (
    column_parallel_slice,
    d2t_to_offsets,
    extract_layer_index,
    parse_ergoq_checkpoint_key,
    parse_ergoq_quant_config,
    qkv_parallel_slices,
    resolve_bits_for_prefix,
    resolve_dspark_exl3_bits,
    resolve_moe_bits_for_prefix,
    row_parallel_slice,
)
from spark_ergo.vllm_plugin.kernels import bits_from_trellis_shape


class TestErgoqLoader(unittest.TestCase):
    def test_exl3_capture_avoids_cold_autotune_and_reuses_warm_shapes(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        class CaptureInput(torch.Tensor):
            @property
            def is_cuda(self):
                return True

            def get_device(self):
                return 0

        class Projection:
            g_get_num_sms = staticmethod(lambda _device: 48)
            exl3_gemm_num_kernel_shapes = staticmethod(lambda: 7)
            exl3_gemm_shape_compat = staticmethod(lambda *_shape: True)

            def __init__(self):
                self.launches = []

            def exl3_gemm(self, _x, _weights, out, _suh, _scratch, _svh, mode, _mcg, _mul1, sms):
                self.launches.append((mode, sms))
                out.fill_(1)

        ext = Projection()
        trellis = torch.empty((8, 8, 80), dtype=torch.int16)
        scales = torch.ones(128, dtype=torch.float16)
        with patch.object(kernels, "get_exl3_ext", return_value=ext), \
             patch.object(kernels, "_WARM_GEMM_SHAPES", set()), \
             patch.dict(os.environ, {"SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS": "64"}), \
             patch.object(torch.cuda, "is_current_stream_capturing") as capturing:
            for rows, in_graph in ((9, True), (9, False), (9, True), (36, True), (80, False)):
                capturing.return_value = in_graph
                x = torch.zeros((rows, 128), dtype=torch.float16).as_subclass(CaptureInput)
                out = kernels.exl3_linear_forward(x, trellis, scales, scales)
                torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
            with patch.dict(os.environ, {"SPARK_ERGO_EXL3_MAX_AUTOTUNE_ROWS": "0"}):
                kernels.exl3_linear_forward(x, trellis, scales, scales)
        self.assertEqual(ext.launches, [(-1, 48), (-1, 0), (-1, 0), (6, 0), (6, 0), (-1, 0)])

    def test_dspark_fc_loads_tp4_shards_with_replicated_output_scale(self) -> None:
        try:
            import torch
            from spark_ergo.vllm_plugin import dspark_exl3_model as dspark
        except ImportError:
            self.skipTest("torch and vLLM are required")
        from spark_ergo.vllm_plugin import kernels

        class ScalarProjection:
            def exl3_gemm(self, inputs, trellis, output, suh, _scratch, svh, *_options):
                # Each output tile uses its own weight so swapped shards fail.
                packed_weights = trellis[0, :, 0].float().repeat_interleave(16)
                projected = (inputs.float() * suh.float()).sum(dim=-1, keepdim=True)
                output.copy_(projected * packed_weights * svh.float())

        suh = torch.linspace(-2, 2, 128, dtype=torch.float16)
        svh = torch.linspace(1, 7, 512, dtype=torch.float16)
        trellis = torch.arange(8 * 32 * 96, dtype=torch.int16).reshape(8, 32, 96) % 17
        state = [("fc.trellis", trellis), ("fc.svh", svh), ("fc.suh", suh)]
        inputs = torch.linspace(-1, 1, 128, dtype=torch.bfloat16).reshape(1, 128)

        def project(packed, in_scale, out_scale, output_scale):
            return kernels.exl3_linear_forward(
                inputs, packed, in_scale, out_scale,
                dynamic_fp16_scale=True, fp16_input_limit=1.0, output_scale=output_scale,
            )

        outputs = []
        with patch.object(kernels, "get_exl3_ext", return_value=ScalarProjection()):
            expected = project(trellis, (suh.float() / 2).half(), (svh.float() / 7).half(), 14.0)
            for rank in range(4):
                model = dspark.ErgoDSparkExl3ForCausalLM.__new__(dspark.ErgoDSparkExl3ForCausalLM)
                torch.nn.Module.__init__(model)
                model._is_dspark_exl3 = True
                model.model = torch.nn.Module()
                fc = model.model.fc = torch.nn.Module()
                fc.input_size, fc.output_size = 128, 512
                fc.trellis = torch.nn.Parameter(torch.empty((8, 8, 96), dtype=torch.int16), False)
                fc.suh = torch.nn.Parameter(torch.empty(128, dtype=torch.float16), False)
                fc.svh = torch.nn.Parameter(torch.empty(128, dtype=torch.float16), False)
                with patch.object(dspark, "get_tensor_model_parallel_rank", return_value=rank), \
                     patch.object(dspark, "get_tensor_model_parallel_world_size", return_value=4):
                    loaded = model.load_weights(state)

                self.assertEqual(loaded, {"model.fc.trellis", "model.fc.suh", "model.fc.svh"})
                self.assertEqual(fc.exl3_output_scale, 14.0)
                outputs.append(project(fc.trellis, fc.suh, fc.svh, fc.exl3_output_scale))

        torch.testing.assert_close(torch.cat(outputs, dim=-1), expected, rtol=0, atol=0)

    def test_exl3_input_limit_avoids_fp16_output_overflow(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        class HalfPrecisionProjection:
            def exl3_gemm(self, inputs, _trellis, output, *_options):
                projected = inputs[:, :1].float() * 8192
                output.copy_(projected.expand_as(output))

        inputs = torch.full((1, 16), 16.0, dtype=torch.bfloat16)
        trellis = torch.empty((1, 1, 16), dtype=torch.int16)
        scale_vector = torch.ones(16, dtype=torch.float16)
        with patch.object(kernels, "get_exl3_ext", return_value=HalfPrecisionProjection()):
            result = kernels.exl3_linear_forward(
                inputs, trellis, scale_vector, scale_vector,
                dynamic_fp16_scale=True, fp16_input_limit=1.0,
            )

        torch.testing.assert_close(result, torch.full_like(inputs, 131072.0), rtol=0, atol=0)

    def test_bits_from_trellis_shape(self) -> None:
        self.assertEqual(bits_from_trellis_shape((512, 512, 96)), 6)
        self.assertEqual(bits_from_trellis_shape((256, 512, 48)), 3)
        self.assertEqual(bits_from_trellis_shape((512, 256, 32)), 2)

    def test_wqkv_tp4_hadamard_aligned_slices(self) -> None:
        # Ergo: hidden=8192, 64Q, 8KV, head_dim=128 -> Q=8192, K=1024, V=1024 (total 10240)
        for rank in range(4):
            q, k, v = qkv_parallel_slices(8192, 64, 8, 128, tp_rank=rank, tp_size=4)
            self.assertEqual(q.out_end - q.out_start, 2048)
            self.assertEqual(k.out_end - k.out_start, 256)
            self.assertEqual(v.out_end - v.out_start, 256)
            self.assertEqual(q.out_tile_end - q.out_tile_start, 128)
            self.assertEqual(k.out_tile_end - k.out_tile_start, 16)
            self.assertEqual(v.out_tile_end - v.out_tile_start, 16)
        # Rank 3 V ends exactly at 10240 (tile 640)
        _, _, v3 = qkv_parallel_slices(8192, 64, 8, 128, tp_rank=3, tp_size=4)
        self.assertEqual(v3.out_end, 10240)
        self.assertEqual(v3.out_tile_end, 640)

    def test_row_and_column_parallel_slices_on_ergo_shapes(self) -> None:
        # shared_up_proj: 8192 -> 8192 (column parallel)
        col = column_parallel_slice(8192, 8192, tp_rank=2, tp_size=4)
        self.assertEqual((col.out_start, col.out_end), (4096, 6144))
        self.assertEqual((col.out_tile_start, col.out_tile_end), (256, 384))

        # wo / shared_down_proj: 8192 -> 8192 (row parallel)
        row = row_parallel_slice(8192, 8192, tp_rank=1, tp_size=4)
        self.assertEqual((row.in_start, row.in_end), (2048, 4096))
        self.assertEqual((row.in_tile_start, row.in_tile_end), (128, 256))

        # lm_head: 8192 -> 262144 (column parallel, 65536/rank)
        head = column_parallel_slice(8192, 262144, tp_rank=3, tp_size=4)
        self.assertEqual((head.out_start, head.out_end), (196608, 262144))

    def test_parse_ergoq_quant_config_and_width_resolution(self) -> None:
        parsed = parse_ergoq_quant_config(
            {
                "quant_method": "exl3",
                "codebook": "mul1",
                "layout": "ergoq-1",
                "bits_per_weight": 3.0808,
                "head_bits": 6,
                "widths": {
                    "head": 6,
                    "dense": [6, 6, 6, 6, 6, 6, 6, 5, 5],
                    "expert_up": [3, 2, 2, 2, 2, 2, 2, 2, 2],
                    "expert_down": [3, 3, 3, 3, 3, 3, 3, 3, 3],
                },
            }
        )
        self.assertTrue(parsed["mul1"])
        self.assertFalse(parsed["mcg"])
        self.assertEqual(parsed["head_bits"], 6)

        self.assertEqual(extract_layer_index("model.layers.7.attention.wqkv"), 7)
        self.assertIsNone(extract_layer_index("lm_head"))
        self.assertEqual(resolve_bits_for_prefix(parsed, "lm_head"), 6)
        self.assertEqual(resolve_bits_for_prefix(parsed, "model.layers.0.attention.wqkv"), 6)
        self.assertEqual(resolve_bits_for_prefix(parsed, "model.layers.7.feed_forward.shared_up_proj"), 5)
        self.assertEqual(resolve_moe_bits_for_prefix(parsed, "model.layers.1.feed_forward.experts"), (2, 3))

    def test_parse_ergoq_checkpoint_key_all_variants(self) -> None:
        k_head = parse_ergoq_checkpoint_key("output.trellis")
        self.assertEqual(k_head.kind, "exl3_lm_head")
        self.assertEqual(k_head.field, "trellis")

        k_head_m = parse_ergoq_checkpoint_key("output.mul1")
        self.assertEqual(k_head_m.kind, "exl3_meta_mul1")

        k_qkv = parse_ergoq_checkpoint_key("layers.12.attention.wqkv.svh")
        self.assertEqual(k_qkv.kind, "exl3_linear")
        self.assertEqual(k_qkv.module_prefix, "model.layers.12.attention.wqkv")
        self.assertEqual(k_qkv.field, "svh")

        k_shared = parse_ergoq_checkpoint_key("layers.5.feed_forward.shared_down_proj.trellis")
        self.assertEqual(k_shared.kind, "exl3_linear")
        self.assertEqual(k_shared.module_prefix, "model.layers.5.feed_forward.shared_down_proj")

        k_exp = parse_ergoq_checkpoint_key("layers.1.feed_forward.up_proj.42.trellis")
        self.assertEqual(k_exp.kind, "exl3_expert")
        self.assertEqual(k_exp.layer_id, 1)
        self.assertEqual(k_exp.proj, "up_proj")
        self.assertEqual(k_exp.expert_id, 42)
        self.assertEqual(k_exp.field, "trellis")

        k_exp_m = parse_ergoq_checkpoint_key("layers.1.feed_forward.down_proj.42.mul1")
        self.assertEqual(k_exp_m.kind, "exl3_meta_mul1")

        for unq in (
            "tok_embeddings.weight",
            "norm.weight",
            "layers.1.feed_forward.gate_kernel",
            "layers.1.feed_forward.router_bias",
            "layers.1.feed_forward.expert_output_norm.scale",
            "layers.1.feed_forward.shared_expert_output_norm.scale",
            "layers.0.attention.q_norm.weight",
        ):
            self.assertEqual(parse_ergoq_checkpoint_key(unq).kind, "unquantized")

    def test_mia_routed_expert_key_and_bits(self) -> None:
        parsed = parse_ergoq_quant_config({
            "quant_method": "exl3",
            "codebook": "mcg",
            "expert_bpw": 2.5,
            "bits_per_projection": {"up_proj": 2, "down_proj": 3},
            "head_bits": 16,
            "quantized_scope": "routed_experts_only",
        })
        self.assertEqual(parsed["quantized_scope"], "routed_experts_only")
        self.assertEqual(parsed["expert_bpw"], 2.5)
        self.assertTrue(parsed["mcg"])
        self.assertFalse(parsed["mul1"])
        self.assertEqual(resolve_moe_bits_for_prefix(parsed, "model.layers.63.feed_forward"), (2, 3))

        for field in ("trellis", "suh", "svh", "mcg", "mul1"):
            with self.subTest(field=field):
                name = f"model.layers.63.mlp.experts.255.down_proj.{field}"
                key = parse_ergoq_checkpoint_key(name)
                self.assertEqual((key.layer_id, key.expert_id, key.proj, key.field), (63, 255, "down_proj", field))
                expected = f"exl3_meta_{field}" if field in ("mcg", "mul1") else "exl3_expert"
                self.assertEqual(key.kind, expected)

    def test_mia_vocab_stream_matches_native_slicing_and_padding(self) -> None:
        try:
            import torch
            from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
            from spark_ergo.vllm_plugin.ergo_exl3_model import ErgoExl3ForCausalLM
        except ImportError:
            self.skipTest("torch and vLLM are required")

        for dtype, safetensors_dtype in ((torch.float32, "F32"), (torch.bfloat16, "BF16")):
            with self.subTest(dtype=dtype):
                source = (torch.arange(56).reshape(7, 8).float() / 81).to(dtype)
                module = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
                torch.nn.Module.__init__(module)
                module.org_vocab_size = source.shape[0]
                module.shard_indices = SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=7)
                module.weight = torch.nn.Parameter(torch.full((4, 8), -1, dtype=dtype), requires_grad=False)
                module.weight.output_dim = 0
                module.weight_loader(module.weight, source)
                expected = module.weight.detach().clone()
                module.weight.data.fill_(-1)
                with TemporaryFile() as f:
                    f.write(b"header")
                    f.write(memoryview(source.view(torch.uint8).numpy()))
                    f.flush()
                    ErgoExl3ForCausalLM._stream_vocab_weight(
                        module, f.fileno(), 6,
                        {"shape": list(source.shape), "dtype": safetensors_dtype},
                        bytearray(source.numel() * source.element_size()),
                    )
                self.assertTrue(torch.equal(module.weight, expected))

    def test_direct_load_format_supports_the_draft_weight_iterator(self) -> None:
        try:
            from vllm.config import LoadConfig
            from vllm.model_executor.model_loader import get_model_loader
        except ImportError:
            self.skipTest("vLLM is required")
        from spark_ergo.vllm_plugin import register

        register()
        config = LoadConfig(load_format="direct")
        loader = get_model_loader(config)
        self.assertEqual(config.load_format, "direct")
        self.assertEqual(loader.load_config.load_format, "auto")

    def test_dspark_exl3_bits_and_d2t_offset_conversion(self) -> None:
        cfg = {"qkv": 4, "o": 4, "gate": 4, "up": 4, "down": 4, "fc": 6, "head": 4}
        self.assertEqual(resolve_dspark_exl3_bits(cfg, "model.layers.0.self_attn.qkv_proj"), 4)
        self.assertEqual(resolve_dspark_exl3_bits(cfg, "model.layers.3.mlp.down_proj"), 4)
        self.assertEqual(resolve_dspark_exl3_bits(cfg, "model.fc"), 6)
        self.assertEqual(resolve_dspark_exl3_bits(cfg, "lm_head"), 4)
        self.assertIsNone(resolve_dspark_exl3_bits(cfg, "model.markov_head.markov_w2"))
        self.assertIsNone(resolve_dspark_exl3_bits(cfg, "model.confidence_head.proj"))

        # Absolute target IDs -> EAGLE3/vLLM offsets so i + offset[i] == target_id
        abs_d2t = [0, 1, 2, 10, 42, 261924]
        offsets = d2t_to_offsets(abs_d2t)
        self.assertEqual([i + o for i, o in enumerate(offsets)], abs_d2t)
        # Already-offset arrays (non-strictly-increasing) stay unchanged
        already = [0, 0, 0, 7, 38]
        self.assertEqual(d2t_to_offsets(already), already)


if __name__ == "__main__":
    unittest.main()
