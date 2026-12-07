"""Unit tests for TP4 EXL3 MoE sharding and combine numerics."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin.ergoq_loader import (
    column_parallel_slice,
    row_parallel_slice,
    slice_tensor_for_spec,
)


class TestTpMoeSlicing(unittest.TestCase):
    def test_prefill_mixedk_tiers_rescale_and_restore_routes(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        rows, hidden, inter, concurrency = 128, 16, 32, 3
        x = torch.arange(1, rows + 1, dtype=torch.bfloat16).unsqueeze(1).expand(rows, hidden)
        routes = torch.full((rows, 2), -1, dtype=torch.long)
        routes[:65, 0] = 4
        routes[65:97, 0] = 2
        routes[97:113, 0] = 0
        routes[:33, 1] = 3
        routes[33:50, 1] = 1
        ptrs = (torch.zeros(6, dtype=torch.long),) * 3
        bits = (torch.full((6,), 6, dtype=torch.int32),) * 2
        inv_s2 = torch.tensor([1, 4, 16, 64, 256, 1], dtype=torch.float32)

        class FakeExt:
            def __init__(self):
                self.calls = []

            def exl3_moe_max_concurrency(self, device):
                return concurrency

            def exl3_moe_mixedk(self, inputs, _out, count, sorted_tokens, _weights, *args):
                num_active, scratch, offsets, lo, hi, tile, _max_bits = args[-7:]
                if not self.calls:
                    scratch.fill_(float("nan"))
                self.calls.append((lo, hi, tile, num_active))
                self.workspace = args[:4]
                self.activation = args[4]
                self.counts = count.tolist()
                for expert, slots in enumerate(self.counts[:-1]):
                    if lo <= slots <= hi:
                        start = int(offsets[expert])
                        indices = sorted_tokens[start:start + slots]
                        scratch[start:start + slots].copy_(inputs.index_select(0, indices).float())

        env = {"SPARK_ERGO_TP_MOE_PREFILL_MTILE": "1"}
        ext = FakeExt()
        with (
            patch.dict(os.environ, env),
            patch.object(kernels, "_TP_MOE_WORKSPACE", SimpleNamespace()),
            patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)),
        ):
            result = kernels._exl3_ergo_tp_moe_mixedk(
                ext, x, routes, ptrs, ptrs, bits, inter, 3, True, False, False, inv_s2,
            )
        self.assertEqual(ext.calls, [(33, 65, 64, 2), (17, 32, 32, 2), (1, 16, 16, 1)])
        self.assertEqual(ext.counts, [16, 17, 32, 33, 65, 0, 93])
        self.assertEqual(ext.activation, 2)
        self.assertEqual([buffer.shape for buffer in ext.workspace], [
            (concurrency, 65, hidden), (concurrency, 65, hidden),
            (concurrency, 65, inter), (concurrency, 65, inter),
        ])
        self.assertEqual(len({buffer.data_ptr() for buffer in ext.workspace}), 4)
        self.assertTrue(all(buffer.dtype == torch.float16 for buffer in ext.workspace))
        expected = x[:, None, :].float() * inv_s2[routes.clamp_min(0)].unsqueeze(-1)
        expected = expected.masked_fill((routes < 0).unsqueeze(-1), 0).to(x.dtype)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_prefill_mixedk_workspace_has_a_tile_floor(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        x = torch.zeros(80, 16, dtype=torch.bfloat16)
        ptrs = (torch.zeros(1, dtype=torch.long),) * 3
        bits = (torch.full((1,), 6, dtype=torch.int32),) * 2

        class FakeExt:
            def __init__(self):
                self.calls = []

            def exl3_moe_max_concurrency(self, device):
                return 1

            def exl3_moe_mixedk(self, *_args):
                num_active, scratch, _offsets, lo, hi, tile, _max_bits = _args[-7:]
                self.calls.append((lo, hi, tile, num_active, _args[5].shape[1]))
                scratch.fill_(1)

        cases = [
            (1, "1", [(1, 16, 16, 1, 16)]),
            (17, "1", [(17, 32, 32, 1, 32)]),
            (33, "1", [(33, 33, 64, 1, 64)]),
            (33, "0", [(1, 33, 16, 1, 33)]),
            (0, "1", []),
        ]
        for count, wide_tiles, expected_calls in cases:
            with self.subTest(count=count, wide_tiles=wide_tiles):
                routes = torch.full((len(x), 1), -1, dtype=torch.long)
                routes[:count] = 0
                ext = FakeExt()
                env = {"SPARK_ERGO_TP_MOE_PREFILL_MTILE": wide_tiles}
                with (
                    patch.dict(os.environ, env),
                    patch.object(kernels, "_TP_MOE_WORKSPACE", SimpleNamespace()),
                    patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)),
                ):
                    result = kernels._exl3_ergo_tp_moe_mixedk(
                        ext, x, routes, ptrs, ptrs, bits, 16, 3, True, False, False,
                    )
                self.assertEqual(ext.calls, expected_calls)
                expected = (routes == 0).unsqueeze(-1).expand_as(result).to(result.dtype)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_mixedk_capture_and_small_eager_dispatch_never_read_back_counts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        class FakeExt:
            def __init__(self):
                self.calls = []

            def exl3_moe_max_concurrency(self, device):
                return 1

            def exl3_moe_mixedk(self, *_args):
                num_active, scratch, _offsets, lo, hi, tile, _max_bits = _args[-7:]
                self.calls.append((lo, hi, tile, num_active, _args[5].shape[1]))
                scratch.fill_(2)

        ptrs = (torch.zeros(1, dtype=torch.long),) * 3
        bits = (torch.full((1,), 6, dtype=torch.int32),) * 2
        cases = [(80, True, True), (16, False, True), (80, False, False)]
        for rows, capturing, mul1 in cases:
            with self.subTest(rows=rows, capturing=capturing, mul1=mul1):
                x = torch.zeros(rows, 16, dtype=torch.bfloat16)
                routes = torch.zeros((rows, 1), dtype=torch.long)
                ext = FakeExt()
                with (
                    patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_PREFILL_MTILE": "1"}),
                    patch.object(kernels, "_TP_MOE_WORKSPACE", SimpleNamespace()),
                    patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=1)),
                    patch.object(torch.Tensor, "tolist", side_effect=AssertionError("unexpected host read")),
                    patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host read")),
                    patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected host read")),
                ):
                    result = kernels._exl3_ergo_tp_moe_mixedk(
                        ext, x, routes, ptrs, ptrs, bits, 16, 3, mul1, not mul1, capturing,
                    )
                self.assertEqual(ext.calls, [(1, rows, 16, -1, rows)])
                torch.testing.assert_close(result, torch.full_like(result, 2), rtol=0, atol=0)

    def test_mixedk_dispatch_scatter_and_padding_are_graph_safe(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for mixedk dispatch")
        from spark_ergo.vllm_plugin import kernels

        x = torch.tensor([[2.0], [3.0], [float("nan")]], device="cuda").expand(3, 16)
        routes = torch.tensor([[1, -1], [0, 1], [-1, -1]], device="cuda")
        trellis = torch.empty(2, 1, 1, 32, dtype=torch.int16, device="cuda")
        scale = torch.empty(2, 16, dtype=torch.half, device="cuda")
        ptrs = kernels.build_mgemm_ptr_tables(trellis, scale, scale)
        bits = kernels.build_mixedk_bit_tables(trellis, 2, 2)

        class FakeExt:
            calls = 0

            def exl3_moe_max_concurrency(self, device):
                return 1

            def exl3_moe_mixedk(self, hidden, _out, count, sorted_tokens, weights, *args):
                self.calls += 1
                scratch = args[-6]
                # Simulate one value per valid route in sorted order. The extension
                # never writes the padding bucket, so give it a poison value here.
                scratch.fill_(float("nan"))
                scratch[:3].copy_(hidden.index_select(0, sorted_tokens[:3]).float())
                self.count = count
                self.bits = args[6]

        ext = FakeExt()

        def partial():
            return kernels.exl3_ergo_tp_moe_partial(
                x, routes, trellis, scale, scale, trellis, scale, scale,
                up_ptrs=ptrs, down_ptrs=ptrs, mixedk_bits=bits,
            )

        with patch.object(kernels, "get_exl3_ext", return_value=ext), patch.dict(
            os.environ, {"SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS": "3",
                         "SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS": "3"},
        ):
            expected = torch.tensor([[2, 0], [3, 3], [0, 0]], device="cuda", dtype=x.dtype)
            expected = expected.unsqueeze(-1).expand(3, 2, 16)
            torch.testing.assert_close(partial(), expected, rtol=0, atol=0)
            self.assertEqual(ext.count.tolist(), [1, 2, 3])
            self.assertEqual(ext.bits.tolist(), [4, 4])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = partial()
            graph.replay()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            self.assertEqual(ext.calls, 2)

            grouped = expected.clone()
            grouped[0, 0].fill_(4)
            grouped[1].fill_(9)
            with patch.object(kernels, "exl3_linear_forward", side_effect=lambda a, *_, **kw: a):
                with patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_MGEMM_MAX_TOKENS": "0"}):
                    with patch.object(kernels, "get_exl3_ext", return_value=object()):
                        torch.testing.assert_close(partial(), grouped, rtol=0, atol=0)
                    with patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS": "4"}):
                        torch.testing.assert_close(partial(), grouped, rtol=0, atol=0)
            self.assertEqual(ext.calls, 2)

    def test_grouped_prefill_zeroes_padded_routes(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        inputs = torch.tensor([[2.0], [3.0], [float("nan")]])
        routes = torch.tensor([[1, -1], [0, 1], [-1, -1]])
        weights = [1.0, 2.0]

        def linear(x, trellis, *_pack, **_options):
            return x * trellis

        with patch.object(kernels, "exl3_linear_forward", side_effect=linear):
            partial = kernels.exl3_ergo_tp_moe_partial(
                inputs, routes, weights, weights, weights, weights, weights, weights
            )

        expected = torch.tensor([[[32.0], [0.0]], [[9.0], [72.0]], [[0.0], [0.0]]])
        torch.testing.assert_close(partial, expected, rtol=0, atol=0)

    def test_tp4_shard_writer_preserves_scalar_metadata(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from safetensors.torch import load_file

        from scripts.shard_ergo_tp4 import _write_safetensors

        mul1 = torch.tensor(12345, dtype=torch.int32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer-000.safetensors"
            _write_safetensors(path, [("expert.mul1", mul1)], None)
            self.assertTrue(torch.equal(load_file(path)["expert.mul1"], mul1))

    def test_mia_tp4_sharder_slices_experts_and_preserves_dense_files(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from safetensors.torch import load_file, save_file

        from scripts.shard_ergo_tp4 import main

        up = "model.layers.1.mlp.experts.3.up_proj"
        down = "model.layers.1.mlp.experts.3.down_proj"
        tensors = {
            f"{up}.trellis": torch.arange(8 * 32 * 32, dtype=torch.int16).view(8, 32, 32),
            f"{up}.svh": torch.arange(512, dtype=torch.float16),
            f"{down}.trellis": torch.arange(32 * 8 * 48, dtype=torch.int16).view(32, 8, 48),
            f"{down}.suh": torch.arange(512, dtype=torch.float16),
            f"{down}.mcg": torch.tensor(True),
        }
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            (src / "config.json").write_text(json.dumps({"hidden_size": 128, "moe_intermediate_size": 512}))
            (src / "tokenizer.json").write_text("{}")
            expert_file = "model-experts-01.safetensors"
            dense_file = "model-dense-00001-of-00011.safetensors"
            save_file(tensors, src / expert_file)
            save_file({"output.weight": torch.ones(8, 128, dtype=torch.bfloat16)}, src / dense_file)

            for rank in range(4):
                dst = Path(tmp) / f"rank-{rank}"
                args = ["shard_ergo_tp4.py", "--src", str(src), "--dst", str(dst), "--rank", str(rank)]
                with patch("sys.argv", args):
                    self.assertEqual(main(), 0)
                marker = json.loads((dst / "spark_ergo_tp_shard.json").read_text())
                self.assertEqual(marker["tp_rank"], rank)
                self.assertEqual(marker["moe_intermediate_size_local"], 128)
                self.assertEqual((dst / dense_file).read_bytes(), (src / dense_file).read_bytes())
                self.assertEqual((dst / "tokenizer.json").read_text(), "{}")

                actual = load_file(dst / expert_file)
                tiles = slice(rank * 8, (rank + 1) * 8)
                rows = slice(rank * 128, (rank + 1) * 128)
                self.assertTrue(torch.equal(actual[f"{up}.trellis"], tensors[f"{up}.trellis"][:, tiles]))
                self.assertTrue(torch.equal(actual[f"{up}.svh"], tensors[f"{up}.svh"][rows]))
                self.assertTrue(torch.equal(actual[f"{down}.trellis"], tensors[f"{down}.trellis"][tiles]))
                self.assertTrue(torch.equal(actual[f"{down}.suh"], tensors[f"{down}.suh"][rows]))
                self.assertTrue(torch.equal(actual[f"{down}.mcg"], tensors[f"{down}.mcg"]))

    def test_tp4_expert_up_down_slices_reassemble_exact(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        hidden, inter, k_up, k_down = 256, 512, 2, 3
        up_tr = torch.arange(16 * 32 * 16 * k_up, dtype=torch.int16).view(16, 32, 16 * k_up)
        up_suh = torch.linspace(-1.0, 1.0, hidden, dtype=torch.float16)
        up_svh = torch.linspace(-2.0, 2.0, inter, dtype=torch.float16)
        dn_tr = torch.arange(32 * 16 * 16 * k_down, dtype=torch.int16).view(32, 16, 16 * k_down)
        dn_suh = torch.linspace(-3.0, 3.0, inter, dtype=torch.float16)
        dn_svh = torch.linspace(-4.0, 4.0, hidden, dtype=torch.float16)

        up_tr_parts, up_svh_parts = [], []
        dn_tr_parts, dn_suh_parts = [], []
        for rank in range(4):
            up_spec = column_parallel_slice(hidden, inter, rank, 4)
            dn_spec = row_parallel_slice(inter, hidden, rank, 4)
            up_tr_parts.append(slice_tensor_for_spec(up_tr, "trellis", up_spec))
            self.assertTrue(torch.equal(slice_tensor_for_spec(up_suh, "suh", up_spec), up_suh))
            up_svh_parts.append(slice_tensor_for_spec(up_svh, "svh", up_spec))
            dn_tr_parts.append(slice_tensor_for_spec(dn_tr, "trellis", dn_spec))
            dn_suh_parts.append(slice_tensor_for_spec(dn_suh, "suh", dn_spec))
            self.assertTrue(torch.equal(slice_tensor_for_spec(dn_svh, "svh", dn_spec), dn_svh))

        self.assertTrue(torch.equal(torch.cat(up_tr_parts, dim=1), up_tr))
        self.assertTrue(torch.equal(torch.cat(up_svh_parts, dim=0), up_svh))
        self.assertTrue(torch.equal(torch.cat(dn_tr_parts, dim=0), dn_tr))
        self.assertTrue(torch.equal(torch.cat(dn_suh_parts, dim=0), dn_suh))

    def test_ergo_expert_rmsnorm_combine_matches_reference(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin.kernels import (
            _ergo_expert_rmsnorm_bf16,
            ergo_expert_rmsnorm_combine,
        )

        torch.manual_seed(7)
        t, k, h, e = 3, 4, 64, 16
        routed_full = torch.randn(t, k, h, dtype=torch.bfloat16)
        scales = torch.randn(e, h, dtype=torch.float32)
        topk_ids = torch.randint(0, e, (t, k), dtype=torch.int64)
        topk_weights = torch.rand(t, k, dtype=torch.float32)

        got = ergo_expert_rmsnorm_combine(
            routed_full, scales, topk_ids, topk_weights, eps=1e-12, out_dtype=torch.bfloat16
        )
        ref_normed = _ergo_expert_rmsnorm_bf16(routed_full.float(), scales[topk_ids], 1e-12)
        ref = (ref_normed * topk_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        self.assertTrue(torch.equal(got, ref))

    def test_triton_expert_rmsnorm_matches_reference_under_cuda_graph(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Triton graph capture")
        from spark_ergo.vllm_plugin.kernels import ergo_expert_rmsnorm_combine

        rng = torch.Generator(device="cuda").manual_seed(7)
        scales = torch.rand(256, 8192, device="cuda", generator=rng)
        for rows, top_k, hidden in ((1, 8, 8192), (5, 8, 8192), (6, 8, 8192),
                                    (20, 8, 8192), (48, 8, 8192), (1024, 8, 8192),
                                    (3, 5, 257)):
            with self.subTest(rows=rows, top_k=top_k, hidden=hidden):
                packed = torch.randn(
                    rows, top_k + 1, hidden, device="cuda", dtype=torch.bfloat16,
                    generator=rng,
                )
                routed = packed[:, 1:, :]
                ids = torch.randint(
                    -1, 256, (rows, top_k), device="cuda", dtype=torch.int32,
                    generator=rng,
                )
                weights = torch.rand(rows, top_k, device="cuda", generator=rng)

                def combine():
                    return ergo_expert_rmsnorm_combine(
                        routed, scales[:, :hidden], ids, weights, out_dtype=torch.bfloat16,
                    )

                with patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "1"}):
                    eager = combine()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = combine()
                    graph.replay()
                    self.assertTrue(torch.equal(eager, captured))

                routed[0, 0].zero_()
                routed[0, 1].fill_(1e-7)
                ids[0, 0] = 9
                weights[0].mul_(0.5)
                graph.replay()
                with patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "0"}):
                    reference = combine().float()
                error = (captured.float() - reference).norm() / reference.norm()
                self.assertLess(error.item(), 1e-3)

    def test_exl3_linear_output_scale_prevents_fp16_overflow(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin import kernels

        # Simulate a DSpark layer whose raw suh (~22) and svh (~36190) would overflow
        # FP16 output (>65504) unless unit-normalized with output_scale = s_in * s_out.
        suh_raw = torch.full((16,), 20.0, dtype=torch.float32)
        svh_raw = torch.full((16,), 36000.0, dtype=torch.float32)
        s_in = float(suh_raw.abs().max().item())
        s_out = float(svh_raw.abs().max().item())
        suh = (suh_raw / s_in).to(torch.float16)
        svh = (svh_raw / s_out).to(torch.float16)
        trellis = torch.zeros((1, 1, 64), dtype=torch.int16)
        x = torch.full((2, 16), 4.0, dtype=torch.bfloat16)

        class FakeExt:
            def exl3_gemm(self, a_half, _trellis, y, suh_t, _a_had, svh_t, *_rest):
                # Mock linear map y = (a_half * suh_t) * svh_t in FP16; must not overflow.
                val = (a_half * suh_t) * svh_t
                assert torch.isfinite(val).all(), "FP16 overflow inside mock exl3_gemm"
                y.copy_(val)

        with patch.object(kernels, "get_exl3_ext", return_value=FakeExt()):
            out = kernels.exl3_linear_forward(
                x,
                trellis,
                suh,
                svh,
                reconstruct_threshold=0,
                dynamic_fp16_scale=True,
                fp16_input_limit=1.0,
                output_scale=s_in * s_out,
            )

        expected = torch.full((2, 16), 4.0 * 20.0 * 36000.0, dtype=torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_prepare_safe_moe_up_svh_scales_only_outlier_experts(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        from spark_ergo.vllm_plugin.kernels import prepare_safe_moe_up_svh

        # Normal layer: all |up_svh| <= 8 and |up_svh|^2 * |down_suh| <= 16 -> zero-overhead no-op.
        normal_svh = torch.full((4, 32), 2.5, dtype=torch.float16)
        normal_dsuh = torch.full((4, 32), 0.15, dtype=torch.float16)
        safe_svh, inv_s2 = prepare_safe_moe_up_svh(normal_svh, normal_dsuh)
        self.assertIs(safe_svh, normal_svh)
        self.assertIsNone(inv_s2)

        # Layer 5 Expert 206 outlier shape: up_svh=-273.25, down_suh=0.1792 (pmax=13,380).
        up_svh = torch.full((4, 32), 1.5, dtype=torch.float16)
        down_suh = torch.full((4, 32), 0.10, dtype=torch.float16)
        up_svh[2, 5] = -273.25
        down_suh[2, 5] = 0.1792
        up_svh[3, 1] = 19.58
        down_suh[3, 1] = 0.1241

        safe_svh, inv_s2 = prepare_safe_moe_up_svh(up_svh, down_suh)
        self.assertIsNotNone(inv_s2)
        assert inv_s2 is not None
        self.assertEqual(inv_s2.dtype, torch.float32)
        # Normal experts untouched (shift=0 -> inv_s2=1.0), outliers downscaled by exact power of 2.
        self.assertEqual(inv_s2[0].item(), 1.0)
        self.assertEqual(inv_s2[1].item(), 1.0)
        self.assertEqual(inv_s2[2].item(), 4096.0)  # shift=6 -> s=1/64 -> inv_s2=64^2
        self.assertEqual(inv_s2[3].item(), 16.0)    # shift=2 -> s=1/4 -> inv_s2=4^2
        self.assertLessEqual(float(safe_svh.float().abs().max()), 8.0)
        self.assertLessEqual(
            float((safe_svh.float().abs().square() * down_suh.float().abs()).max()),
            16.0,
        )
        # Exact mathematical equivalence: ReLU(x * safe_svh)^2 * inv_s2 == ReLU(x * up_svh)^2.
        x = torch.full((4, 32), -2.5, dtype=torch.float32)
        ref = torch.relu(x * up_svh.float()).square()
        got = torch.relu(x * safe_svh.float()).square() * inv_s2.unsqueeze(-1)
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)

    def test_mixedk_and_coop_apply_up_inv_scale_sq(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for mixedk/coop dispatch")
        from spark_ergo.vllm_plugin import kernels

        x = torch.ones((6, 8192), device="cuda", dtype=torch.bfloat16)
        routes = torch.zeros((6, 8), device="cuda", dtype=torch.int64)
        routes[:, 0] = 1
        trellis = torch.empty(2, 512, 64, 32, dtype=torch.int16, device="cuda")
        up_suh = torch.ones(2, 8192, dtype=torch.half, device="cuda")
        up_svh = torch.ones(2, 1024, dtype=torch.half, device="cuda")
        down_trellis = torch.empty(2, 64, 512, 32, dtype=torch.int16, device="cuda")
        down_suh = torch.ones(2, 1024, dtype=torch.half, device="cuda")
        down_svh = torch.ones(2, 8192, dtype=torch.half, device="cuda")
        up_ptrs = kernels.build_mgemm_ptr_tables(trellis, up_suh, up_svh)
        down_ptrs = kernels.build_mgemm_ptr_tables(down_trellis, down_suh, down_svh)
        bits = kernels.build_mixedk_bit_tables(trellis, 2, 2)
        inv_s2 = torch.tensor([1.0, 16.0], device="cuda", dtype=torch.float32)

        class FakeExt:
            def __init__(self):
                self.coop_modes = []

            def exl3_moe_max_concurrency(self, device):
                return 1

            def exl3_moe_mixedk(self, *_args):
                scratch = _args[-6]
                scratch.fill_(2.0)

            def exl3_moe_coop(self, *_args):
                # Signature: (..., k_up, k_up, k_down, mcg, mul1, act, ..., out, None, None)
                mcg_flag, mul1_flag = _args[21], _args[22]
                out = _args[-3]
                self.coop_modes.append((bool(mcg_flag), bool(mul1_flag)))
                out.fill_(2.0)

        fake_ext = FakeExt()
        with patch.object(kernels, "get_exl3_ext", return_value=fake_ext):
            with patch.dict(
                os.environ,
                {"SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS": "6", "SPARK_ERGO_TP_MOE_FUSED_MAX_TOKENS": "6"},
            ):
                mk_out = kernels.exl3_ergo_tp_moe_partial(
                    x, routes, trellis, up_suh, up_svh, down_trellis, down_suh, down_svh,
                    up_ptrs=up_ptrs, down_ptrs=down_ptrs, mixedk_bits=bits, up_inv_scale_sq=inv_s2,
                )
            with patch.dict(
                os.environ,
                {"SPARK_ERGO_TP_MOE_FUSED_MIN_TOKENS": "99", "SPARK_ERGO_TP_MOE_COOP": "1"},
            ):
                coop_out = kernels.exl3_ergo_tp_moe_partial(
                    x, routes, trellis, up_suh, up_svh, down_trellis, down_suh, down_svh,
                    up_ptrs=up_ptrs, down_ptrs=down_ptrs, mixedk_bits=bits, up_inv_scale_sq=inv_s2,
                )
                coop_mcg_out = kernels.exl3_ergo_tp_moe_partial(
                    x, routes, trellis, up_suh, up_svh, down_trellis, down_suh, down_svh,
                    mul1=False, mcg=True,
                    up_ptrs=up_ptrs, down_ptrs=down_ptrs, mixedk_bits=bits, up_inv_scale_sq=inv_s2,
                )
        self.assertEqual(fake_ext.coop_modes, [(False, True), (True, False)])
        for out in (mk_out, coop_out, coop_mcg_out):
            self.assertEqual(float(out[:, 0, :].min()), 32.0)
            self.assertEqual(float(out[:, 1:, :].max()), 2.0)

    def test_prefill_row_reduce_scatter_matches_all_reduce_and_residual_norm(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Ergo router and Triton expert norm")
        try:
            from spark_ergo.vllm_plugin import ergo_exl3_model as em
        except ImportError:
            self.skipTest("vllm not installed locally")

        device = torch.device("cuda")
        torch.manual_seed(17)
        tp_size, hidden, top_k, num_experts, eps = 4, 32, 4, 16, 1e-12
        gate_kernel = (torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.2).to(device)
        router_bias = (torch.randn(num_experts, dtype=torch.float32) * 0.1).to(device)
        expert_scale = torch.randn(num_experts, hidden, dtype=torch.float32).to(device)
        shared_scale = torch.randn(hidden, dtype=torch.float32).to(device)

        def make_layer():
            layer = em.ErgoExl3TPMoEFeedForward.__new__(em.ErgoExl3TPMoEFeedForward)
            torch.nn.Module.__init__(layer)
            layer.eps = eps
            layer.top_k = top_k
            layer.routed_scaling_factor = 2.8284271247461903
            layer.mul1 = True
            layer.mcg = False
            layer.gate_kernel = torch.nn.Parameter(gate_kernel, requires_grad=False)
            layer.router_bias = torch.nn.Parameter(router_bias, requires_grad=False)
            layer.expert_output_norm_scale = torch.nn.Parameter(expert_scale, requires_grad=False)
            layer.shared_expert_output_norm = SimpleNamespace(scale=shared_scale)
            layer.up_trellis = layer.up_suh = layer.up_svh = None
            layer.down_trellis = layer.down_suh = layer.down_svh = None
            layer._exl3_up_ptrs = (None, None, None)
            layer._exl3_down_ptrs = (None, None, None)
            layer._exl3_mixedk_bits = None
            layer._exl3_up_inv_scale_sq = None
            layer._ensure_ptr_tables = lambda: None
            return layer

        for num_tokens, chunk_tokens, expect_rs in ((64, 256, True), (67, 256, True), (135, 64, True), (6, 256, False)):
            with self.subTest(num_tokens=num_tokens, chunk_tokens=chunk_tokens):
                x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
                # Distinct per-rank partials so all 4 TP shards contribute non-trivially.
                rank_shared = [torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device) for _ in range(tp_size)]
                rank_routed = [torch.randn(num_tokens, top_k, hidden, dtype=torch.bfloat16, device=device) for _ in range(tp_size)]
                sum_shared = sum(p.float() for p in rank_shared).to(torch.bfloat16)
                sum_routed = sum(p.float() for p in rank_routed).to(torch.bfloat16)

                # Reference: full AllReduce path + Ergo residual_norm shared merge.
                ref_layer = make_layer()
                offset = [0]

                def ref_shared(inp):
                    n = inp.shape[0]
                    return sum_shared[offset[0] : offset[0] + n]

                def ref_partial(*, x, **_kw):
                    n = x.shape[0]
                    out = sum_routed[offset[0] : offset[0] + n]
                    offset[0] += n
                    return out

                ref_layer._shared_expert = ref_shared
                with (
                    patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_PREFILL_RS": "0", "SPARK_ERGO_TP_MOE_CHUNK_TOKENS": str(chunk_tokens)}),
                    patch.object(em, "get_tensor_model_parallel_world_size", return_value=tp_size),
                    patch.object(em, "get_tensor_model_parallel_rank", return_value=0),
                    patch.object(em, "exl3_ergo_tp_moe_partial_op", side_effect=ref_partial),
                    patch.object(em, "tensor_model_parallel_all_reduce", side_effect=lambda t: t),
                ):
                    ref_r, ref_s = ref_layer.forward(x)
                self.assertIsNotNone(ref_s)
                assert ref_s is not None
                ref_combined = ref_layer._combine_shared_and_routed(ref_r, ref_s)

                # Candidate: simulate all 4 ranks running reduce_scatter(dim=0) + all_gather(dim=0).
                rs_calls = 0
                ag_calls = 0
                ar_calls = 0
                rank_outputs = []
                for rank in range(tp_size):
                    layer = make_layer()
                    cursor = [0]

                    def mk_shared(inp, r=rank, c=cursor):
                        n = inp.shape[0]
                        return rank_shared[r][c[0] : c[0] + n]

                    def mk_partial(*, x, r=rank, c=cursor, **_kw):
                        n = x.shape[0]
                        out = rank_routed[r][c[0] : c[0] + n]
                        c[0] += n
                        return out

                    def fake_rs(routes, dim=0, r=rank, c=cursor):
                        nonlocal rs_calls
                        self.assertEqual(dim, 0)
                        rs_calls += 1
                        n_pad = routes.shape[0]
                        chunk_n = n_pad // tp_size
                        chunk_end = c[0]
                        chunk_len = chunk_end - max(0, chunk_end - chunk_tokens) if chunk_end < num_tokens else (num_tokens % chunk_tokens or chunk_tokens)
                        s0 = chunk_end - chunk_len
                        full_sum = torch.cat([sum_shared[s0:chunk_end].unsqueeze(1), sum_routed[s0:chunk_end]], dim=1)
                        if full_sum.shape[0] < n_pad:
                            pad = torch.zeros((n_pad - full_sum.shape[0], full_sum.shape[1], full_sum.shape[2]), dtype=full_sum.dtype, device=device)
                            full_sum = torch.cat([full_sum, pad], dim=0)
                        return full_sum[r * chunk_n : (r + 1) * chunk_n]

                    def fake_ag(local_t, dim=0, r=rank):
                        nonlocal ag_calls
                        self.assertEqual(dim, 0)
                        ag_calls += 1
                        return local_t.repeat(tp_size, 1)

                    def fake_ar(t):
                        nonlocal ar_calls
                        ar_calls += 1
                        chunk_end = cursor[0]
                        chunk_len = t.shape[0]
                        s0 = chunk_end - chunk_len
                        return torch.cat([sum_shared[s0:chunk_end].unsqueeze(1), sum_routed[s0:chunk_end]], dim=1)

                    layer._shared_expert = mk_shared
                    with (
                        patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_PREFILL_RS": "1", "SPARK_ERGO_TP_MOE_PREFILL_RS_MIN_TOKENS": "64", "SPARK_ERGO_TP_MOE_CHUNK_TOKENS": str(chunk_tokens)}),
                        patch.object(em, "get_tensor_model_parallel_world_size", return_value=tp_size),
                        patch.object(em, "get_tensor_model_parallel_rank", return_value=rank),
                        patch.object(em, "exl3_ergo_tp_moe_partial_op", side_effect=mk_partial),
                        patch.object(em, "tensor_model_parallel_reduce_scatter", side_effect=fake_rs),
                        patch.object(em, "tensor_model_parallel_all_gather", side_effect=fake_ag),
                        patch.object(em, "tensor_model_parallel_all_reduce", side_effect=fake_ar),
                    ):
                        got_r, got_s = layer.forward(x)
                    rank_outputs.append((got_r, got_s))

                if expect_rs:
                    self.assertGreater(rs_calls, 0)
                    self.assertEqual(rs_calls, ag_calls)
                    for rank, (got_r, got_s) in enumerate(rank_outputs):
                        self.assertIsNone(got_s)
                        if num_tokens <= chunk_tokens:
                            n_pad = ((num_tokens + tp_size - 1) // tp_size) * tp_size
                            c_len = n_pad // tp_size
                            s0 = rank * c_len
                            e0 = min(s0 + c_len, num_tokens)
                            if e0 > s0:
                                torch.testing.assert_close(got_r[0 : e0 - s0], ref_combined[s0:e0], rtol=0, atol=0)
                else:
                    self.assertEqual(rs_calls, 0)
                    self.assertGreater(ar_calls, 0)
                    got_r, got_s = rank_outputs[0]
                    self.assertIsNotNone(got_s)
                    torch.testing.assert_close(got_r, ref_r, rtol=0, atol=0)
                    torch.testing.assert_close(got_s, ref_s, rtol=0, atol=0)

    def test_decode_rs_min_tokens_allows_capturing_aligned_batches(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Ergo router and Triton expert norm")
        try:
            from spark_ergo.vllm_plugin import ergo_exl3_model as em
        except ImportError:
            self.skipTest("vllm not installed locally")

        device = torch.device("cuda")
        torch.manual_seed(29)
        tp_size, hidden, top_k, num_experts, eps = 4, 32, 4, 16, 1e-12
        gate_kernel = (torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.2).to(device)
        router_bias = (torch.randn(num_experts, dtype=torch.float32) * 0.1).to(device)
        expert_scale = torch.randn(num_experts, hidden, dtype=torch.float32).to(device)
        shared_scale = torch.randn(hidden, dtype=torch.float32).to(device)

        def make_layer():
            layer = em.ErgoExl3TPMoEFeedForward.__new__(em.ErgoExl3TPMoEFeedForward)
            torch.nn.Module.__init__(layer)
            layer.eps = eps
            layer.top_k = top_k
            layer.routed_scaling_factor = 2.8284271247461903
            layer.mul1 = True
            layer.mcg = False
            layer.k_up = 2
            layer.k_down = 3
            layer.gate_kernel = torch.nn.Parameter(gate_kernel, requires_grad=False)
            layer.router_bias = torch.nn.Parameter(router_bias, requires_grad=False)
            layer.expert_output_norm_scale = torch.nn.Parameter(expert_scale, requires_grad=False)
            layer.shared_expert_output_norm = SimpleNamespace(scale=shared_scale)
            layer.up_trellis = layer.up_suh = layer.up_svh = None
            layer.down_trellis = layer.down_suh = layer.down_svh = None
            layer._exl3_up_ptrs = (None, None, None)
            layer._exl3_down_ptrs = (None, None, None)
            layer._exl3_mixedk_bits = None
            layer._exl3_up_inv_scale_sq = None
            layer._ensure_ptr_tables = lambda: None
            return layer

        for num_tokens, expect_rs in ((8, False), (16, True), (18, False), (32, True), (64, True)):
            with self.subTest(num_tokens=num_tokens, expect_rs=expect_rs):
                x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
                sum_shared = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
                sum_routed = torch.randn(num_tokens, top_k, hidden, dtype=torch.bfloat16, device=device)
                rs_calls = 0
                ag_calls = 0
                ar_calls = 0

                def fake_rs(routes, dim=0):
                    nonlocal rs_calls
                    self.assertEqual(dim, 0)
                    rs_calls += 1
                    chunk = routes.shape[0] // tp_size
                    return routes[:chunk]

                def fake_ag(local_t, dim=0):
                    nonlocal ag_calls
                    self.assertEqual(dim, 0)
                    ag_calls += 1
                    return local_t.repeat(tp_size, 1)

                def fake_ar(t):
                    nonlocal ar_calls
                    ar_calls += 1
                    return t

                layer = make_layer()
                layer._shared_expert = lambda _inp: sum_shared
                with (
                    patch.dict(
                        os.environ,
                        {
                            "SPARK_ERGO_DECODE_MOE_SM121": "0",
                            "SPARK_ERGO_TP_MOE_PREFILL_RS": "1",
                            "SPARK_ERGO_TP_MOE_PREFILL_RS_MIN_TOKENS": "64",
                            "SPARK_ERGO_DECODE_RS_MIN_TOKENS": "16",
                        },
                    ),
                    patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
                    patch.object(em, "get_tensor_model_parallel_world_size", return_value=tp_size),
                    patch.object(em, "get_tensor_model_parallel_rank", return_value=0),
                    patch.object(em, "exl3_ergo_tp_moe_partial_op", side_effect=lambda **_kw: sum_routed),
                    patch.object(em, "tensor_model_parallel_reduce_scatter", side_effect=fake_rs),
                    patch.object(em, "tensor_model_parallel_all_gather", side_effect=fake_ag),
                    patch.object(em, "tensor_model_parallel_all_reduce", side_effect=fake_ar),
                ):
                    got_r, got_s = layer.forward(x)

                if expect_rs:
                    self.assertEqual(rs_calls, 1)
                    self.assertEqual(ag_calls, 1)
                    self.assertEqual(ar_calls, 0)
                    self.assertIsNone(got_s)
                else:
                    self.assertEqual(rs_calls, 0)
                    self.assertEqual(ag_calls, 0)
                    self.assertEqual(ar_calls, 1)
                    self.assertIsNotNone(got_s)


if __name__ == "__main__":
    unittest.main()
