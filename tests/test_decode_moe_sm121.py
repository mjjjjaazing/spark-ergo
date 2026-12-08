"""Numerical and CUDA graph contracts for the standalone SM121 decode path."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin import decode_moe_sm121 as decode
from spark_ergo.vllm_plugin.kernels import get_exl3_ext, prepare_safe_moe_up_svh

try:
    import torch
except ImportError:
    torch = None


def _had128(x):
    shape = x.shape
    x = x.reshape(-1, 128)
    for span in (1, 2, 4, 8, 16, 32, 64):
        lo, hi = x.reshape(-1, 128 // (2 * span), 2, span).unbind(dim=2)
        x = torch.cat((lo + hi, lo - hi), dim=-1)
    return x.reshape(shape) * (128 ** -0.5)


def _projection(k, n, widths):
    weights = [torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits),
                             dtype=torch.int16, device="cuda") for bits in widths]
    suh = (torch.rand((len(widths), k), device="cuda") * 0.1 + 0.15).half()
    svh = (torch.rand((len(widths), n), device="cuda") * 0.2 + 0.3).half()
    return weights, suh, svh


def _ptrs(projection):
    return tuple(torch.tensor([row.data_ptr() for row in array], dtype=torch.long, device="cuda")
                 for array in projection)


def _reconstruct(ext, projection, widths, mul1):
    weights, suh, svh = projection
    result = []
    for packed, bits in zip(weights, widths):
        matrix = torch.empty((suh.shape[1], svh.shape[1]), dtype=torch.half, device="cuda")
        ext.reconstruct(matrix, packed, bits, not mul1, mul1)
        result.append(matrix.float())
    return result


def _reference(x, ids, up, down, up_dense, down_dense, inv):
    ref = torch.zeros((*ids.shape, x.shape[1]), dtype=torch.float32, device=x.device)
    for expert, (wu, wd) in enumerate(zip(up_dense, down_dense)):
        token, slot = torch.nonzero(ids == expert, as_tuple=True)
        if token.numel() == 0:
            continue
        a = _had128((x[token].half() * up[1][expert]).float()).half().float()
        u = _had128(a @ wu) * up[2][expert].float()
        activated = _had128(u.relu().square() * down[1][expert].float()).half().float()
        result = _had128(activated @ wd) * down[2][expert].float()
        ref[token, slot] = result * inv[expert] if inv is not None else result
    return ref


def _routes(rows, experts, dtype, top_k=8):
    ids = torch.arange(rows * top_k, device="cuda", dtype=dtype).reshape(rows, top_k) % experts
    ids[:, 0] = 2  # One expert spans up to four MMA tiles.
    if top_k == 1:
        return ids
    ids[0, 1] = ids[-1, 1] = 2  # Duplicate scatter in the first and last tiles.
    if top_k == 7:
        ids[4, 4] = 2  # Same token/expert as ids[4, 0], across a warp boundary.
    ids[::2, -2] = -1
    ids[-1, -1] = 1 << 32 if dtype == torch.int64 else experts
    return ids


@unittest.skipIf(torch is None, "torch is required")
class TestDecodeMoeSm121(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
            self.skipTest("SM121 CUDA is required")
        # Fail on a broken or missing library when running on the target GPU.
        decode._load_decode_moe_sm121(False)
        decode._load_decode_moe_sm121(True)
        torch.manual_seed(427)

    def test_v4_matches_v3(self):
        for rows, hidden, inter, up_widths, down_widths, mul1 in (
            (1, 384, 128, (2, 2, 2), (3, 3, 3), False),
            (6, 512, 256, (2, 3, 4), (4, 3, 2), False),
            (8, 8192, 1024, (2, 2, 2), (3, 3, 3), False),
            (8, 512, 256, (2, 2, 2), (3, 3, 3), True),
            (12, 512, 128, (2, 2, 2), (3, 3, 3), False),
            (16, 512, 256, (2, 2, 2), (3, 3, 3), False),
            (32, 512, 256, (2, 2, 2), (3, 3, 3), False),
            (64, 512, 256, (2, 2, 2), (3, 3, 3), False),
        ):
            with self.subTest(rows=rows, hidden=hidden, up_widths=up_widths, mul1=mul1):
                up = _projection(hidden, inter, up_widths)
                down = _projection(inter, hidden, down_widths)
                x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.05
                ids = _routes(rows, len(up_widths), torch.int32)
                bits = tuple(torch.tensor([2 * b for b in widths], dtype=torch.int32, device=x.device)
                             for widths in (up_widths, down_widths))
                args = x, ids, _ptrs(up), _ptrs(down), bits, inter, mul1, None
                with patch.dict(os.environ, SPARK_ERGO_DECODE_MOE_V4="0"):
                    v3 = decode.decode_moe_sm121(*args)
                with patch.dict(os.environ, SPARK_ERGO_DECODE_MOE_V4="1"):
                    v4 = decode.decode_moe_sm121(*args)
                valid = (ids >= 0) & (ids < len(up_widths))
                cosine = torch.nn.functional.cosine_similarity(v3[valid].float(), v4[valid].float(), dim=-1)
                self.assertGreater(float(cosine.min()), 0.99999)
                # Both pipelines run the same MMA sequence and FP32 epilogue.
                torch.testing.assert_close(v4.view(torch.uint8), v3.view(torch.uint8), rtol=0, atol=0)

    def test_scatter_and_rescaling_match_exl3_reconstruct(self):
        hidden, inter = 512, 256
        ext = get_exl3_ext()
        for mul1, up_widths, down_widths in (
            (False, (2, 2, 2, 2, 2), (3, 3, 3, 3, 3)),
            (True, (2, 3, 4, 2, 3), (4, 2, 3, 4, 2)),
        ):
            up = _projection(hidden, inter, up_widths)
            down = _projection(inter, hidden, down_widths)
            up[2][2, :4] = 273.25
            safe_svh, inv = prepare_safe_moe_up_svh(up[2], down[1])
            self.assertGreater(float(inv[2]), 1.0)
            up = (up[0], up[1], safe_svh)
            up_ptrs, down_ptrs = _ptrs(up), _ptrs(down)
            bit_tables = tuple(torch.tensor([2 * b for b in widths], dtype=torch.int32, device="cuda")
                               for widths in (up_widths, down_widths))
            up_dense = _reconstruct(ext, up, up_widths, mul1)
            down_dense = _reconstruct(ext, down, down_widths, mul1)
            for rows, x_dtype, top_k in (
                (1, torch.float32, 8), (2, torch.float16, 8), (6, torch.bfloat16, 8), (8, torch.bfloat16, 8),
                (12, torch.bfloat16, 8), (16, torch.float16, 8), (24, torch.float32, 7), (32, torch.bfloat16, 8),
                (48, torch.float32, 8), (64, torch.bfloat16, 8), (64, torch.float16, 1),
            ):
                with self.subTest(rows=rows, top_k=top_k, mul1=mul1):
                    amp = 0.05 if x_dtype == torch.float16 else 0.5
                    x = (torch.randn((rows, hidden), device="cuda") * amp).to(x_dtype)
                    ids = _routes(rows, len(up_widths), torch.int32 if mul1 else torch.int64, top_k)
                    args = x, ids, up_ptrs, down_ptrs, bit_tables, inter, mul1
                    ref = _reference(x, ids, up, down, up_dense, down_dense, inv)
                    full = torch.full((rows, top_k + 1, hidden), 17.0, device=x.device, dtype=torch.bfloat16)
                    decode.decode_moe_sm121_into(*args, inv, full, slot_offset=1)
                    self.assertTrue(bool((full[:, 0] == 17).all()))
                    output = decode.decode_moe_sm121(*args, inv)
                    self.assertEqual(output.dtype, x.dtype)
                    # In the half-input case, avoid double rounding through FP16
                    # when checking direct BF16 scatter.
                    scatter_reference = output
                    if output.dtype == torch.float16:
                        scatter_reference = torch.empty_like(ref)
                        decode.decode_moe_sm121_into(*args, inv, scatter_reference)
                    torch.testing.assert_close(full[:, 1:], scatter_reference.to(full.dtype), rtol=0, atol=0)
                    if top_k > 1:
                        torch.testing.assert_close(output[0, 0], output[0, 1], rtol=0, atol=0)
                    valid = (ids >= 0) & (ids < len(up_widths))
                    self.assertTrue(bool((output[~valid] == 0).all()))
                    self.assertTrue(bool((full[:, 1:][~valid] == 0).all()))
                    self.assertTrue(bool(output.isfinite().all()))
                    self.assertGreater(float(output[ids == 2].abs().max()), 0.0)
                    error = (output[valid].float() - ref[valid]).norm(dim=-1)
                    relative = error / ref[valid].norm(dim=-1).clamp_min(1e-8)
                    self.assertLess(float(relative.max()), 0.004)
                    cosine = torch.nn.functional.cosine_similarity(output[valid].float(), ref[valid], dim=-1)
                    self.assertGreaterEqual(float(cosine.min()), 0.9999)

                    if rows >= 16:
                        for row in range(rows):
                            alone = decode.decode_moe_sm121(x[row : row + 1], ids[row : row + 1], *args[2:], inv)
                            torch.testing.assert_close(output[row : row + 1].view(torch.uint8),
                                                       alone.view(torch.uint8), rtol=0, atol=0)
                    if rows == 8:
                        decode.decode_moe_sm121_into(*args, inv, full, slot_offset=1, shared_partial=x)
                        torch.testing.assert_close(full[:, 0], x, rtol=0, atol=0)

                    if rows == 6:
                        no_scale = torch.empty_like(ref)
                        scaled = torch.empty_like(ref)
                        decode.decode_moe_sm121_into(*args, None, no_scale)
                        decode.decode_moe_sm121_into(*args, inv, scaled)
                        safe_ids = ids.clamp(0, len(up_widths) - 1).long()
                        torch.testing.assert_close(scaled, no_scale * inv[safe_ids].unsqueeze(-1), rtol=0, atol=0)

    def test_vectorized_rotation_accepts_four_element_alignment(self):
        rows, hidden, inter = 16, 512, 256
        up = _projection(hidden, inter, (3,))
        down = _projection(inter, hidden, (3,))
        bits = tuple(torch.tensor([6], device="cuda", dtype=torch.int32) for _ in range(2))
        ids = torch.zeros((rows, 1), device="cuda", dtype=torch.int32)
        suh = torch.empty(hidden + 4, device="cuda", dtype=torch.half)[4:].view_as(up[1])
        suh.copy_(up[1])
        unaligned_up = (up[0], suh, up[2])
        up_ptrs, unaligned_up_ptrs, down_ptrs = _ptrs(up), _ptrs(unaligned_up), _ptrs(down)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn((rows, hidden), device="cuda", dtype=dtype) * 0.125
                unaligned_x = torch.empty(x.numel() + 4, device=x.device, dtype=dtype)[4:].view_as(x)
                unaligned_x.copy_(x)
                expected = decode.decode_moe_sm121(x, ids, up_ptrs, down_ptrs, bits, inter, True, None)
                actual = decode.decode_moe_sm121(
                    unaligned_x, ids, unaligned_up_ptrs, down_ptrs, bits, inter, True, None
                )
                torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)

    def test_graph_replay_rebuilds_worklist_and_clears_stale_routes(self):
        for rows, hidden, inter in (
            (1, 384, 128), (6, 256, 128), (8, 256, 128), (12, 256, 128), (16, 256, 128),
            (32, 384, 128), (48, 512, 512), (64, 512, 512),
        ):
            with self.subTest(rows=rows):
                self._check_graph_replay(rows, hidden, inter)

    def _check_graph_replay(self, rows, hidden, inter):
        experts, top_k = 256, 8
        x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 0.5
        ids = torch.arange(rows * top_k, device="cuda", dtype=torch.int32).reshape(rows, top_k) % experts
        split_experts = (ids.numel() - experts) // 16
        if split_experts > 0:
            # Use every expert and spend the remaining routes on exactly one
            # extra MMA item per split expert, attaining the launch bound.
            split = ids.flatten()[:17 * split_experts]
            split.copy_(torch.arange(split.numel(), device=x.device, dtype=ids.dtype) % split_experts)
            ids.flatten()[split.numel():] = torch.arange(split_experts, experts, device=x.device, dtype=ids.dtype)
        up = _projection(hidden, inter, (2,) * experts)
        down = _projection(inter, hidden, (3,) * experts)
        bits = tuple(torch.full((experts,), b, device="cuda", dtype=torch.int32) for b in (4, 6))
        args = x, ids, _ptrs(up), _ptrs(down), bits, inter, False, None
        shared = torch.randn((rows, hidden), device=x.device, dtype=torch.float32)
        out = torch.full((rows, top_k + 1, hidden), float("nan"), device=x.device, dtype=x.dtype)
        eager = torch.full_like(out, float("nan"))
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup), patch.dict(os.environ, SPARK_ERGO_DECODE_MOE_V4="1"):
            decode.decode_moe_sm121_into(*args, out, slot_offset=1, shared_partial=shared)
        torch.cuda.current_stream().wait_stream(warmup)

        graph = torch.cuda.CUDAGraph()
        with patch.dict(os.environ, SPARK_ERGO_DECODE_MOE_V4="1"), torch.cuda.graph(graph):
            decode.decode_moe_sm121_into(*args, out, slot_offset=1, shared_partial=shared)

        for routes in (ids.clone(), torch.full_like(ids, -1), _routes(rows, experts, ids.dtype)):
            ids.copy_(routes)
            x.neg_()
            shared.neg_()
            with patch.dict(os.environ, SPARK_ERGO_DECODE_MOE_V4="0"):
                decode.decode_moe_sm121_into(*args, eager, slot_offset=1, shared_partial=shared)
                # Replay keeps the v4 launch captured above.
                graph.replay()
            torch.testing.assert_close(out, eager, rtol=0, atol=0)
            torch.testing.assert_close(out[:, 0], shared.to(out.dtype), rtol=0, atol=0)
            valid = (ids >= 0) & (ids < experts)
            self.assertTrue(bool((out[:, 1:][~valid] == 0).all()))
            self.assertTrue(bool((out[:, 1:].abs().amax(dim=-1)[valid] > 0).all()))
