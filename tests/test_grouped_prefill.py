"""Routing and numerical contracts for the optional SM121 prefill kernel."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from spark_ergo.vllm_plugin.grouped_prefill import _load_grouped_prefill, _segment_plan, grouped_prefill
from spark_ergo.vllm_plugin.kernels import (
    _exl3_ergo_tp_moe_mixedk,
    _mixedk_routes,
    get_exl3_ext,
    prepare_safe_moe_up_svh,
)

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is required")
class TestGroupedPrefill(unittest.TestCase):
    def test_segment_offsets_and_padding_bin(self):
        # Include an empty expert, a single-row segment, and two long experts
        # that each need multiple segments. Negative padding sorts last.
        ids = torch.tensor([5, -2, 1, 0] + [4] * 130 + [1] * 64 + [-1] * 2).reshape(-1, 2)
        _, valid, _, order, counts = _mixedk_routes(ids, 6)
        row_ends, segment_ends, capacity = _segment_plan(counts, ids.numel())
        self.assertEqual(counts.tolist(), [1, 65, 0, 0, 130, 1, 3])
        self.assertEqual(row_ends.tolist(), [1, 66, 66, 66, 196, 197])
        self.assertEqual(segment_ends.tolist(), [1, 3, 3, 3, 6, 7])
        self.assertEqual(capacity, 9)
        self.assertEqual(order[-3:].tolist(), [1, 198, 199])
        self.assertEqual(order[1:66].tolist(), [2, *range(134, 198)])
        self.assertEqual(int(valid.sum()), 197)

    def test_dense_bound_is_tight_and_all_padding_creates_no_segments(self):
        ids = torch.tensor([0] * 129 + [1] + [2] + [3])[:, None]
        _, _, _, _, counts = _mixedk_routes(ids, 4)
        _, ends, capacity = _segment_plan(counts, ids.numel())
        self.assertEqual(int(ends[-1]), capacity)
        _, _, _, _, counts = _mixedk_routes(torch.full((2, 2), -1), 8)
        rows, segments, capacity = _segment_plan(counts, 4)
        self.assertEqual(rows.tolist(), [0] * 8)
        self.assertEqual(segments.tolist(), [0] * 8)
        self.assertEqual(capacity, 4)

    def test_layer5_scale_restores_relu_squared_in_fp32(self):
        up_svh = torch.full((207, 4), 0.5, dtype=torch.half)
        up_svh[206, 0] = 273.25
        safe, inverse = prepare_safe_moe_up_svh(up_svh, torch.full_like(up_svh, 0.5))
        self.assertEqual(inverse.dtype, torch.float32)
        self.assertEqual(inverse[:206].tolist(), [1.0] * 206)
        self.assertEqual(float(inverse[206]), 4096.0)
        expected = up_svh.float().relu().square()
        scaled = safe.float().relu().square() * inverse[:, None]
        torch.testing.assert_close(scaled, expected, rtol=0, atol=0)
        self.assertGreater(float(scaled[206, 0]), torch.finfo(torch.half).max)

    def test_cuda_mixed_bits_both_codebooks_and_exact_fp32_outlier_rescale(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
            self.skipTest("SM121 CUDA is required")
        try:
            _load_grouped_prefill()
        except RuntimeError as err:
            self.skipTest(str(err))
        torch.manual_seed(427)
        hidden, inter, rows = 256, 128, 128
        widths = (2, 3, 4, 2, 3)
        device = "cuda"

        def projection(k, n):
            # Different packed widths require independent storage per expert.
            weights = [torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits),
                                     dtype=torch.int16, device=device) for bits in widths]
            suh = torch.full((len(widths), k), 0.5, dtype=torch.half, device=device)
            svh = torch.full((len(widths), n), 0.5, dtype=torch.half, device=device)
            return weights, suh, svh

        def pointers(weights, suh, svh):
            return tuple(torch.tensor([row.data_ptr() for row in matrix], dtype=torch.long, device=device)
                         for matrix in (weights, suh, svh))

        up, down = projection(hidden, inter), projection(inter, hidden)
        up[2][2, 0] = 273.25
        safe_svh, scale = prepare_safe_moe_up_svh(up[2], down[1])
        self.assertGreater(float(scale[2]), 1.0)
        self.assertEqual(float(up[2][2, 0]), 273.25)
        up_ptrs, down_ptrs = pointers(up[0], up[1], safe_svh), pointers(*down)
        bits = torch.tensor([2 * k for k in widths], dtype=torch.int32, device=device)
        x = torch.randn((rows, hidden), device=device) * 0.5
        routes = torch.full((rows, 2), -1, device=device, dtype=torch.long)
        routes[:16, 0], routes[16:51, 0], routes[51:116, 0] = 0, 1, 2
        routes[:25, 1], routes[25:81, 1] = 3, 4
        eid, _, _, order, counts = _mixedk_routes(routes, len(widths))
        ext = get_exl3_ext()
        for mul1 in (True, False):
            with self.subTest(mul1=mul1), patch.dict(os.environ, {"SPARK_ERGO_TP_MOE_PREFILL_MTILE": "0"}):
                def grouped(inverse):
                    return grouped_prefill(x, eid, order, counts, up_ptrs, down_ptrs,
                                           (bits, bits), inter, 2, mul1, inverse)

                scaled = grouped(scale)
                unscaled = grouped(None)
                torch.testing.assert_close(scaled, unscaled * scale[routes.clamp_min(0)].unsqueeze(-1), rtol=0, atol=0)
                self.assertTrue(bool((scaled[routes < 0] == 0).all()))
                self.assertTrue(bool(scaled.isfinite().all()))
                self.assertGreater(float(scaled[routes == 2].abs().max()), 0)
                reference = _exl3_ergo_tp_moe_mixedk(ext, x, routes, up_ptrs, down_ptrs,
                                                    (bits, bits), inter, 4, mul1, not mul1, False, scale)
                errors = (scaled - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-8)
                normal = (routes >= 0) & (routes != 2)
                self.assertLess(float(errors[normal].max()), 0.01)
                self.assertLess(float(errors[routes == 2].median()), 0.01)
                # Outlier expert 2 uses FP32 ReLU^2 in grouped_prefill vs FP16 in mixedk;
                # verify grouped_prefill matches the FP32 exl3_linear_forward reference closely.
                from spark_ergo.vllm_plugin.kernels import exl3_linear_forward

                x2 = x[51:116]
                u2 = exl3_linear_forward(
                    x2, up[0][2], up[1][2], safe_svh[2], mul1=mul1, mcg=not mul1, reconstruct_threshold=0
                )
                exact2 = exl3_linear_forward(
                    torch.relu(u2.float()).square(),
                    down[0][2], down[1][2], down[2][2],
                    mul1=mul1, mcg=not mul1, reconstruct_threshold=0, dynamic_fp16_scale=True,
                ) * scale[2]
                g2_err = (scaled[51:116, 0] - exact2).norm(dim=-1) / exact2.norm(dim=-1).clamp_min(1e-8)
                g2_batch_err = (scaled[51:116, 0] - exact2).norm() / exact2.norm().clamp_min(1e-8)
                self.assertLess(float(g2_err.median()), 0.005)
                self.assertLess(float(g2_batch_err), 0.005)
