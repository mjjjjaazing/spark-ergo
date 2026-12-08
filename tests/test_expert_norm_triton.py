"""Fused shared + routed post-MoE norm vs `ErgoExl3TPMoEFeedForward._combine_shared_and_routed`."""

from __future__ import annotations

import importlib.util
import os
import unittest
from unittest.mock import patch

_HAVE_TORCH = importlib.util.find_spec("torch") is not None
_HAVE_TRITON = importlib.util.find_spec("triton") is not None
_EPS = 1e-6
_HIDDEN, _TOP_K, _EXPERTS = 8192, 8, 256


def _reference(torch, routes, ids, weights, expert_w, shared_w, eps):
    """Production path: `ergo_expert_rmsnorm_combine` then a verbatim copy of `_combine_shared_and_routed`."""
    from spark_ergo.vllm_plugin.kernels import ergo_expert_rmsnorm_combine

    routed = ergo_expert_rmsnorm_combine(
        routes[:, 1:, :], expert_w, ids, weights, eps=eps, out_dtype=torch.bfloat16,
    )
    shared = routes[:, 0, :]
    s = shared.float()
    s = (s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps) * shared_w.float()).to(routed.dtype)
    return (routed.float() + s.float()).to(routed.dtype), s


def _inputs(torch, rows, device, gen, hidden=_HIDDEN, top_k=_TOP_K):
    routes = torch.randn(rows, top_k + 1, hidden, device=device, dtype=torch.bfloat16, generator=gen)
    ids = torch.randint(0, _EXPERTS, (rows, top_k), device=device, dtype=torch.int32, generator=gen)
    weights = torch.rand(rows, top_k, device=device, generator=gen)
    expert_w = torch.rand(_EXPERTS, hidden, device=device, generator=gen) + 0.5
    shared_w = torch.rand(hidden, device=device, generator=gen) + 0.5
    return routes, ids, weights, expert_w, shared_w


@unittest.skipUnless(_HAVE_TORCH and _HAVE_TRITON, "torch + triton required")
class TestFusedSharedRoutedValidation(unittest.TestCase):
    """CPU-only: shape checks fire on the host before any kernel launch."""

    def test_rejects_bad_shapes(self) -> None:
        import torch
        from spark_ergo.vllm_plugin.expert_norm_triton import fused_shared_and_routed_rmsnorm_combine as fused

        routes, ids, weights, expert_w, shared_w = _inputs(torch, 2, "cpu", None, hidden=64, top_k=4)
        bad = {
            "fp32 routes": (routes.float(), ids, weights, expert_w, shared_w),
            "no routed slot": (routes[:, :1], ids[:, :0], weights[:, :0], expert_w, shared_w),
            "topk mismatch": (routes, ids[:, :3], weights, expert_w, shared_w),
            "hidden mismatch": (routes, ids, weights, expert_w[:, :32], shared_w),
            "shared rank": (routes, ids, weights, expert_w, shared_w[None]),
        }
        for name, args in bad.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                fused(*args, _EPS)
        with self.assertRaises(ValueError):
            fused(routes, ids, weights, expert_w, shared_w, _EPS, out=torch.empty(2, 64))


@unittest.skipUnless(_HAVE_TORCH and _HAVE_TRITON, "torch + triton required")
class TestFusedSharedRoutedCuda(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.torch = torch
        self.gen = torch.Generator(device="cuda").manual_seed(11)

    def _fused(self, *args, out=None):
        from spark_ergo.vllm_plugin.expert_norm_triton import fused_shared_and_routed_rmsnorm_combine

        return fused_shared_and_routed_rmsnorm_combine(*args, _EPS, out=out)

    def test_routed_half_is_bit_exact(self) -> None:
        """Zero shared slot -> shared term is exactly 0, so output must equal the Triton routed mix bits."""
        torch = self.torch
        for rows in (1, 2, 4, 8, 16):
            with self.subTest(rows=rows):
                routes, ids, weights, expert_w, shared_w = _inputs(torch, rows, "cuda", self.gen)
                routes[:, 0].zero_()
                with patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "1"}):
                    ref, _ = _reference(torch, routes, ids, weights, expert_w, shared_w, _EPS)
                self.assertTrue(torch.equal(self._fused(routes, ids, weights, expert_w, shared_w), ref))

    def test_matches_reference(self) -> None:
        """Shared inv-RMS is a Triton vs torch reduction, so allow 1 BF16 ulp of the shared term, rarely."""
        torch = self.torch
        for rows in (1, 2, 4, 8, 16):
            with self.subTest(rows=rows):
                args = _inputs(torch, rows, "cuda", self.gen)
                with patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "1"}):
                    ref, shared_ref = _reference(torch, *args, _EPS)
                got = self._fused(*args)
                diff = (got.float() - ref.float()).abs()
                bound = (shared_ref.float().abs() + ref.float().abs()) * 2.0**-7 * 1.01
                self.assertTrue(bool((diff <= bound).all()), f"max diff {diff.max().item()}")
                mismatch = (diff != 0).float().mean().item()
                self.assertLess(mismatch, 1e-2, f"mismatch fraction {mismatch}")

    def test_cuda_graph_replay_matches_eager(self) -> None:
        torch = self.torch
        for rows in (1, 2, 4, 8, 16):
            with self.subTest(rows=rows):
                static = _inputs(torch, rows, "cuda", self.gen)
                out = torch.empty(rows, _HIDDEN, device="cuda", dtype=torch.bfloat16)
                self._fused(*static, out=out)  # compile outside capture
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = self._fused(*static, out=out)
                self.assertEqual(captured.data_ptr(), out.data_ptr())
                for _ in range(2):
                    fresh = _inputs(torch, rows, "cuda", self.gen)
                    for dst, src in zip(static, fresh):
                        dst.copy_(src)
                    graph.replay()
                    eager = self._fused(*fresh)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, eager))


if __name__ == "__main__":
    unittest.main()
