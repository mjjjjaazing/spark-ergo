"""M24A-2 unit tests: `SPARK_ERGO_DECODE_SHARED_MOE_OVERLAP` stream overlap ordering
(shared_expert on side stream concurrently with router + decode_moe_sm121_into, single RS)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    from test_prefill_overlap import _modules
except ImportError:
    from tests.test_prefill_overlap import _modules


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], dtype: str = "bf16", is_cuda: bool = True, log=None) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = "cuda:0"
        self._log = log

    def contiguous(self) -> "_FakeTensor":
        return self

    def copy_(self, _src) -> "_FakeTensor":
        if self._log is not None:
            self._log.append("slot0.copy_")
        return self

    def __getitem__(self, _idx) -> "_FakeTensor":
        return _FakeTensor((self.shape[0], self.shape[-1]), self.dtype, self.is_cuda, log=self._log)


class TestM24SharedMoEOverlap(unittest.TestCase):
    def setUp(self) -> None:
        try:
            self.torch, self.em, self.gp = _modules()
        except Exception as exc:
            self.skipTest(f"optional torch/plugin import unavailable on CPU: {exc}")

    def test_shared_moe_overlap_single_rs_sequence(self) -> None:
        torch, em, gp = self.torch, self.em, self.gp
        log: list[str] = []

        class _Stream:
            def __init__(self, name: str) -> None:
                self.name = name

            def wait_stream(self, other: "_Stream") -> None:
                log.append(f"{self.name}.wait({other.name})")

        main, side = _Stream("main"), _Stream("side")
        current = [main]

        class _Ctx:
            def __init__(self, s: _Stream) -> None:
                self.s = s

            def __enter__(self) -> None:
                self.prev, current[0] = current[0], self.s

            def __exit__(self, *_) -> None:
                current[0] = self.prev

        layer = object.__new__(em.ErgoExl3TPMoEFeedForward)
        layer.top_k = 8
        layer.inter_local = 256
        layer.mul1 = True
        layer.mcg = False
        layer.k_up = 2
        layer.k_down = 3
        layer._exl3_up_ptrs = ("u",)
        layer._exl3_down_ptrs = ("d",)
        layer._exl3_mixedk_bits = ("b",)
        layer._exl3_up_inv_scale_sq = None
        layer.expert_output_norm_scale = "exp_scale"
        layer.shared_expert_output_norm = SimpleNamespace(scale="shared_scale")
        layer.eps = 1e-6
        layer.prefix = "model.layers.1.feed_forward"
        layer._ensure_ptr_tables = lambda: None
        layer._route = lambda x: (log.append(f"route@{current[0].name}") or ("w", "ids"))
        layer._shared_expert = lambda x: (
            log.append(f"shared@{current[0].name}") or _FakeTensor((8, 128), torch.bfloat16)
        )

        x = _FakeTensor((8, 128), torch.bfloat16, is_cuda=True)

        fake_decode_mod = types.ModuleType("spark_ergo.vllm_plugin.decode_moe_sm121")

        def _fake_decode(*args, **kwargs):
            log.append(f"decode_moe@{current[0].name}:off={kwargs.get('slot_offset')}:sh={kwargs.get('shared_partial')}")

        fake_decode_mod.decode_moe_sm121_into = _fake_decode

        fake_norm_mod = types.ModuleType("spark_ergo.vllm_plugin.expert_norm_triton")

        def _fake_fused(*args, **kwargs):
            log.append(f"fused_sr_norm@{current[0].name}")
            return _FakeTensor((2, 128), torch.bfloat16)

        fake_norm_mod.fused_shared_and_routed_rmsnorm_combine = _fake_fused

        def _fake_rs(t, dim=0):
            log.append(f"rs({t.shape})@{current[0].name}")
            return _FakeTensor((t.shape[0] // 4, *t.shape[1:]), t.dtype)

        def _fake_ag(t, dim=0):
            log.append(f"ag({t.shape})@{current[0].name}")
            return _FakeTensor((t.shape[0] * 4, *t.shape[1:]), t.dtype)

        env = {
            "SPARK_ERGO_DECODE_MOE_SM121": "1",
            "SPARK_ERGO_DECODE_RS_MIN_TOKENS": "8",
            "SPARK_ERGO_DECODE_SHARED_MOE_OVERLAP": "1",
            "SPARK_ERGO_FUSED_SHARED_ROUTED_NORM": "1",
            "SPARK_ERGO_TP_MOE_PREFILL_RS": "1",
            "SPARK_ERGO_FP8_RING_RS": "0",
        }
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.dict(
                sys.modules,
                {
                    "spark_ergo.vllm_plugin.decode_moe_sm121": fake_decode_mod,
                    "spark_ergo.vllm_plugin.expert_norm_triton": fake_norm_mod,
                },
            ),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.object(torch.cuda, "current_stream", lambda _d=None: current[0]),
            mock.patch.object(torch.cuda, "stream", _Ctx),
            mock.patch.object(torch, "empty", lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype, log=log)),
            mock.patch.object(gp, "_stream", lambda name, _dev, priority=0: side if name == "decode_router" else None),
            mock.patch.object(em, "get_tensor_model_parallel_world_size", return_value=4),
            mock.patch.object(em, "get_tensor_model_parallel_rank", return_value=0),
            mock.patch.object(em, "tensor_model_parallel_reduce_scatter", _fake_rs),
            mock.patch.object(em, "tensor_model_parallel_all_gather", _fake_ag),
        ):
            combined, shared_out = layer._forward_chunk(x)

        self.assertIsNone(shared_out)
        self.assertEqual(combined.shape, (8, 128))
        self.assertEqual(
            log,
            [
                "side.wait(main)",
                "shared@side",
                "slot0.copy_",
                "route@main",
                "decode_moe@main:off=1:sh=None",
                "main.wait(side)",
                "rs((8, 9, 128))@main",
                "fused_sr_norm@main",
                "ag((2, 128))@main",
            ],
        )


if __name__ == "__main__":
    unittest.main()
