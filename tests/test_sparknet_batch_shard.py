"""M25-S7: sparknet ring4 `all_to_all_vocab_shards` (`SPARK_ERGO_SPARKNET_BATCH_SHARD_A2A`).

Parity runs 4 ranks in threads over a simulated `RoceOneshotAllReduce.exchange` whose
`should_exchange` mirrors sparknet v0.6.0 (capture => `tp * chunk_bytes <= _slot_bytes`), so every
call the patch makes is checked for eligibility. Needs torch (CPU tensors posing as CUDA):
`uv run --no-project --python 3.12 --with torch python -m unittest tests/test_sparknet_batch_shard.py`.
Patching / fallback tests run without torch.
"""

from __future__ import annotations

import importlib
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

_MOD = "spark_ergo.vllm_plugin.sparknet_batch_shard"
_ROOT = Path(__file__).resolve().parents[1]
mod = importlib.import_module(_MOD)


def _group(runtime, world_size=4, comm="live"):
    sparknet = None if comm is None else SimpleNamespace(disabled=comm == "disabled", _runtime=runtime)
    return SimpleNamespace(world_size=world_size, device_communicator=SimpleNamespace(_sparknet_roce_comm=sparknet))


def _orig(calls):
    def fn(logits_shard, send_splits, num_local_rows):
        calls.append((logits_shard, list(send_splits), num_local_rows))
        return "pynccl"

    return fn


if torch is not None:

    class _Cuda(torch.Tensor):
        """CPU tensor that passes the `is_cuda` gate; subclass propagates through torch ops."""

        @property
        def is_cuda(self):
            return True

    class _World:
        def __init__(self, tp, slot_bytes):
            self.tp, self.slot_bytes = tp, slot_bytes
            self.barrier = threading.Barrier(tp, timeout=30)
            self.box = [None] * tp

    class _Runtime:
        def __init__(self, world, rank):
            self.world, self.rank, self._slot_bytes = world, rank, world.slot_bytes
            self.calls = []

        def should_exchange(self, chunks, parts=None):
            tp = self.world.tp
            if chunks.dim() < 2 or chunks.shape[0] != tp or not chunks[0].is_contiguous():
                return False
            es = chunks.element_size()
            chunk_bytes = chunks[0].numel() * es
            if chunk_bytes == 0:
                return True
            for t in (chunks, parts):
                if t is None:
                    continue
                if t.shape != chunks.shape or not t[0].is_contiguous():
                    return False
                if (t.stride(0) * es) % 16 or t.data_ptr() % 16:
                    return False
            if chunk_bytes % 16:
                return False
            if tp * chunk_bytes <= self._slot_bytes:
                return True
            if torch.cuda.is_current_stream_capturing():
                return False
            row_bytes = chunk_bytes // chunks.shape[1]
            return row_bytes % 16 == 0 and 0 < tp * row_bytes <= self._slot_bytes

        def exchange(self, chunks, parts=None, *, copy_self=False):
            assert self.should_exchange(chunks, parts), "ineligible exchange"
            self.calls.append(
                dict(
                    ptr=chunks.data_ptr(),
                    shape=tuple(chunks.shape),
                    bytes=self.world.tp * chunks[0].numel() * chunks.element_size(),
                    capturing=torch.cuda.is_current_stream_capturing(),
                    copy_self=copy_self,
                )
            )
            w = self.world
            w.box[self.rank] = chunks.clone()
            w.barrier.wait()
            for p in range(w.tp):
                if p != self.rank or copy_self:
                    parts[p].copy_(w.box[p][self.rank])
            w.barrier.wait()
            return parts


@unittest.skipIf(torch is None, "torch is required")
class TestRing4Parity(unittest.TestCase):
    def _run(self, splits, width=64, slot_bytes=2048, capturing=False, dtype=None, contiguous=True):
        """Run 4 ranks; return (inputs, outputs, runtimes) after checking parity vs full logits."""
        dtype = dtype or torch.float16
        tp = len(splits)
        torch.manual_seed(0)
        full = torch.randn(sum(splits), tp * width).to(dtype)
        world = _World(tp, slot_bytes)
        runtimes = [_Runtime(world, r) for r in range(tp)]
        shards = []
        for r in range(tp):
            s = full[:, r * width : (r + 1) * width]
            shards.append((s.contiguous() if contiguous else s).as_subclass(_Cuda))
        outs, errors, fallback = [None] * tp, [], []

        def rank(r):
            try:
                outs[r] = mod.sparknet_all_to_all_vocab_shards(
                    shards[r], splits, splits[r], orig_fn=_orig(fallback), tp_group=_group(runtimes[r])
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                world.barrier.abort()

        with mock.patch("torch.cuda.is_current_stream_capturing", return_value=capturing):
            threads = [threading.Thread(target=rank, args=(r,)) for r in range(tp)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertEqual(fallback, [])
        off = 0
        for r, s in enumerate(splits):
            self.assertEqual(tuple(outs[r].shape), (s, tp * width))
            self.assertTrue(torch.equal(outs[r].as_subclass(torch.Tensor), full[off : off + s]), (splits, r))
            off += s
        for rt in runtimes:
            for call in rt.calls:
                self.assertTrue(call["copy_self"])
                self.assertEqual(call["capturing"], capturing)
                if capturing:
                    self.assertLessEqual(call["bytes"], slot_bytes)
        return shards, outs, runtimes

    def test_equal_splits_zero_copy_single_eager_call(self) -> None:
        for splits in ([8, 8, 8, 8], [16, 16, 16, 16]):
            shards, _, runtimes = self._run(splits)  # stage_cap = 4 rows < max_rows.
            for r, rt in enumerate(runtimes):
                self.assertEqual(len(rt.calls), 1, splits)
                self.assertEqual(rt.calls[0]["ptr"], shards[r].data_ptr())  # Zero-copy send.
                self.assertEqual(rt.calls[0]["shape"], (4, splits[0], 64))

    def test_unequal_splits(self) -> None:
        for splits in ([8, 0, 0, 0], [12, 10, 14, 8], [0, 3, 0, 1]):
            shards, _, runtimes = self._run(splits)
            for r, rt in enumerate(runtimes):
                self.assertEqual(len(rt.calls), 1, splits)
                self.assertNotEqual(rt.calls[0]["ptr"], shards[r].data_ptr())
                self.assertEqual(rt.calls[0]["shape"], (4, max(splits), 64))

    def test_capture_mode_stages_fit_slot(self) -> None:
        for splits in ([8, 8, 8, 8], [16, 16, 16, 16], [8, 0, 0, 0], [12, 10, 14, 8], [3, 3, 3, 3]):
            _, _, runtimes = self._run(splits, capturing=True)
            stages = -(-max(splits) // 4)  # 2048 // (4 * 128) = 4 rows per stage.
            for rt in runtimes:
                self.assertEqual(len(rt.calls), stages, splits)
                self.assertEqual(sum(c["shape"][1] for c in rt.calls), max(splits))

    def test_empty_batch_skips_collective(self) -> None:
        for capturing in (False, True):
            _, outs, runtimes = self._run([0, 0, 0, 0], capturing=capturing)
            self.assertTrue(all(rt.calls == [] for rt in runtimes))
            self.assertTrue(all(tuple(o.shape) == (0, 256) for o in outs))

    def test_non_contiguous_input_and_dtypes(self) -> None:
        self._run([8, 8, 8, 8], contiguous=False)
        self._run([5, 7, 2, 4], dtype=torch.bfloat16)
        self._run([4, 4, 4, 4], dtype=torch.float32, slot_bytes=4096, capturing=True)

    def test_ergo_int8_head_shape_at_default_2mib_slot(self) -> None:
        # fp16, shard_width 65536: row 128 KiB, 4 rows per 2 MiB stage.
        for capturing in (False, True):
            _, _, runtimes = self._run([8, 8, 8, 8], width=65536, slot_bytes=2 << 20, capturing=capturing)
            self.assertEqual([len(rt.calls) for rt in runtimes], [2 if capturing else 1] * 4)
        self._run([12, 10, 14, 8], width=65536, slot_bytes=2 << 20, capturing=True)


class TestFallback(unittest.TestCase):
    def _call(self, group, shard=None, splits=(8, 8, 8, 8)):
        calls = []
        shard = shard if shard is not None else SimpleNamespace(is_cuda=True)
        out = mod.sparknet_all_to_all_vocab_shards(shard, list(splits), 8, orig_fn=_orig(calls), tp_group=group)
        return out, calls

    def test_no_live_sparknet(self) -> None:
        rt = SimpleNamespace(_slot_bytes=2 << 20)
        for group in (_group(rt, comm=None), _group(rt, comm="disabled"), _group(None), SimpleNamespace(world_size=4)):
            out, calls = self._call(group)
            self.assertEqual(out, "pynccl")
            self.assertEqual(calls[0][1:], ([8, 8, 8, 8], 8))

    @unittest.skipIf(torch is None, "torch is required")
    def test_ineligible_shapes(self) -> None:
        rt = SimpleNamespace(_slot_bytes=2 << 20)
        cases = [
            (torch.empty(32, 63, dtype=torch.float16), (8, 8, 8, 8)),  # 126 B rows.
            (torch.empty(32, (1 << 18) + 8, dtype=torch.float16), (8, 8, 8, 8)),  # 4 * row > 2 MiB slot.
            (torch.empty(32, 64, dtype=torch.float16), (8, 8, 8)),  # len != tp.
            (torch.empty(30, 64, dtype=torch.float16), (8, 8, 8, 8)),  # sum != rows.
            (torch.empty(32, 64, 1, dtype=torch.float16), (8, 8, 8, 8)),  # 3-D.
        ]
        for shard, splits in cases:
            out, calls = self._call(_group(rt), shard.as_subclass(_Cuda), splits)
            self.assertEqual((out, len(calls)), ("pynccl", 1), (tuple(shard.shape), splits))
        out, calls = self._call(_group(rt), torch.empty(32, 64, dtype=torch.float16))  # Not CUDA.
        self.assertEqual((out, len(calls)), ("pynccl", 1))

    def test_flag_gates_register(self) -> None:
        src = (_ROOT / "spark_ergo/vllm_plugin/__init__.py").read_text()
        gate = src.index(f'os.environ.get("{mod.FLAG}", "0") == "1"')
        self.assertLess(gate, src.index("install_sparknet_batch_shard_patch()"))
        self.assertEqual(src.count("install_sparknet_batch_shard_patch()"), 1)


class TestPatching(unittest.TestCase):
    def _modules(self, with_dspark=True, runner_attr=True):
        def orig(logits_shard, send_splits, num_local_rows):
            return ("orig", list(send_splits), num_local_rows)

        names = list(mod.PATCH_MODULES)
        if not with_dspark:
            names.remove("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
        fakes = {n: types.ModuleType(n) for n in names}
        for n, m in fakes.items():
            if runner_attr or not n.endswith("model_runner"):
                m.all_to_all_vocab_shards = orig
        ps = types.ModuleType("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: _group(None, comm="disabled")
        fakes["vllm.distributed.parallel_state"] = ps
        return fakes, orig

    def test_patches_all_three_idempotently(self) -> None:
        fakes, orig = self._modules()
        with mock.patch.dict(sys.modules, fakes):
            first = mod.install_sparknet_batch_shard_patch()
            fns = [fakes[n].all_to_all_vocab_shards for n in mod.PATCH_MODULES]
            second = mod.install_sparknet_batch_shard_patch()
            self.assertEqual(first, list(mod.PATCH_MODULES))
            self.assertEqual(second, first)
            self.assertTrue(all(f is fns[0] for f in fns))
            self.assertTrue(all(fakes[n].all_to_all_vocab_shards is fns[0] for n in mod.PATCH_MODULES))
            self.assertIs(fns[0]._spark_ergo_orig, orig)
            # Wrapper resolves get_tp_group() per call; disabled sparknet -> original.
            self.assertEqual(fns[0]("x", [8, 0, 0, 0], 8), ("orig", [8, 0, 0, 0], 8))

    def test_missing_dspark_and_local_import_runner(self) -> None:
        fakes, _ = self._modules(with_dspark=False, runner_attr=False)
        with mock.patch.dict(sys.modules, fakes):
            sys.modules.pop("vllm.v1.worker.gpu.spec_decode.dspark.speculator", None)
            with mock.patch("importlib.import_module", side_effect=_import_or_raise(fakes)):
                self.assertEqual(mod.install_sparknet_batch_shard_patch(), [mod.PATCH_MODULES[0]])
            self.assertFalse(hasattr(fakes["vllm.v1.worker.gpu.model_runner"], "all_to_all_vocab_shards"))

    def test_no_vllm(self) -> None:
        with mock.patch("importlib.import_module", side_effect=ImportError):
            self.assertEqual(mod.install_sparknet_batch_shard_patch(), [])


def _import_or_raise(fakes):
    def imp(name):
        if name in fakes:
            return fakes[name]
        raise ImportError(name)

    return imp


if __name__ == "__main__":
    unittest.main()
