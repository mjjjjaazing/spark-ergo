"""Exact distributed local top-k for DSpark top-k drafting (`SPARK_ERGO_DSPARK_DIST_TOPK`).

CPU tests need torch and skip without it. CUDA tests (GB10) need CUDA; the
microbenchmark also needs `SPARK_ERGO_GEMV_BENCH=1`.
"""

from __future__ import annotations

import inspect
import os
import sys
import time
import types
import unittest
from unittest import mock

from spark_ergo.vllm_plugin import dspark_dist_topk as dt

try:
    import torch
except ImportError:
    torch = None

_HAS_CUDA = torch is not None and torch.cuda.is_available()


def _need_torch(case: unittest.TestCase) -> None:
    if torch is None:
        case.skipTest("PyTorch is unavailable")


def _radix32(x: "torch.Tensor") -> "torch.Tensor":
    """Independent oracle: PyTorch CUDA topk's `TopKTypeConfig<float>::convert` on FP32."""
    i = x.float().view(torch.int32).long()
    key = torch.where(i < 0, ~i & 0xFFFFFFFF, i | 0x80000000)
    return key.masked_fill(x.float().isnan(), 0xFFFFFFFF)


def _stable_ref(full: "torch.Tensor", k: int) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Contract: CUDA radix order (-0.0 < +0.0, NaN first), lowest index first among ties."""
    idx = torch.sort(_radix32(full), dim=-1, descending=True, stable=True).indices[:, :k]
    return full.float().gather(1, idx), idx


def _dense(values: "torch.Tensor", idx: "torch.Tensor", vocab: int) -> "torch.Tensor":
    out = torch.full((values.shape[0], vocab), float("-inf"), dtype=torch.float32, device=values.device)
    return out.scatter_(1, idx, values.float())


def _simulate(full: "torch.Tensor", tp: int, shard_w: int, vocab: int, k: int):
    """Every rank's local stage, the all_gather layout, and the merge."""
    packed = [
        dt.local_topk_packed(full[:, r * shard_w:(r + 1) * shard_w], k,
                             max(0, min(shard_w, vocab - r * shard_w)))
        for r in range(tp)
    ]
    offsets = (torch.arange(tp, dtype=torch.int64, device=full.device) * shard_w).view(1, tp, 1)
    return dt.merge_candidates(torch.cat(packed, dim=-1), k, offsets, full.dtype)


def _specials(dtype: "torch.dtype") -> list[float]:
    info = torch.finfo(dtype)
    return [0.0, -0.0, float("inf"), float("-inf"), info.max, -info.max, info.tiny, -info.tiny,
            info.smallest_normal / 4, -info.smallest_normal / 4, 1.0, -1.0]


def _tie_heavy(rows: int, cols: int, dtype: "torch.dtype", seed: int, device: str = "cpu"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    full = (torch.randint(-48, 48, (rows, cols), generator=gen) / 8).to(dtype)
    specials = torch.tensor(_specials(dtype), dtype=dtype)
    pos = torch.randint(0, cols, (rows, len(specials)), generator=gen)
    full.scatter_(1, pos, specials.expand(rows, -1).contiguous())
    return full.to(device)


class TestPackRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        _need_torch(self)

    def test_every_16bit_pattern_and_column_round_trips(self) -> None:
        # Column c holds bit pattern c: all 65536 values (NaNs, -0.0, subnormals, +-inf,
        # +-max) at every column 0..65535, selected with k = shard_w.
        cols = torch.arange(-32768, 32768, dtype=torch.int32)
        bits = torch.cat((cols[32768:], cols[:32768])).to(torch.int16).view(1, -1)
        zero = torch.zeros((1, 1, 1), dtype=torch.int64)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                local = bits.view(dtype)
                packed = dt.local_topk_packed(local, 65536, 65536)
                self.assertEqual((packed.dtype, packed.shape), (torch.int32, (1, 65536)))
                # Layout: high 16 bits = raw value bits, low 16 bits = local column.
                col = (packed & 0xFFFF).long()
                self.assertTrue(torch.equal((packed >> 16).to(torch.int16), bits.gather(1, col)))
                values, ids = dt.merge_candidates(packed, 65536, zero, dtype)
                self.assertEqual(values.dtype, dtype)
                self.assertTrue(torch.equal(values.view(torch.int16), bits.gather(1, ids)))
                self.assertEqual(sorted(ids[0].tolist()), list(range(65536)))
                # Full CUDA radix order: NaNs first (lowest column first), +0.0 above -0.0.
                self.assertTrue(torch.equal(ids, _stable_ref(local, 65536)[1]))

    def test_specials_survive_bf16_and_fp16_to_fp32(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                vals = torch.tensor(_specials(dtype), dtype=dtype).view(1, -1)
                packed = dt.local_topk_packed(vals, vals.shape[1], vals.shape[1])
                out, ids = dt.merge_candidates(packed, vals.shape[1], torch.zeros((1, 1, 1), dtype=torch.int64), dtype)
                self.assertTrue(torch.equal(out.float().view(torch.int32),
                                            vals.gather(1, ids).float().view(torch.int32)))
                self.assertTrue(torch.equal(_dense(out, ids, vals.shape[1]).view(torch.int32),
                                            vals.float().view(torch.int32)))


class TestMergeOrder(unittest.TestCase):
    def setUp(self) -> None:
        _need_torch(self)

    def _merge(self, per_rank_values, per_rank_cols, shard_w, k, dtype=None):
        dtype = dtype or torch.bfloat16
        packed = [
            torch.add(torch.tensor([cols], dtype=torch.int32),
                      torch.tensor([vals], dtype=dtype).view(torch.int16).to(torch.int32), alpha=1 << 16)
            for vals, cols in zip(per_rank_values, per_rank_cols)
        ]
        tp = len(packed)
        offsets = (torch.arange(tp, dtype=torch.int64) * shard_w).view(1, tp, 1)
        return dt.merge_candidates(torch.cat(packed, dim=-1), k, offsets, dtype)

    def test_negative_zero_ranks_below_positive_zero_like_cuda_topk(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                values, ids = self._merge([[-0.0], [0.0]], [[0], [0]], 100, 1, dtype)
                self.assertEqual(ids.tolist(), [[100]])
                self.assertEqual(values.view(torch.int16).tolist(), [[0]])

    def test_nan_ranks_first_and_nans_tie_by_lowest_id(self) -> None:
        nan_neg = torch.tensor([-1], dtype=torch.int16).view(torch.bfloat16).item()
        values, ids = self._merge([[float("inf"), float("nan")], [nan_neg, 3.0]], [[1, 7], [2, 0]], 10, 2)
        self.assertEqual(ids.tolist(), [[7, 12]])

    def test_equal_values_lowest_global_id_first(self) -> None:
        values, ids = self._merge([[1.0, 2.0], [2.0, 1.0], [2.0, 5.0]], [[3, 9], [0, 1], [4, 8]], 16, 2)
        self.assertEqual(ids.tolist(), [[40, 9]])


class TestTP4Simulation(unittest.TestCase):
    def setUp(self) -> None:
        _need_torch(self)

    def _check(self, full, tp, shard_w, vocab, k) -> None:
        values, ids = _simulate(full, tp, shard_w, vocab, k)
        ref_v, ref_i = _stable_ref(full[:, :vocab], k)
        self.assertTrue(torch.equal(ids, ref_i))
        self.assertTrue(torch.equal(values.float().view(torch.int32), ref_v.view(torch.int32)))

    def test_ergo_vocab_tie_heavy_matches_stable_dense_topk(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                full = _tie_heavy(3, 262144, dtype, seed=1)
                self._check(full, 4, 65536, 262144, 4096)

    def test_padded_vocab_never_selects_padding(self) -> None:
        shard_w, vocab = 65024, 260000  # pad_vocab_size(260000, 64) / 4; rank 3 has 64928 valid
        full = _tie_heavy(2, 4 * shard_w, torch.bfloat16, seed=2)
        full[:, vocab:] = float("inf")  # garbage beyond org_vocab_size must lose to real -inf
        values, ids = _simulate(full, 4, shard_w, vocab, 4096)
        self.assertLess(int(ids.max()), vocab)
        self._check(full, 4, shard_w, vocab, 4096)
        # Fewer real columns than k on the last rank: 4 valid, k = 16.
        small = _tie_heavy(2, 4 * 32, torch.bfloat16, seed=3)
        small[:, 100:] = float("inf")
        self._check(small, 4, 32, 100, 16)

    def test_unique_values_match_plain_torch_topk(self) -> None:
        # Distinct finite bf16 values: torch.topk's own order is then fully defined.
        gen = torch.Generator().manual_seed(4)
        pool = torch.arange(0, 0x7F00, dtype=torch.int32)
        pool = torch.cat((pool, -32768 + pool[1:])).to(torch.int16).view(torch.bfloat16)
        full = torch.stack([pool[torch.randperm(pool.numel(), generator=gen)[:4096]] for _ in range(5)])
        values, ids = _simulate(full, 4, 1024, 4096, 256)
        ref_v, ref_i = full.float().topk(256, dim=-1)
        self.assertTrue(torch.equal(ids, ref_i))
        self.assertTrue(torch.equal(values.float(), ref_v))

    def test_tp2(self) -> None:
        full = _tie_heavy(4, 2 * 4096, torch.bfloat16, seed=5)
        self._check(full, 2, 4096, 2 * 4096, 512)


# ---- speculator stand-in -------------------------------------------------------------


class _FakeModel:
    """Ergo-shaped draft model: BF16 local shard, FP32 gathered logits, Ergo Markov bias."""

    def __init__(self, full_bf16, tp, shard_w, vocab, rank, rank_dim=4, seed=0, device="cpu"):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.full = full_bf16  # [max_rows, tp * shard_w], static (graph tests update in place)
        self.tp, self.shard_w, self.rank = tp, shard_w, rank
        self.logits_processor = types.SimpleNamespace(org_vocab_size=vocab, scale=1.0)
        self.lm_head = types.SimpleNamespace(tp_size=tp)
        self._draft_fp8_logits_dtype = torch.float32
        self.embed = torch.randn(vocab, rank_dim, generator=gen).to(device)
        self.w2 = torch.randn(vocab, rank_dim, generator=gen).to(device)

    def compute_draft_logits(self, hidden):
        return self.full[: hidden.shape[0], : self.logits_processor.org_vocab_size].float()

    def compute_draft_logits_local(self, hidden):
        r, w = self.rank, self.shard_w
        return self.full[: hidden.shape[0], r * w:(r + 1) * w].clone()

    def markov_embed(self, prev):
        return self.embed[prev]

    def apply_markov_bias_gathered(self, markov_embed, logits, values, index):
        # `ErgoDSparkExl3ForCausalLM.apply_markov_bias_gathered` (FP32 values path).
        weight = self.w2[index]
        delta = torch.bmm(weight, markov_embed.unsqueeze(-1)).squeeze(-1).to(values.dtype)
        return logits.scatter_(1, index, values + delta)

    def compute_confidence(self, hidden, embeds):
        return torch.sigmoid(hidden.float().sum(-1) + embeds.sum(-1))


class _FakeSpec:
    def __init__(self, model, max_num_reqs, n_spec, k, use_conf=False, device="cpu"):
        self.model = model
        self.max_num_reqs = max_num_reqs
        self.num_speculative_steps = n_spec
        self._draft_topk = k
        self.use_confidence_head = use_conf
        rows = max_num_reqs * n_spec
        vocab = model.logits_processor.org_vocab_size
        self.sample_indices = torch.arange(rows, device=device)
        self.sample_idx_mapping = torch.arange(rows, dtype=torch.int32, device=device)
        self.sample_pos = torch.arange(rows, dtype=torch.int64, device=device)
        self.input_buffers = types.SimpleNamespace(input_ids=torch.arange(rows, device=device) % vocab)
        self._anchor_idx = torch.arange(max_num_reqs, device=device) * n_spec
        self.draft_tokens = torch.zeros(max_num_reqs, n_spec, dtype=torch.int64, device=device)
        self.draft_token_confidence_probs = torch.zeros(max_num_reqs, n_spec, device=device)
        self.rec = torch.zeros(max_num_reqs, n_spec, vocab, device=device)

    def _markov_step(self, prev, draft_hidden, state):
        return self.model.markov_embed(prev), None

    def _sample_logits(self, logits, idx_map, sample_pos, step):
        self.rec[: logits.shape[0], step].copy_(logits)
        return logits.argmax(dim=-1)

    # Verbatim stock `DSparkSpeculator._sample_sequential_topk` from the Ergo image.
    def _sample_sequential_topk(self, num_reqs, head_hidden):
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
        state = None
        for i in range(n_spec):
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed, base_logits[:, i], base_values[:, i], draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i
        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden, torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, n_spec)


def _patched_cls():
    cls = type("PatchedSpec", (_FakeSpec,), {})
    assert dt.install_dspark_dist_topk_patch(cls)
    return cls


def _unique_full(rows, cols, seed, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    pool = torch.arange(0, 0x7F00, dtype=torch.int32)
    pool = torch.cat((pool, -32768 + pool[1:])).to(torch.int16).view(torch.bfloat16)
    return torch.stack([pool[torch.randperm(pool.numel(), generator=gen)[:cols]] for _ in range(rows)]).to(device)


class _Ring:
    """Rank `rank` of a simulated TP group: the other ranks' packed shards are precomputed."""

    def __init__(self, model, tp, rank, k):
        self.model, self.tp, self.rank, self.k = model, tp, rank, k

    def all_gather(self, x):
        m, w, vocab = self.model, self.model.shard_w, self.model.logits_processor.org_vocab_size
        parts = []
        for r in range(self.tp):
            if r == self.rank:
                parts.append(x)
            else:
                shard = m.full[: x.shape[0], r * w:(r + 1) * w]
                parts.append(dt.local_topk_packed(shard, self.k, max(0, min(w, vocab - r * w))))
        return torch.cat(parts, dim=-1)

    def patches(self):
        return (mock.patch.object(dt, "_tp_info", return_value=(self.tp, self.rank)),
                mock.patch.object(dt, "_all_gather", side_effect=self.all_gather))


class TestPatchedMethodParity(unittest.TestCase):
    TP, W, VOCAB, K, N_SPEC, MAX_REQS = 4, 256, 1000, 64, 7, 8

    def setUp(self) -> None:
        _need_torch(self)

    def _pair(self, seed, rank, use_conf=False):
        full = _unique_full(self.MAX_REQS * self.N_SPEC, self.TP * self.W, seed)
        full[:, self.VOCAB:] = float("inf")  # padding garbage
        stock = _FakeSpec(_FakeModel(full, self.TP, self.W, self.VOCAB, rank, seed=seed),
                          self.MAX_REQS, self.N_SPEC, self.K, use_conf)
        cls = _patched_cls()
        dist = cls(_FakeModel(full, self.TP, self.W, self.VOCAB, rank, seed=seed),
                   self.MAX_REQS, self.N_SPEC, self.K, use_conf)
        return stock, dist

    def _run_both(self, stock, dist, rank, num_reqs):
        hidden = torch.randn(self.MAX_REQS * self.N_SPEC, 8)
        stock._sample_sequential_topk(num_reqs, hidden)
        ring = _Ring(dist.model, self.TP, rank, self.K)
        p1, p2 = ring.patches()
        with p1, p2:
            dist._sample_sequential_topk(num_reqs, hidden)
        n = num_reqs
        self.assertTrue(torch.equal(stock.rec[:n].view(torch.int32), dist.rec[:n].view(torch.int32)))
        self.assertTrue(torch.equal(stock.draft_tokens[:n], dist.draft_tokens[:n]))
        self.assertTrue(torch.equal(stock.draft_token_confidence_probs[:n],
                                    dist.draft_token_confidence_probs[:n]))

    def test_matches_stock_on_every_rank_with_confidence_head(self) -> None:
        for rank in (0, 3):
            for use_conf in (False, True):
                with self.subTest(rank=rank, use_conf=use_conf):
                    stock, dist = self._pair(seed=10 + rank, rank=rank, use_conf=use_conf)
                    self._run_both(stock, dist, rank, num_reqs=4)

    def test_persistent_neg_inf_buffer_invariant_back_to_back(self) -> None:
        stock, dist = self._pair(seed=20, rank=1)
        for step, num_reqs in enumerate((8, 1, 4, 8, 2)):
            with self.subTest(step=step, num_reqs=num_reqs):
                # Fresh logits each step: different draft_indices touch different columns.
                fresh = _unique_full(*stock.model.full.shape, seed=100 + step)
                fresh[:, self.VOCAB:] = float("inf")
                stock.model.full.copy_(fresh)
                self._run_both(stock, dist, 1, num_reqs)
                buf = getattr(dist, dt._PLAN_ATTR).neg_inf_buf
                self.assertEqual(tuple(buf.shape), (self.MAX_REQS, self.N_SPEC, self.VOCAB))
                self.assertTrue(bool(torch.isneginf(buf).all()))

    def test_restore_runs_when_the_markov_loop_raises(self) -> None:
        stock, dist = self._pair(seed=30, rank=0)
        self._run_both(stock, dist, 0, 2)
        ring = _Ring(dist.model, self.TP, 0, self.K)
        p1, p2 = ring.patches()
        calls = []

        def boom(*args):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("boom")
            return _FakeSpec._sample_logits(dist, *args)

        with p1, p2, mock.patch.object(dist, "_sample_logits", side_effect=boom):
            with self.assertRaises(RuntimeError):
                dist._sample_sequential_topk(8, torch.randn(56, 8))
        self.assertTrue(bool(torch.isneginf(getattr(dist, dt._PLAN_ATTR).neg_inf_buf).all()))

    def test_persist_knob_off_uses_per_step_full(self) -> None:
        with mock.patch.dict(os.environ, {dt.PERSIST_FLAG: "0"}):
            stock, dist = self._pair(seed=40, rank=2)
            self._run_both(stock, dist, 2, 3)
        self.assertIsNone(getattr(dist, dt._PLAN_ATTR).neg_inf_buf)


class TestEligibility(unittest.TestCase):
    def setUp(self) -> None:
        _need_torch(self)

    def _spec(self, tp=4, w=256, vocab=1000, k=64, dtype=None, drop_local=False):
        full = _tie_heavy(14, tp * w, dtype or torch.bfloat16, seed=1)
        calls = []

        def counting_stock(self, num_reqs, head_hidden):
            calls.append(num_reqs)
            return _FakeSpec._sample_sequential_topk(self, num_reqs, head_hidden)

        cls = type("CountingSpec", (_FakeSpec,), {"_sample_sequential_topk": counting_stock})
        self.assertTrue(dt.install_dspark_dist_topk_patch(cls))
        spec = cls(_FakeModel(full, tp, w, vocab, 0), 2, 7, k)
        if drop_local:
            spec.model = types.SimpleNamespace(**{
                n: getattr(spec.model, n) for n in (
                    "compute_draft_logits", "markov_embed", "apply_markov_bias_gathered",
                    "logits_processor", "lm_head", "embed")})
        return spec, calls, tp

    def test_fallbacks_call_stock_once_and_cache_the_decision(self) -> None:
        cases = {
            "tp=1": dict(tp=1, w=1024),
            "shard_w>65536": dict(tp=2, w=65537, vocab=2 * 65537, k=8),
            "k>shard_w": dict(k=257),
            "fp32 local": dict(dtype=torch.float32),
            "no compute_draft_logits_local": dict(drop_local=True),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                spec, calls, tp = self._spec(**kwargs)
                with mock.patch.object(dt, "_tp_info", return_value=(tp, 0)), \
                        mock.patch.object(dt, "_all_gather", side_effect=AssertionError("gathered")):
                    spec._sample_sequential_topk(2, torch.randn(14, 8))
                    spec._sample_sequential_topk(1, torch.randn(14, 8))
                self.assertEqual(calls, [2, 1])
                self.assertIs(getattr(spec, dt._PLAN_ATTR), False)

    def test_flag_default_off(self) -> None:
        self.assertEqual(dt.FLAG, "SPARK_ERGO_DSPARK_DIST_TOPK")
        self.assertFalse(dt.enabled({}))
        self.assertFalse(dt.enabled({dt.FLAG: "0"}))
        self.assertTrue(dt.enabled({dt.FLAG: "1"}))


class TestWiring(unittest.TestCase):
    def test_register_helper_patches_only_when_flag_on_and_is_idempotent(self) -> None:
        from spark_ergo import vllm_plugin

        orig = lambda self, num_reqs, head_hidden: "stock"  # noqa: E731
        cls = type("DSparkSpeculator", (), {"_sample_sequential_topk": orig})
        mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dspark.speculator")
        mod.DSparkSpeculator = cls
        with mock.patch.dict(sys.modules, {mod.__name__: mod}):
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertFalse(vllm_plugin._install_dspark_dist_topk_patch())
            self.assertIs(cls._sample_sequential_topk, orig)
            with mock.patch.dict(os.environ, {dt.FLAG: "1"}):
                self.assertTrue(vllm_plugin._install_dspark_dist_topk_patch())
                patched = cls._sample_sequential_topk
                self.assertTrue(patched._spark_ergo_dist_topk)
                self.assertIs(patched._spark_ergo_orig, orig)
                self.assertTrue(vllm_plugin._install_dspark_dist_topk_patch())
                self.assertIs(cls._sample_sequential_topk, patched)
        self.assertIn("_install_dspark_dist_topk_patch()", inspect.getsource(vllm_plugin.register))

    def test_install_without_vllm_is_a_noop(self) -> None:
        with mock.patch.dict(sys.modules, {"vllm.v1.worker.gpu.spec_decode.dspark.speculator": None}):
            self.assertFalse(dt.install_dspark_dist_topk_patch())


@unittest.skipUnless(_HAS_CUDA, "CUDA is unavailable")
class TestDistTopkCuda(unittest.TestCase):
    V, K, TP = 262144, 4096, 4

    def test_parity_vs_dense_cuda_topk_at_ergo_shapes(self) -> None:
        # Tie-heavy BF16 exercises the k-th boundary rule of CUDA topk itself.
        for m in (7, 28, 56):
            with self.subTest(m=m):
                full = _tie_heavy(m, self.V, torch.bfloat16, seed=m, device="cuda")
                values, ids = _simulate(full, self.TP, self.V // self.TP, self.V, self.K)
                ref_v, ref_i = full.float().topk(self.K, dim=-1)
                self.assertTrue(torch.equal(_dense(values, ids, self.V).view(torch.int32),
                                            _dense(ref_v, ref_i, self.V).view(torch.int32)))
                self.assertTrue(torch.equal(values.float(), ref_v))
                sv, si = _stable_ref(full, self.K)
                self.assertTrue(torch.equal(ids, si))

    def test_cuda_graph_replay_matches_eager_stock(self) -> None:
        tp, w, vocab, k, n_spec, max_reqs = 4, 65536, 262144, 4096, 7, 8
        full = _tie_heavy(max_reqs * n_spec, tp * w, torch.bfloat16, seed=1, device="cuda")
        model = _FakeModel(full, tp, w, vocab, rank=2, device="cuda")
        stock = _FakeSpec(_FakeModel(full, tp, w, vocab, 2, device="cuda"), max_reqs, n_spec, k, device="cuda")
        dist = _patched_cls()(model, max_reqs, n_spec, k, device="cuda")
        hidden = torch.randn(max_reqs * n_spec, 8, device="cuda")
        others = torch.zeros(tp, max_reqs * n_spec, k, dtype=torch.int32, device="cuda")

        def refresh_others():
            for r in range(tp):
                if r != 2:
                    others[r].copy_(dt.local_topk_packed(full[:, r * w:(r + 1) * w], k, w))

        def gather(x):
            m = x.shape[0]
            return torch.cat([x if r == 2 else others[r, :m] for r in range(tp)], dim=-1)

        with mock.patch.object(dt, "_tp_info", return_value=(tp, 2)), \
                mock.patch.object(dt, "_all_gather", side_effect=gather):
            refresh_others()
            dist._sample_sequential_topk(max_reqs, hidden)  # eager: builds the plan
            graphs = {}
            for n in (1, 4, 8):
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    dist._sample_sequential_topk(n, hidden)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    dist._sample_sequential_topk(n, hidden)
                graphs[n] = g
            for seed, n in ((2, 1), (3, 4), (4, 8), (5, 4)):
                with self.subTest(seed=seed, n=n):
                    full.copy_(_tie_heavy(*full.shape, torch.bfloat16, seed=seed, device="cuda"))
                    refresh_others()
                    graphs[n].replay()
                    torch.cuda.synchronize()
                    stock._sample_sequential_topk(n, hidden)
                    self.assertTrue(torch.equal(stock.rec[:n].view(torch.int32), dist.rec[:n].view(torch.int32)))
                    self.assertTrue(torch.equal(stock.draft_tokens[:n], dist.draft_tokens[:n]))
                    buf = getattr(dist, dt._PLAN_ATTR).neg_inf_buf
                    self.assertTrue(bool(torch.isneginf(buf).all()))

    def test_real_gumbel_sample_leaves_neg_inf_rows_untouched(self) -> None:
        # The persistent buffer relies on `_sample_logits` writing nothing but the
        # logits cache. Check vLLM's own sampler when it is importable.
        try:
            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        except Exception:
            self.skipTest("vLLM gumbel_sample is unavailable")
        n, vocab = 4, 262144
        logits = torch.full((n, vocab), float("-inf"), device="cuda")
        logits[:, :4096] = torch.randn(n, 4096, device="cuda")
        before = logits.clone()
        for temp in (0.0, 0.7):
            gumbel_sample(logits, torch.arange(n, dtype=torch.int32, device="cuda"),
                          torch.full((n,), temp, device="cuda"),
                          torch.arange(n, dtype=torch.int64, device="cuda"),
                          torch.zeros(n, dtype=torch.int64, device="cuda"),
                          apply_temperature=True, is_drafting=True)
            self.assertTrue(torch.equal(logits, before))

    @unittest.skipUnless(os.environ.get("SPARK_ERGO_GEMV_BENCH") == "1", "SPARK_ERGO_GEMV_BENCH!=1")
    def test_microbench_stock_vs_dist(self) -> None:
        w = self.V // self.TP

        def timed(fn, iters=50):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / iters * 1e3

        for m in (7, 28, 56):
            full = _tie_heavy(m, self.V, torch.bfloat16, seed=m, device="cuda")
            local = full[:, :w].contiguous()
            remote = dt.local_topk_packed(local, self.K, w).repeat(1, self.TP - 1)
            offsets = (torch.arange(self.TP, device="cuda", dtype=torch.int64) * w).view(1, self.TP, 1)

            def stock():
                logits = full.float()  # gather output -> FP32 cast
                logits.topk(self.K, dim=-1)
                logits.fill_(float("-inf"))

            def dist():
                packed = dt.local_topk_packed(local, self.K, w)
                dt.merge_candidates(torch.cat((packed, remote), dim=-1), self.K, offsets, torch.bfloat16)

            s, d = timed(stock), timed(dist)
            print(f"\n[dist-topk bench] M={m}: stock {s:.3f} ms (no gather), dist {d:.3f} ms "
                  f"(no gather), gather bytes/rank {m * self.V // self.TP * 2} -> {m * self.K * 4}")


if __name__ == "__main__":
    unittest.main()
