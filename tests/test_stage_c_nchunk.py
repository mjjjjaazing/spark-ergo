"""N-chunk prefill: planner, cost and memory models, multi-request split plan and host-qsl stash (stdlib), then the
N-chunk Stage C forward and the tensor metadata split on CPU torch fakes (skipped when torch is not installed)."""

from __future__ import annotations

import bisect
import contextlib
import dataclasses
import functools
import importlib
import io
import itertools
import os
import random
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

from spark_ergo.vllm_plugin import grouped_prefill as gp
from spark_ergo.vllm_plugin import stage_c_nchunk as nc

ON = {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "1"}


def plan_bounds(num_tokens: int, env: dict) -> list[tuple[int, int]]:
    """`_micro_chunk_plan` as wired: the balanced `micro_chunk` when the planner is on."""
    return [(lo, hi) for lo, hi, _, _ in gp._micro_chunk_plan(num_tokens, nc.balanced_micro_chunk(num_tokens, env), 0)]


class TestBalancedPlanner(unittest.TestCase):
    def test_spec_examples(self) -> None:
        self.assertEqual(nc.balanced_bounds(5175, 2), [(0, 2592), (2592, 5175)])
        self.assertEqual(nc.chunk_sizes(nc.balanced_bounds(8192, 4)), [2048] * 4)
        self.assertEqual(nc.chunk_sizes(nc.balanced_bounds(8192, 3)), [2736, 2736, 2720])
        for t, n, want in ((5175, 2, [2592, 2583]), (8192, 3, [2736, 2736, 2720]), (8192, 4, [2048] * 4)):
            env = {**ON, "SPARK_ERGO_PREFILL_NUM_CHUNKS": str(n)}
            self.assertEqual(nc.chunk_sizes(plan_bounds(t, env)), want)

    def test_off_keeps_legacy_plan(self) -> None:
        self.assertIsNone(nc.balanced_micro_chunk(8192, {}))
        self.assertIsNone(nc.balanced_micro_chunk(8192, {"SPARK_ERGO_PREFILL_BALANCED_CHUNKS": "0"}))
        # Legacy mc=4096 on the 5.2K benchmark: the 3.8:1 split the planner removes.
        legacy = [(lo, hi) for lo, hi, _, _ in gp._micro_chunk_plan(5175, 4096, 0)]
        self.assertEqual(legacy, [(0, 4096), (4096, 5175)])

    def test_auto_chunk_counts(self) -> None:
        profile = {**ON, "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "4096"}
        model_cap = {**ON, "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": str(nc.MODEL_CAP)}
        for env, want in (
            (profile, {1500: 1, 2048: 2, 4096: 2, 5175: 2, 8192: 2, 16384: 4}),
            (model_cap, {2048: 2, 4096: 2, 5175: 2, 8192: 3, 12288: 4, 16384: 5}),
            (ON, {8192: 3, 16384: 5}),  # cap defaults to MODEL_CAP
        ):
            for t, n in want.items():
                with self.subTest(env=env, T=t):
                    self.assertEqual(len(plan_bounds(t, env)), n)

    def test_forced_count_keeps_min_chunk(self) -> None:
        env = {**ON, "SPARK_ERGO_PREFILL_NUM_CHUNKS": "4"}
        self.assertEqual(len(plan_bounds(3000, env)), 2)  # 4 chunks would be < 1024 rows
        self.assertEqual(len(plan_bounds(1500, env)), 1)
        self.assertEqual(len(plan_bounds(1500, {**env, "SPARK_ERGO_PREFILL_MIN_CHUNK_TOKENS": "256"})), 4)

    def test_every_plan_is_balanced_aligned_and_exact(self) -> None:
        for cap, forced in ((4096, 0), (3456, 0), (2048, 0), (4096, 3), (4096, 4)):
            env = {**ON, "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": str(cap), "SPARK_ERGO_PREFILL_NUM_CHUNKS": str(forced)}
            for t in range(2048, 16385, 37):
                bounds = plan_bounds(t, env)
                n = nc.plan_num_chunks(t, num_chunks=forced, cap=cap)
                sizes = nc.chunk_sizes(bounds)
                with self.subTest(cap=cap, forced=forced, T=t):
                    self.assertEqual(len(bounds), n)
                    self.assertEqual((bounds[0][0], bounds[-1][1]), (0, t))
                    self.assertTrue(all(a[1] == b[0] and a[1] % nc.ALIGN == 0 for a, b in zip(bounds, bounds[1:])))
                    self.assertLess(max(sizes) - min(sizes), nc.ALIGN * n)
                    self.assertGreaterEqual(min(sizes), nc.DEFAULT_MIN_CHUNK - nc.ALIGN * n)


class TestCostModel(unittest.TestCase):
    def test_expected_segments(self) -> None:
        self.assertAlmostEqual(nc.expected_segments(2048), 256.0, places=3)  # mu = 64: one segment per expert
        self.assertAlmostEqual(nc.expected_segments(4096), 378.0, delta=1.0)  # mu = 128: ~48% spill
        seq = [nc.expected_segments(c) for c in range(256, 16385, 256)]
        self.assertEqual(seq, sorted(seq))

    def test_calibration_reproduces_wave0(self) -> None:
        self.assertAlmostEqual(nc.calibrate(), nc.MODEL.comm_stretch, delta=1e-3)
        r = nc.simulate_prefill([4096, 4096])
        self.assertAlmostEqual(r["exposed"], nc.WAVE0_EXPOSED_MS, delta=1.0)

    def test_model_claims(self) -> None:
        def wall(t, n, **kw):
            return nc.simulate_prefill(nc.chunk_sizes(nc.balanced_bounds(t, n)), **kw)["wall"]

        rows = {(r["T"], r["plan"]): r for r in nc.crossover_rows()}
        # T=8192: N=3 beats N=2 for any segment cost; N=4 only below ~23 us/segment.
        self.assertLess(wall(8192, 3), 0.9 * wall(8192, 2))
        self.assertLess(rows[8192, "N=3"]["segments_per_layer"], 1.02 * rows[8192, "N=2"]["segments_per_layer"])
        self.assertIsNone(nc.break_even_segment_ms(8192, 2, 3))
        self.assertAlmostEqual(nc.break_even_segment_ms(8192, 3, 4), 0.0234, delta=0.001)
        # Interleaving attention_h / MoE_h queues each wo AllReduce behind the previous ring on the FIFO comm stream.
        self.assertGreater(wall(8192, 3, order="interleaved"), 1.3 * wall(8192, 3))
        # T=5175: the balanced split beats the legacy 4096 + 1079.
        self.assertLess(rows[5175, "N=2"]["wall_ms"], 0.85 * rows[5175, "legacy-4096"]["wall_ms"])
        # T=16384 with legacy mc=4096 has 4 chunks, so today's Stage B/C is off: slower per token than two 8K forwards.
        self.assertFalse(rows[16384, "legacy-4096"]["stage_c"])
        self.assertLess(rows[16384, "legacy-4096"]["tok_s"], rows[8192, "N=2"]["tok_s"])
        best16 = min((r for r in rows.values() if r["T"] == 16384), key=lambda r: r["wall_ms"])
        self.assertEqual(best16["plan"], "N=5")


class TestMemoryAudit(unittest.TestCase):
    def test_buffers(self) -> None:
        a = nc.memory_audit(8192, 4096, drop_pending=False)
        self.assertEqual(a["ws.pack_buf"], 2 * 4096 * 9 * 8448)
        self.assertEqual(a["ws.rot_fp8"], 8 * 4096 * 8192)
        self.assertEqual(nc.memory_audit(8192, 4096, shared_rot=True)["ws.rot_fp8"], 4096 * 8192)
        th = 8192 * 8192
        self.assertEqual(a["act.stage_c"] - nc.memory_audit(8192, 4096)["act.stage_c"], 6 * th)
        self.assertEqual(a["act.aux_hidden"], 5 * 2 * th)
        self.assertEqual(a["total"], a["workspaces"] + a["activations"])

    def test_16k_deltas(self) -> None:
        now = nc.memory_audit(8192, 4096, drop_pending=False)["total"]
        delta = {
            key: nc.memory_audit(16384, mc, drop_pending=drop, shared_rot=shared)["total"] - now
            for key, (mc, drop, shared) in {
                "mc4096": (4096, True, False), "mc4096_shared": (4096, True, True),
                "mc8192_today": (8192, False, False), "mc3280": (3280, True, False),
            }.items()
        }
        # Exact MiB (binary fractions): workspaces + Stage C peak + 5 aux states, vs today's T=8192 mc=4096 footprint.
        self.assertEqual(delta["mc4096"], 1536 * nc.MIB)
        self.assertEqual(delta["mc4096_shared"], 1311.890625 * nc.MIB)
        self.assertEqual(delta["mc8192_today"], 3293.5 * nc.MIB)
        self.assertLess(delta["mc3280"], delta["mc4096"])


def key_limits(host_qsl, seq_lens, rows):
    """(request, last visible key position) per global row of a causal packed batch."""
    out = []
    for i in rows:
        r = bisect.bisect_right(host_qsl, i) - 1
        out.append((r, seq_lens[r] - (host_qsl[r + 1] - host_qsl[r]) + (i - host_qsl[r])))
    return out


def mirror_part(host_qsl, seq_lens, s):
    """The tensor split's formulas on host ints: clamped qsl slice, trimmed last seq_len."""
    qsl = [min(max(v - s.lo, 0), s.hi - s.lo) for v in host_qsl[s.r0:s.r1 + 2]]
    lens = list(seq_lens[s.r0:s.r1 + 1])
    lens[-1] -= s.trim
    return qsl, lens


class TestMetadataSplitPlan(unittest.TestCase):
    MIXED = (0, 8, 16, 24, 3024, 8024)  # 3 decode requests x 8 rows, prefills of 3000 and 5000 rows

    def test_single_request(self) -> None:
        specs = nc.plan_metadata_split((0, 8192), nc.balanced_bounds(8192, 3))
        self.assertEqual([(s.r0, s.r1, s.max_query_len, s.trim) for s in specs],
                         [(0, 0, 2736, 5456), (0, 0, 2736, 2720), (0, 0, 2720, 0)])

    def test_request_boundary_and_intra_request_cuts(self) -> None:
        boundary = nc.plan_metadata_split(self.MIXED, [(0, 3024), (3024, 8024)])
        self.assertEqual([(s.r0, s.r1, s.max_query_len, s.trim) for s in boundary], [(0, 3, 3000, 0), (4, 4, 5000, 0)])
        intra = nc.plan_metadata_split(self.MIXED, nc.balanced_bounds(8024, 2))  # cut 4016: row 992 of request 4
        self.assertEqual([(s.r0, s.r1, s.max_query_len, s.trim) for s in intra], [(0, 4, 3000, 4008), (4, 4, 4008, 0)])

    def test_fail_closed(self) -> None:
        cases = {
            "cut off the q-block grid": ((0, 5, 3005, 8005), [(0, 4000), (4000, 8005)]),
            "decode-only part (3D kernel)": ((0, 8, 16, 4016), [(0, 16), (16, 4016)]),
            "bounds do not cover T": ((0, 8192), [(0, 4096)]),
            "gap between bounds": ((0, 8192), [(0, 4096), (4112, 8192)]),
            "empty chunk": ((0, 8192), [(0, 0), (0, 8192)]),
            "qsl not from 0": ((8, 8192), [(0, 8192)]),
        }
        for name, (host, bounds) in cases.items():
            with self.subTest(name):
                self.assertIsNone(nc.plan_metadata_split(host, bounds))

    def test_every_row_keeps_its_keys(self) -> None:
        rng = random.Random(7)
        checked = 0
        for _ in range(300):
            qlens = [8] * rng.randrange(0, 5) + [8 * rng.randrange(2, 400) for _ in range(rng.randrange(1, 4))]
            rng.shuffle(qlens)
            host = tuple(itertools.accumulate(qlens, initial=0))
            seq = [q + rng.randrange(0, 5000) for q in qlens]
            t = host[-1]
            n = rng.randrange(2, 5)
            bounds = nc.balanced_bounds(t, n)
            specs = nc.plan_metadata_split(host, bounds)
            if specs is None:
                continue
            checked += 1
            want = key_limits(host, seq, range(t))
            got = []
            for s in specs:
                qsl, lens = mirror_part(host, seq, s)
                for (r, limit) in key_limits(tuple(qsl), lens, range(s.hi - s.lo)):
                    got.append((s.r0 + r, limit))
            self.assertEqual(got, want)
        self.assertGreater(checked, 200)


@dataclasses.dataclass
class _Meta:
    query_start_loc: object
    max_query_len: int


class TestHostQslStash(unittest.TestCase):
    def test_stash_wraps_build_once(self) -> None:
        class Builder:
            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                return _Meta(common_attn_metadata.query_start_loc, 4)

        common = SimpleNamespace(query_start_loc="gpu", query_start_loc_cpu=(0, 4, 8))
        self.assertTrue(nc.install_host_qsl_stash(Builder))
        self.assertTrue(nc.install_host_qsl_stash(Builder))
        self.assertEqual(Builder().build(0, common).query_start_loc_cpu, (0, 4, 8))
        self.assertEqual(Builder().build(common_prefix_len=0, common_attn_metadata=common).query_start_loc_cpu,
                         (0, 4, 8))
        self.assertFalse(hasattr(Builder().build(0, SimpleNamespace(query_start_loc="gpu")), "query_start_loc_cpu"))


# ---- torch: N-chunk Stage C forward on the Stage C CPU fakes -------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
overlap = importlib.import_module("test_prefill_overlap")  # its TestCase stays out of this module's namespace


class TestNChunkStageC(unittest.TestCase):
    """Bit-exact N-chunk Stage C against the sequential model, reusing `test_prefill_overlap`'s fake runtime."""

    fake_runtime = overlap.TestPrefillOverlap.fake_runtime
    parts = overlap.TestPrefillOverlap.parts
    make_model = overlap.TestPrefillOverlap.make_model
    model_forward = overlap.TestPrefillOverlap.model_forward
    assert_same = overlap.TestPrefillOverlap.assert_same
    run_pair = overlap.TestPrefillOverlap.run_pair

    def setUp(self) -> None:
        self.torch, self.em, self.gp = overlap._modules(self)
        # stage_c_nchunk imports ergo_exl3_model lazily; with stubbed vLLM it is not left in sys.modules.
        key = "spark_ergo.vllm_plugin.ergo_exl3_model"
        if sys.modules.get(key) is not self.em:
            prev = sys.modules.get(key)
            sys.modules[key] = self.em
            self.addCleanup(lambda: sys.modules.pop(key) if prev is None else sys.modules.__setitem__(key, prev))
        self.nchunk = True

    def install_model(self, model, rn_op=None) -> dict:
        with mock.patch.object(self.em, "_residual_norm_out_op", return_value=rn_op):
            self.assertEqual(self.em._install_wo_overlap(model.layers, model), len(model.layers) - 1)
        if self.nchunk:
            for layer in model.layers[1:]:
                layer.forward = functools.partial(nc.stage_c_nchunk_forward, *layer.forward.args)
        return model.layers[1].forward.args[3]

    @staticmethod
    def attention_rows(log, i: int) -> list[str]:
        return [e for e in log if e.startswith(f"main:attn.{i}[")]

    @staticmethod
    def deferred_layers(log, num_layers: int = 5) -> list[int]:
        """MoE layers whose pipelined MoE never joined the side streams (a join ends in main:wait_stream(add))."""
        starts = [next(i for i, e in enumerate(log) if e.startswith(f"main:attn.{n}[")) for n in range(1, num_layers)]
        ends = starts[1:] + [len(log)]
        return [n for n, (a, b) in enumerate(zip(starts, ends), 1) if "main:wait_stream(add)" not in log[a:b]]

    def test_two_chunks_match_legacy_schedule(self) -> None:
        logs = []
        for nchunk in (False, True):
            self.nchunk = nchunk
            with contextlib.redirect_stdout(io.StringIO()):
                log, *_ = self.run_pair(aux=(3,))
            logs.append(log)
        self.assertEqual(logs[0], logs[1])

    def test_three_and_four_chunks_match_sequential_model(self) -> None:
        cases = [(192, 64, [64] * 3), (192, 48, [48] * 4), (112, 32, [32, 32, 32, 16])]
        for num_tokens, mc, sizes in cases:
            for aux in ((), (3,)):
                for rn_op in (None, overlap._fake_residual_norm_op):
                    env = {"SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": str(mc)}
                    with self.subTest(T=num_tokens, mc=mc, aux=aux, rn_op=rn_op is not None), \
                            contextlib.redirect_stdout(io.StringIO()):
                        log, model, fc, state = self.run_pair(
                            rn_op, aux, patch=lambda: mock.patch.dict(os.environ, env), num_tokens=num_tokens
                        )
                        for i in range(1, 5):
                            self.assertEqual(self.attention_rows(log, i), [f"main:attn.{i}[{n}]" for n in sizes])
                        self.assertEqual(self.deferred_layers(log), [i for i in range(1, 4) if i + 1 not in aux])
                        self.assertIsNone(state["pending"])
                        self.assertIsInstance(fc.attn_metadata, dict)

    def test_tail_chunk_on_split_k_kernel_falls_back(self) -> None:
        """A last chunk of <= 8 rows would run vLLM's split-K (3D) attention kernel, so Stage C stays off (exact)."""
        env = {"SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "32"}  # T=100 -> 32, 32, 32, 4
        with contextlib.redirect_stdout(io.StringIO()):
            log, *_ = self.run_pair(patch=lambda: mock.patch.dict(os.environ, env), num_tokens=100)
        for i in range(1, 5):
            self.assertEqual(self.attention_rows(log, i), [f"main:attn.{i}[100]"])
        self.assertEqual(self.deferred_layers(log), [])

    def test_balanced_planner_wiring(self) -> None:
        orig = gp._micro_chunk_plan

        def wired(num_tokens, micro_chunk, rank, world_size=4):
            if micro_chunk is None:
                micro_chunk = nc.balanced_micro_chunk(num_tokens)
            return orig(num_tokens, micro_chunk, rank, world_size)

        env = {**ON, "SPARK_ERGO_PREFILL_NUM_CHUNKS": "3", "SPARK_ERGO_PREFILL_MIN_CHUNK_TOKENS": "16"}

        @contextlib.contextmanager
        def patch():
            with mock.patch.dict(os.environ, env), mock.patch.object(gp, "_micro_chunk_plan", wired):
                yield

        with contextlib.redirect_stdout(io.StringIO()):
            log, *_ = self.run_pair(patch=patch, num_tokens=240)
        self.assertEqual(self.attention_rows(log, 2), ["main:attn.2[80]"] * 3)

    def test_previous_tail_released_before_moe(self) -> None:
        """The N-chunk forward drops the previous layer's MoE output and mid residual before its own MoE."""
        em = self.em
        real = em._moe_and_post_ffn_norm
        for nchunk, expect_alive in ((True, False), (False, True)):
            self.nchunk = nchunk
            refs: list = []
            alive: list[bool] = []

            def spy(*args, **kwargs):
                if refs:
                    alive.append(any(r() is not None for r in refs[-1]))
                out = real(*args, **kwargs)
                pend = out[2]
                refs.append([weakref.ref(pend.ffn_out), weakref.ref(pend.mid_residual)] if pend is not None else [])
                return out

            with self.subTest(nchunk=nchunk), contextlib.redirect_stdout(io.StringIO()):
                self.run_pair(patch=lambda: mock.patch.object(em, "_moe_and_post_ffn_norm", spy))
                self.assertEqual(alive[:2], [expect_alive] * 2)  # layers 2 and 3 enter their MoE after a deferral


# ---- torch: multi-request metadata split against a paged causal attention reference ---------------------------------

BLK, DH, HID = 16, 32, 16


@dataclasses.dataclass
class Meta:
    """TritonAttentionMetadata fields the split reads or must leave alone (plus the stashed host qsl)."""

    num_actual_tokens: int
    max_query_len: int
    query_start_loc: object
    max_seq_len: int
    seq_lens: object
    block_table: object
    slot_mapping: object
    causal: object = True
    use_cascade: bool = False
    scheduler_metadata: object = None
    mm_prefix_range: object = None
    rswa_prefix_lens: object = None


class TestMultiRequestSplit(unittest.TestCase):
    REQUESTS = [(40, 8), (17, 8), (0, 160), (37, 120)]  # (context, new rows): 2 decode + 2 prefill, host qsl ends 296

    def setUp(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        self.torch = torch

    def batch(self, device="cpu", seed=0):
        torch = self.torch
        gen = torch.Generator().manual_seed(seed)
        lens = [c + q for c, q in self.REQUESTS]
        per = max(-(-s // BLK) for s in lens)
        nblocks = per * len(lens) + 4
        table = torch.randperm(nblocks, generator=gen)[: per * len(lens)].view(len(lens), per).to(torch.int32)
        host = [0]
        slots = []
        for r, (ctx, q) in enumerate(self.REQUESTS):
            host.append(host[-1] + q)
            pos = torch.arange(ctx, ctx + q)
            slots.append(table[r, pos // BLK].long() * BLK + pos % BLK)
        t = host[-1]
        meta = Meta(
            num_actual_tokens=t, max_query_len=max(q for _, q in self.REQUESTS),
            query_start_loc=torch.tensor(host, dtype=torch.int32, device=device), max_seq_len=max(lens),
            seq_lens=torch.tensor(lens, dtype=torch.int32, device=device), block_table=table.to(device),
            slot_mapping=torch.cat(slots).to(device),
        )
        meta.query_start_loc_cpu = torch.tensor(host, dtype=torch.int32)
        x = torch.randint(-3, 4, (t, HID), generator=gen).float()
        wqkv = torch.randint(-1, 2, (HID, 3 * DH), generator=gen).float()
        cache = torch.randint(-8, 9, (2, nblocks * BLK, DH), generator=gen).float()  # garbage in unwritten slots
        return meta, x, wqkv, cache

    def attention(self, meta, x, wqkv, cache, window=0):
        """Paged causal attention: write this call's KV slots, then each row attends its visible keys (integer math)."""
        torch = self.torch
        q, k, v = (x @ wqkv).split(DH, dim=-1)
        cache[0, meta.slot_mapping.cpu()] = k
        cache[1, meta.slot_mapping.cpu()] = v
        qsl, lens, table = meta.query_start_loc.tolist(), meta.seq_lens.tolist(), meta.block_table.cpu()
        out = torch.zeros(x.shape[0], DH)
        for r in range(len(lens)):
            a, b, s = qsl[r], qsl[r + 1], lens[r]
            kv = torch.arange(s)
            slots = table[r, kv // BLK].long() * BLK + kv % BLK
            last = s - (b - a) + torch.arange(b - a)
            mask = kv[None, :] <= last[:, None]
            if window > 0:
                mask &= kv[None, :] > last[:, None] - window
            w = mask * torch.remainder(q[a:b] @ cache[0, slots].T, 7)
            out[a:b] = w @ cache[1, slots]
        return out

    def test_split_matches_unsplit(self) -> None:
        torch = self.torch
        bound_sets = {
            "request boundary": [(0, 176), (176, 296)],
            "two intra-request cuts": [(0, 96), (96, 208), (208, 296)],
            "balanced N=2": nc.balanced_bounds(296, 2),
            "balanced N=3": nc.balanced_bounds(296, 3),
        }
        for window in (0, 24):
            meta, x, wqkv, cache0 = self.batch()
            ref_cache = cache0.clone()
            ref = self.attention(meta, x, wqkv, ref_cache, window)
            for name, bounds in bound_sets.items():
                with self.subTest(name, window=window):
                    parts = nc.split_attn_metadata_nchunk({"attn.0": meta, "attn.1": meta}, 296, bounds)
                    self.assertEqual(len(parts), len(bounds))
                    cache = cache0.clone()
                    got = torch.cat([
                        self.attention(p["attn.0"], x[lo:hi], wqkv, cache, window)
                        for p, (lo, hi) in zip(parts, bounds)
                    ])
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
                    torch.testing.assert_close(cache, ref_cache, rtol=0, atol=0)
                    for p, (lo, hi) in zip(parts, bounds):
                        m = p["attn.0"]
                        self.assertIs(p["attn.1"], m)
                        self.assertEqual(m.num_actual_tokens, hi - lo)
                        self.assertEqual(int(m.query_start_loc[-1]), hi - lo)
                        self.assertEqual(m.query_start_loc.dtype, meta.query_start_loc.dtype)
                        self.assertEqual(m.seq_lens.dtype, meta.seq_lens.dtype)
                        self.assertEqual(tuple(m.query_start_loc_cpu), tuple(m.query_start_loc.tolist()))

    def test_single_request_matches_legacy_two_way_split(self) -> None:
        torch = self.torch
        meta = Meta(
            num_actual_tokens=100, max_query_len=100, query_start_loc=torch.tensor([0, 100], dtype=torch.int32),
            max_seq_len=120, seq_lens=torch.tensor([120], dtype=torch.int32),
            block_table=torch.zeros(1, 8, dtype=torch.int32), slot_mapping=torch.arange(100),
        )
        m0, m1 = nc.split_attn_metadata_nchunk(meta, 100, [(0, 64), (64, 100)])
        self.assertEqual((m0.query_start_loc.tolist(), m0.seq_lens.tolist(), m0.max_seq_len), ([0, 64], [84], 84))
        self.assertEqual((m1.query_start_loc.tolist(), m1.seq_lens.tolist(), m1.max_seq_len), ([0, 36], [120], 120))
        self.assertIs(m0.block_table, meta.block_table)
        self.assertTrue(torch.equal(m1.slot_mapping, meta.slot_mapping[64:]))

    def test_fail_closed(self) -> None:
        meta, *_ = self.batch()
        good = nc.balanced_bounds(296, 2)
        cases = {
            "no host qsl for a multi-request batch": dict(query_start_loc_cpu=None),
            "host qsl on the device": dict(query_start_loc_cpu=SimpleNamespace(is_cuda=True)),
            "stale host qsl": dict(query_start_loc_cpu=self.torch.tensor([0, 8, 16, 170, 296])),
            "padded token count": dict(num_actual_tokens=304),
            "non-causal": dict(causal=False),
            "cascade": dict(use_cascade=True),
            "scheduler metadata": dict(scheduler_metadata=object()),
        }
        for name, change in cases.items():
            with self.subTest(name):
                m = dataclasses.replace(meta, **{k: v for k, v in change.items() if k != "query_start_loc_cpu"})
                m.query_start_loc_cpu = change.get("query_start_loc_cpu", meta.query_start_loc_cpu)
                self.assertIsNone(nc.split_attn_metadata_nchunk(m, 296, good))
        with self.subTest("cut off the q-block grid"):
            self.assertIsNone(nc.split_attn_metadata_nchunk(meta, 296, [(0, 100), (100, 296)]))
        with self.subTest("not a dataclass"):
            self.assertIsNone(nc.split_attn_metadata_nchunk(SimpleNamespace(**vars(meta)), 296, good))
        for name, value in (("none", None), ("empty dict", {})):
            with self.subTest(name):
                self.assertIsNone(nc.split_attn_metadata_nchunk(value, 296, good))

    def test_slot_mapping_views(self) -> None:
        torch = self.torch
        a, b = torch.arange(296), torch.arange(296) * 2
        parts = nc.split_slot_mapping_nchunk({"x": a, "y": a, "z": b, "n": None}, 296, nc.balanced_bounds(296, 3))
        self.assertEqual(len(parts), 3)
        self.assertIs(parts[1]["x"], parts[1]["y"])
        self.assertTrue(torch.equal(parts[2]["z"], b[224:]))
        self.assertIsNone(parts[0]["n"])
        self.assertEqual(nc.split_slot_mapping_nchunk(None, 296, [(0, 1), (1, 296)]), [None, None])
        self.assertIsNone(nc.split_slot_mapping_nchunk(torch.arange(296), 296, [(0, 1), (1, 296)]))
        self.assertIsNone(nc.split_slot_mapping_nchunk({"x": a[:200]}, 296, [(0, 1), (1, 296)]))

    def test_split_issues_no_cuda_sync(self) -> None:
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        meta, *_ = self.batch(device="cuda")
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            parts = nc.split_attn_metadata_nchunk(meta, 296, nc.balanced_bounds(296, 3))
        finally:
            torch.cuda.set_sync_debug_mode(0)
        self.assertEqual(len(parts), 3)


if __name__ == "__main__":
    unittest.main()
