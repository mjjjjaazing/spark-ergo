"""M19 Wave 3 long-context prefill: attention models vs the W4 GB10 measurements, the PrefillAttnProxy launch routing
(fake kernels), the layer-0 / aux cleanup fallbacks, and the NCCL / EP4 sweep script. CPU only; torch-gated parts skip."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import bench_nccl_and_longctx as bench  # noqa: E402
from spark_ergo.vllm_plugin import prefill_comm_v2 as pc  # noqa: E402
from spark_ergo.vllm_plugin import prefill_long_ctx as plc  # noqa: E402

W4 = ROOT / "experiments/2026-12-08-m19-prefill-max/w4-bench.jsonl"
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _cfg_key(cfg: tuple[int, int, int, int]) -> str:
    bm, tile, warps, stages = cfg
    return "triton_current_bm64_t64_w4_s2" if cfg == (64, 64, 4, 2) else f"triton_bm{bm}_t{tile}_w{warps}_s{stages}"


class AttentionModelTest(unittest.TestCase):
    def test_waves_and_ctas(self) -> None:
        self.assertEqual(plc.attn_ctas(2736), 684)
        self.assertEqual(plc.plan_waves([2736, 2736, 2720]), 24)
        self.assertEqual(plc.plan_waves([3072, 3072, 2048]), 22)

    @unittest.skipUnless(W4.exists(), "w4-bench.jsonl not in this checkout")
    def test_w4_table_matches_jsonl_and_flop_model(self) -> None:
        rows = [json.loads(line) for line in W4.read_text().splitlines() if line.strip()]
        seen = 0
        for r in rows:
            if r.get("suite") != "attn":
                continue
            window = 0 if r["kind"] == "global" else 512
            key = (window, r["tokens"], r["ctx"])
            triton = {k: v["median_us"] for k, v in r["timing"].items() if k.startswith("triton_") and "median_us" in v}
            for cfg, us in plc.W4_US[key].items():
                self.assertEqual(triton[_cfg_key(cfg)], us, (key, cfg))
            # best_attn_config at a measured point is the fastest Triton config W4 timed there
            self.assertEqual(_cfg_key(plc.best_attn_config(*key)), min(triton, key=triton.get), key)
            if window == 0 and r["ctx"] >= 16384:  # K_ATTN_MS is fitted on BLOCK_M 64 / TILE 64 at T=4096, ctx=76K
                model_us = plc.global_attn_ms(r["tokens"], r["ctx"]) * 1000
                self.assertLess(abs(model_us / triton[_cfg_key((64, 64, 4, 2))] - 1), 0.07, key)
                self.assertLess(model_us / min(triton.values()) - 1, 0.13, key)
            seen += 1
        self.assertEqual(seen, len(plc.W4_US))

    def test_best_attn_config_nearest_and_unmeasured(self) -> None:
        self.assertEqual(plc.best_attn_config(0, 2736, 76000), plc.best_attn_config(0, 2048, 76000))
        self.assertEqual(plc.best_attn_config(0, 4096, 100000), (64, 64, 4, 2))
        self.assertIsNone(plc.best_attn_config(32768, 4096, 0))

    def test_reverse_gain_only_matters_without_context(self) -> None:
        self.assertGreater(plc.reverse_gain(2736, 0), 0.0)
        for ctx in (16384, 38000, 76000, 100000):
            self.assertLess(abs(plc.reverse_gain(2736, ctx)), 0.02, ctx)

    def test_global_attention_share(self) -> None:
        share_100k = plc.prompt_global_attn_ms(bench.W0_100K_TOKENS) / (bench.W0_TTFT_100K_S * 1000)
        self.assertTrue(0.09 < share_100k < 0.13, share_100k)
        self.assertLess(plc.prompt_global_attn_ms(8178) / 5567.0, 0.02)

    def test_makespan_greedy(self) -> None:
        self.assertEqual(plc.makespan([4, 1, 1, 1, 1], slots=2, overhead=0.0), 4)
        self.assertEqual(plc.makespan([1, 1, 1, 1, 4], slots=2, overhead=0.0), 6)


class ModeParsingTest(unittest.TestCase):
    def test_parse_modes(self) -> None:
        self.assertEqual(plc.parse_modes(" Reverse, tile ,splitkv2"), frozenset({"reverse", "tile", "splitkv2"}))
        self.assertEqual(plc.parse_modes(""), frozenset())
        for bad in ("fast", "splitkv2,splitkv4", "splitkv8"):
            with self.assertRaises(ValueError):
                plc.parse_modes(bad)

    def test_reverse_source(self) -> None:
        src = "def k():\n    q_block_global_idx = tl.program_id(0)\n    x = 1\n"
        out = plc.reverse_source(src)
        self.assertIn("tl.num_programs(0) - 1 - tl.program_id(0)", out)
        self.assertNotIn("q_block_global_idx = tl.program_id(0)\n", out)
        with self.assertRaises(ValueError):
            plc.reverse_source("q_block_local_idx = tl.program_id(1)")


class _Q:
    def __init__(self, rows: int) -> None:
        self.shape = (rows, 16, 128)


class _Launcher:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple, tuple, dict]] = []
        self.attr = "orig-attr"

    def __getitem__(self, grid: tuple):
        return lambda *a, **kw: self.calls.append((grid, a, kw))


def _kw(rows: int, **extra) -> dict:
    return {**dict(query_ptr=_Q(rows), BLOCK_M=64, BLOCK_Q=8, TILE_SIZE=128, num_queries_per_kv=8, num_seqs=1,
                   SLIDING_WINDOW=0, num_warps=4, num_stages=2), **extra}


class PrefillAttnProxyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tua = types.SimpleNamespace(kernel_unified_attention=_Launcher(), reduce_segments=_Launcher())
        self.orig, self.rev = self.tua.kernel_unified_attention, _Launcher()

    def proxy(self, modes: str, ctx: int | None = 76000) -> plc.PrefillAttnProxy:
        return plc.PrefillAttnProxy(self.tua, plc.parse_modes(modes), rev=self.rev, ctx_fn=lambda _rows: ctx)

    def test_non_prefill_launches_pass_through(self) -> None:
        p = self.proxy("reverse,tile")
        p[(2, 2)](**_kw(8))  # decode / verify rows
        p[(343, 2)](**_kw(2736, IS_3D=True))
        p[(2737, 2)](**dict(_kw(2736), BLOCK_M=16))  # stock vLLM tile
        p[(343, 2)]("positional")
        self.assertEqual(len(self.orig.calls), 4)
        self.assertEqual(self.rev.calls, [])
        self.assertEqual(p.attr, "orig-attr")  # attribute reads reach the real kernel

    def test_reverse_keeps_grid_and_args(self) -> None:
        kw = _kw(2736)
        self.proxy("reverse")[(343, 2)](**kw)
        self.assertEqual(self.orig.calls, [])
        self.assertEqual(self.rev.calls, [((343, 2), (), kw)])

    def test_tile_mode_applies_w4_winner_and_regrids(self) -> None:
        self.proxy("tile", ctx=76000)[(513, 2)](**_kw(4096))
        grid, _, kw = self.orig.calls[0]
        self.assertEqual((kw["BLOCK_M"], kw["TILE_SIZE"], kw["num_warps"], kw["num_stages"]), (64, 64, 4, 2))
        self.assertEqual((grid, kw["BLOCK_Q"]), ((513, 2), 8))
        self.orig.calls.clear()
        self.proxy("tile", ctx=0)[(513, 2)](**_kw(4096))  # T=4096 ctx 0 winner: BLOCK_M 64, TILE 128
        self.assertEqual(self.orig.calls[0][2]["TILE_SIZE"], 128)
        self.orig.calls.clear()
        self.proxy("tile", ctx=None)[(513, 2)](**_kw(4096))  # no host context: untouched
        self.assertEqual(self.orig.calls[0][2]["TILE_SIZE"], 128)

    def test_splitkv_skips_short_context_and_windows(self) -> None:
        self.proxy("splitkv2", ctx=8192)[(343, 2)](**_kw(2736))
        self.proxy("splitkv2", ctx=76000)[(343, 2)](**_kw(2736, SLIDING_WINDOW=512))
        self.assertEqual(len(self.orig.calls), 2)
        self.assertEqual(self.tua.reduce_segments.calls, [])

    def test_context_manager_restores_kernel(self) -> None:
        with plc.attn_prefill_mode(self.tua, {"tile"}, ctx_fn=lambda _r: 0) as proxy:
            self.assertIs(self.tua.kernel_unified_attention, proxy)
        self.assertIs(self.tua.kernel_unified_attention, self.orig)

    def test_install_is_idempotent(self) -> None:
        self.assertTrue(plc.install_attn_prefill_mode({"tile"}, tua=self.tua))
        self.assertFalse(plc.install_attn_prefill_mode({"tile"}, tua=self.tua))

    def test_install_prefill_cleanups_env(self) -> None:
        self.assertEqual(plc.install_prefill_cleanups(object(), env={}), {})
        # the "all sites" norm patch needs the base fused-norm switch too
        self.assertEqual(plc.install_prefill_cleanups(object(), env={"SPARK_ERGO_FUSED_RESIDUAL_NORM_ALL": "1"}), {})
        with self.assertRaises(ValueError):
            plc.install_prefill_cleanups(object(), env={"SPARK_ERGO_SM121_ATTN_PREFILL_MODE": "splitkv3"})


class ResidualNormPatchTest(unittest.TestCase):
    def test_falls_back_and_is_idempotent(self) -> None:
        calls = []

        def residual_norm(*args, **kw):
            calls.append((args, kw))
            return "upstream"

        mod = types.SimpleNamespace(residual_norm=residual_norm)
        self.assertTrue(plc.install_fused_residual_norm_all(mod))
        self.assertFalse(plc.install_fused_residual_norm_all(mod))
        cpu = types.SimpleNamespace(is_cuda=False)
        args = (cpu, cpu, "w", "bc", "rc", "nw", 1e-6)
        self.assertEqual(mod.residual_norm(*args), "upstream")
        self.assertEqual(mod.residual_norm(*args, "extra"), "upstream")
        cuda = types.SimpleNamespace(is_cuda=True)
        self.assertEqual(mod.residual_norm(cuda, cuda, "w", "bc", "rc", "nw", 1e-6, shared="s"), "upstream")
        self.assertEqual([c[0][-1] for c in calls], [1e-6, "extra", 1e-6])


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class Bf16EmbeddingTest(unittest.TestCase):
    def test_exact_weights_switch_and_match(self) -> None:
        import torch

        emb = torch.nn.Embedding(64, 32)
        emb.weight.data = torch.randn(64, 32).bfloat16().float()
        ids = torch.arange(64)
        ref = emb(ids)
        self.assertTrue(plc.install_bf16_exact_embedding(emb))
        self.assertEqual(emb.weight.dtype, torch.bfloat16)
        out = emb(ids)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, ref))
        self.assertFalse(plc.install_bf16_exact_embedding(emb))

    def test_inexact_weights_stay_fp32(self) -> None:
        import torch

        emb = torch.nn.Embedding(8, 8)
        emb.weight.data = torch.full((8, 8), 1.0 + 2**-12)
        self.assertFalse(plc.install_bf16_exact_embedding(emb))
        self.assertEqual(emb.weight.dtype, torch.float32)


class SweepScriptTest(unittest.TestCase):
    def test_each_arm_changes_one_variable_vs_b1(self) -> None:
        base = bench.base_env()
        self.assertEqual(base["SPARK_ERGO_FP8_RING_SUBCHUNKS"], "2")
        self.assertEqual(base["NCCL_MAX_NCHANNELS"], "2")
        for name, env in {**bench.ARMS, **bench.EXTRA_ARMS}.items():
            if name.startswith("baseline"):
                self.assertEqual(env, {})
                continue
            self.assertTrue(len(env) == 1 or set(env) == set(bench.NCH) or name == "cleanups"
                            or name == "wave3072", name)
            self.assertTrue(any(base.get(k) != v for k, v in env.items()), name)

    def test_commands_and_dry_run(self) -> None:
        args = bench.parse_args(["sweep", "--dry-run", "--arms", "baseline,nchan4,lowprio", "--image", "img:tag"])
        cmd = bench.arm_command(args, "w3-nccl-nchan4", bench.arm_plan(["nchan4"], bench.base_env())[0][1])
        self.assertIn("--env", cmd)
        self.assertIn("NCCL_NCHANNELS_PER_NET_PEER=4", cmd)
        self.assertEqual(cmd[cmd.index("--image") + 1], "img:tag")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(bench.run_sweep(args), 0)
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual([r["arm"] for r in lines], ["baseline", "nchan4", "lowprio"])
        self.assertIn("SPARK_ERGO_NCCL_HIGH_PRIORITY=0", lines[2]["cmd"])
        with self.assertRaises(SystemExit):
            bench.arm_plan(["nope"], {})

    def test_wire_bytes(self) -> None:
        w = bench.wire_bytes()
        self.assertEqual(pc.row_bytes(pc.NVFP4B16, 8192, 1), 4656)
        self.assertEqual(round(w["tp4_a6b"]["total"]), 50220)
        self.assertEqual(round(w["ep4_as_coded"]["total"]), 61440)
        self.assertEqual(round(w["ep4_ported_wires"]["moe"]), 13248)

    def test_ep4_straggler_and_decode(self) -> None:
        self.assertAlmostEqual(bench.ep4_segment_factor(2736, 0.0, trials=16), 1.0, delta=0.01)
        self.assertGreater(bench.ep4_segment_factor(2736, 0.6, trials=16), 1.03)
        self.assertTrue(1.6 < bench.ep4_decode_ratio(1, trials=4000) < 1.9)
        self.assertTrue(1.15 < bench.ep4_decode_ratio(8, trials=4000) < 1.35)

    def test_summarize(self) -> None:
        def summary(best: float) -> dict:
            pre = [{"target_tokens": 10300, "prefill_tok_s": v} for v in (best - 100, best)]
            return {"bench": {"prefill": pre, "decode": [{"concurrency": 1, "mean_per_req_decode_tok_s": 45.0}]},
                    "kl": {"mean_kl": 0.0}}

        with tempfile.TemporaryDirectory() as tmp:
            for name, best in (("baseline", 1500.0), ("baseline_end", 1520.0), ("nsub4", 1479.0)):
                Path(tmp, f"p-{name}-summary.json").write_text(json.dumps(summary(best)))
            args = bench.parse_args(["summarize", "--prefix", "p", "--out-dir", tmp, "--arms",
                                     "baseline,nsub4,baseline_end,lowprio"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bench.run_summarize(args)
        rows = {r.get("arm", r["kind"]): r for r in map(json.loads, buf.getvalue().splitlines())}
        self.assertEqual(rows["lowprio"]["kind"], "missing")
        self.assertEqual(rows["baseline_drift"]["10300"], 20.0)
        self.assertEqual(rows["nsub4"]["10300"], {"best": 1479.0, "first": 1379.0, "delta_pct": -2.05})

    def test_model_runs(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(bench.main(["model"]), 0)
        rows = [json.loads(line) for line in buf.getvalue().splitlines()]
        ep4 = [r for r in rows if r["kind"] == "ep4_vs_tp4_8k"]
        self.assertEqual(len(ep4), 4)
        for r in ep4:  # EP4 with every TP4 wire/overlap trick ported: within a few percent of TP4 either way
            self.assertLess(abs(r["ep4_ported_zipf0.0_tok_s"] / r["tp4_tok_s"] - 1), 0.03)
            self.assertLess(r["ep4_as_coded_tok_s"], r["tp4_tok_s"])
        plans = {tuple(r["plan"]): r for r in rows if r["kind"] == "plan_sim_a6b_fit"}
        self.assertEqual(plans[(2736, 2736, 2720)]["delta_vs_a6b_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
