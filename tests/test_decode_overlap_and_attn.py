"""Decode opt-ins: router || shared-expert stream overlap (`SPARK_ERGO_DECODE_ROUTER_OVERLAP`), fused NoPE q/k
norm for decode and CUDA graphs (`SPARK_ERGO_DECODE_FUSED_NOPE_NORM`), and SM121 Split-K segment count
(`SPARK_ERGO_SM121_ATTN_SEGMENTS`). CPU tests check defaults and gating; CUDA tests check bit-exact graph replay."""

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


def _graph_replay(torch, fn, x):
    """(graph output after replay, the static input) for `fn(x)` captured after a side-stream warmup."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(x)
    g.replay()
    torch.cuda.synchronize()
    return g, out


# ---------------------------------------------------------------- SPARK_ERGO_SM121_ATTN_SEGMENTS (pure Python)


class _FakeBuilder:
    def __init__(self, n_seqs_meta: int = 1) -> None:
        self.headdim, self.num_heads_q, self.num_heads_kv = 128, 16, 2
        self.num_par_softmax_segments = 16  # vLLM's SM121 default
        self.softmax_segm_max = SimpleNamespace(shape=(64, 16, 16), device="cuda:0")
        self._n = n_seqs_meta

    def build(self, *_a, **_k):
        return SimpleNamespace(seq_lens=SimpleNamespace(shape=(self._n,)), num_par_softmax_segments=16)


class TestAttnSegments(unittest.TestCase):
    def setUp(self) -> None:
        from spark_ergo.vllm_plugin import triton_attn_sm121 as mod

        self.mod = mod

    def _install(self, env: dict):
        """Install the patch against stub torch/vLLM and build one builder under `env`; returns (builder, torch.empty shapes)."""
        empties: list = []
        torch = types.ModuleType("torch")
        torch.float32 = "float32"
        torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d=0: (12, 1))
        torch.empty = lambda shape, **_k: empties.append(tuple(shape)) or SimpleNamespace(shape=tuple(shape))
        builder = type("TritonAttentionMetadataBuilder", (_FakeBuilder,), {})
        ta = types.ModuleType("vllm.v1.attention.backends.triton_attn")
        ta.TritonAttentionMetadataBuilder = builder
        tua = types.ModuleType("vllm.v1.attention.ops.triton_unified_attention")
        tua.unified_attention = lambda *a, **k: None
        mods = {name: types.ModuleType(name) for name in (
            "vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends", "vllm.v1.attention.ops"
        )}
        mods["vllm.v1.attention.backends"].triton_attn = ta
        mods["vllm.v1.attention.ops"].triton_unified_attention = tua
        mods.update({"torch": torch, ta.__name__: ta, tua.__name__: tua})
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_ATTN": "1", **env}),
            mock.patch.object(self.mod, "_PATCHED", False),
        ):
            self.mod.install_sm121_triton_attn_patch()
            return builder(), empties

    def test_parse(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("SPARK_ERGO_SM121_ATTN_SEGMENTS", None)
            self.assertEqual(self.mod.sm121_attn_segments(), 32)
            for raw, want in (("16", 16), ("32", 32), ("64", 64), ("1", 1)):
                os.environ["SPARK_ERGO_SM121_ATTN_SEGMENTS"] = raw
                self.assertEqual(self.mod.sm121_attn_segments(), want)
            for raw in ("24", "48", "0", "-32", "abc"):
                os.environ["SPARK_ERGO_SM121_ATTN_SEGMENTS"] = raw
                with self.assertRaises(ValueError, msg=raw):
                    self.mod.sm121_attn_segments()

    def test_default_is_32_and_multi_seq_caps_at_16(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("SPARK_ERGO_SM121_ATTN_SEGMENTS", None)
            b, empties = self._install({})
        self.assertEqual(b.num_par_softmax_segments, 32)
        self.assertEqual(empties, [(64, 16, 32, 128), (64, 16, 32), (64, 16, 32)])
        self.assertEqual(b.build().num_par_softmax_segments, 32)
        b._n = 3
        self.assertEqual(b.build().num_par_softmax_segments, 16)

    def test_64_segments(self) -> None:
        b, empties = self._install({"SPARK_ERGO_SM121_ATTN_SEGMENTS": "64"})
        self.assertEqual((b.num_par_softmax_segments, b.build().num_par_softmax_segments), (64, 64))
        self.assertEqual(empties[0], (64, 16, 64, 128))
        b._n = 4
        self.assertEqual(b.build().num_par_softmax_segments, 16)

    def test_16_leaves_vllm_default(self) -> None:
        b, empties = self._install({"SPARK_ERGO_SM121_ATTN_SEGMENTS": "16"})
        self.assertEqual((b.num_par_softmax_segments, b.build().num_par_softmax_segments, empties), (16, 16, []))

    def test_non_power_of_two_fails_loudly(self) -> None:
        with self.assertRaises(ValueError):
            self._install({"SPARK_ERGO_SM121_ATTN_SEGMENTS": "24"})


# ---------------------------------------------------------------- model-side gating (needs torch; vLLM stubbed)


class _Stream:
    def __init__(self, name: str, log: list) -> None:
        self.name, self.log = name, log

    def wait_stream(self, other: "_Stream") -> None:
        self.log.append(f"{self.name}.wait({other.name})")


class TestDecodeGatingCpu(unittest.TestCase):
    def setUp(self) -> None:
        self.torch, self.em, self.gp = _modules(self)

    def test_overlap_fork_join_order(self) -> None:
        torch, em, gp = self.torch, self.em, self.gp
        log: list = []
        main, side = _Stream("main", log), _Stream("side", log)
        current = [main]

        class _Ctx:
            def __init__(self, s):
                self.s = s

            def __enter__(self):
                self.prev, current[0] = current[0], self.s

            def __exit__(self, *_):
                current[0] = self.prev

        def route(x):
            log.append(f"route@{current[0].name}")
            return "w", "ids"

        def shared(x):
            log.append(f"shared@{current[0].name}")
            return "shared"

        with (
            mock.patch.object(torch.cuda, "current_stream", lambda _d=None: current[0]),
            mock.patch.object(torch.cuda, "stream", _Ctx),
            mock.patch.object(gp, "_stream", lambda name, _dev, priority=0: side if name == "decode_router" else None),
        ):
            out = em._overlap_router_with_shared(SimpleNamespace(device="cuda:0"), shared, route)
        self.assertEqual(out, ("shared", ("w", "ids")))
        self.assertEqual(log, ["side.wait(main)", "route@side", "shared@main", "main.wait(side)"])

    def _nope_block(self, torch, calls: list):
        attn = SimpleNamespace(
            rotary_emb=None, sequence_parallel=False, fuses_all_gather=False, fuses_reduce_scatter=False,
            wqkv=lambda x: (x, None), attn=lambda q, k, v: q, wo=lambda o: (o, None),
            q_norm=SimpleNamespace(weight=None), k_norm=SimpleNamespace(weight=None),
            eps=1e-5, q_size=256, kv_size=128, head_dim=128,
        )
        attn.forward = lambda positions, x: calls.append("orig") or "orig"
        return SimpleNamespace(attention=attn)

    def _run_nope(self, env: dict, rows: int, capturing: bool, is_cuda: bool = True) -> list:
        torch, em = self.torch, self.em
        calls: list = []
        block = self._nope_block(torch, calls)
        fused = types.ModuleType("spark_ergo.vllm_plugin.fused_prefill_ops")
        fused.fused_nope_qk_norm = lambda qkv, *a: calls.append("fused") or ("q", "k", "v")
        with mock.patch.dict(os.environ, {"SPARK_ERGO_FUSED_NOPE_QK_NORM": "1", **env}):
            for k in ("SPARK_ERGO_DECODE_FUSED_NOPE_NORM", "SPARK_ERGO_FUSED_NOPE_QK_NORM_MIN_TOKENS"):
                if k not in env:
                    os.environ.pop(k, None)
            self.assertEqual(em._install_fused_nope_qk_norm([block]), 1)
            with (
                mock.patch.dict(sys.modules, {fused.__name__: fused}),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
            ):
                block.attention.forward(None, SimpleNamespace(is_cuda=is_cuda, shape=(rows, 512)))
        return calls

    def test_nope_decode_default_off(self) -> None:
        self.assertEqual(self._run_nope({}, 8, capturing=True), ["orig"])
        self.assertEqual(self._run_nope({}, 8, capturing=False), ["orig"])
        self.assertEqual(self._run_nope({}, 512, capturing=True), ["orig"])
        self.assertEqual(self._run_nope({}, 512, capturing=False), ["fused"])
        self.assertEqual(self._run_nope({"SPARK_ERGO_DECODE_FUSED_NOPE_NORM": "0"}, 8, capturing=True), ["orig"])

    def test_nope_decode_opt_in(self) -> None:
        on = {"SPARK_ERGO_DECODE_FUSED_NOPE_NORM": "1"}
        self.assertEqual(self._run_nope(on, 1, capturing=True), ["fused"])
        self.assertEqual(self._run_nope(on, 8, capturing=True), ["fused"])
        self.assertEqual(self._run_nope(on, 8, capturing=False), ["fused"])
        self.assertEqual(self._run_nope(on, 8, capturing=True, is_cuda=False), ["orig"])

    def test_router_overlap_needs_decode_moe_path(self) -> None:
        """Off unless the SM121 decode MoE path is taken (CPU tensors never take it)."""
        torch, em = self.torch, self.em
        layer = _make_layer(torch, em, torch.device("cpu"), hidden=32, num_experts=16, top_k=4)
        x = torch.randn(8, 32, dtype=torch.bfloat16)
        env = {"SPARK_ERGO_DECODE_ROUTER_OVERLAP": "1", "SPARK_ERGO_DECODE_MOE_SM121": "1"}
        class SerialRoute(Exception):
            pass

        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(em, "_overlap_router_with_shared", side_effect=AssertionError("overlap ran")),
            mock.patch.object(layer, "_route", side_effect=SerialRoute),
            mock.patch.object(em, "get_tensor_model_parallel_world_size", return_value=1),
        ):
            with self.assertRaises(SerialRoute):  # reached the serial route, not the overlap
                layer._forward_chunk(x)


# ---------------------------------------------------------------- CUDA (GB10)


def _make_layer(torch, em, device, hidden: int, num_experts: int, top_k: int):
    g = torch.Generator().manual_seed(23)
    layer = em.ErgoExl3TPMoEFeedForward.__new__(em.ErgoExl3TPMoEFeedForward)
    torch.nn.Module.__init__(layer)
    p = lambda t: torch.nn.Parameter(t.to(device), requires_grad=False)  # noqa: E731
    layer.eps, layer.top_k, layer.routed_scaling_factor = 1e-6, top_k, 2.8284271247461903
    layer.mul1, layer.mcg, layer.k_up, layer.k_down = True, False, 2, 3
    layer.inter_local = 4 * hidden
    layer.gate_kernel = p(torch.randn(num_experts, hidden, generator=g).to(torch.bfloat16) * 0.05)
    layer.router_bias = p(torch.randn(num_experts, generator=g) * 0.1)
    layer.expert_output_norm_scale = p(torch.randn(num_experts, hidden, generator=g))
    layer.shared_expert_output_norm = SimpleNamespace(scale=torch.randn(hidden, generator=g).to(device))
    layer.up_trellis = layer.up_suh = layer.up_svh = None
    layer.down_trellis = layer.down_suh = layer.down_svh = None
    layer._exl3_up_ptrs = layer._exl3_down_ptrs = (None, None, None)
    layer._exl3_mixedk_bits = torch.zeros(1, dtype=torch.int32, device=device)
    layer._exl3_up_inv_scale_sq = None
    layer._ensure_ptr_tables = lambda: None
    w_up = (torch.randn(hidden, 4 * hidden, generator=g) * hidden ** -0.5).to(torch.bfloat16).to(device)
    w_down = (torch.randn(4 * hidden, hidden, generator=g) * (4 * hidden) ** -0.5).to(torch.bfloat16).to(device)
    layer._shared_expert = lambda x: torch.relu(x @ w_up).square() @ w_down
    return layer


def _fake_decode_moe(x, topk_ids, _up, _down, _bits, _inter, _mul1, _inv, routes, slot_offset, shared_partial):
    """Stand-in for the EXL3 kernel: expert rows depend on x, topk_ids and the shared partial."""
    import torch

    routes[:, 0].copy_(shared_partial)
    scale = (topk_ids.to(torch.float32) + 1.0).unsqueeze(-1) * 0.01
    routes[:, slot_offset:].copy_(torch.tanh(x.float().unsqueeze(1) * scale).to(routes.dtype))


class TestDecodeOverlapCuda(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        try:
            from spark_ergo.vllm_plugin import ergo_exl3_model as em
        except ImportError:
            self.skipTest("vllm not installed locally")
        self.torch, self.em = torch, em

    def test_overlap_helper_graph_replay_bit_exact(self) -> None:
        torch, em = self.torch, self.em
        layer = _make_layer(torch, em, torch.device("cuda"), hidden=2048, num_experts=256, top_k=8)
        x = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")

        def serial(t):
            return layer._shared_expert(t), layer._route(t)

        def overlap(t):
            return em._overlap_router_with_shared(t, layer._shared_expert, layer._route)

        ref_s, (ref_w, ref_i) = serial(x)
        eag_s, (eag_w, eag_i) = overlap(x)
        g, (gs, (gw, gi)) = _graph_replay(torch, overlap, x)
        for got_s, got_w, got_i in ((eag_s, eag_w, eag_i), (gs, gw, gi)):
            self.assertTrue(torch.equal(got_s, ref_s))
            self.assertTrue(torch.equal(got_w, ref_w))
            self.assertTrue(torch.equal(got_i, ref_i))
        x.copy_(torch.randn_like(x))  # replay on new data
        g.replay()
        torch.cuda.synchronize()
        ref_s, (ref_w, ref_i) = serial(x)
        self.assertTrue(torch.equal(gs, ref_s) and torch.equal(gw, ref_w) and torch.equal(gi, ref_i))

    def test_forward_chunk_overlap_matches_serial_under_graph(self) -> None:
        torch, em = self.torch, self.em
        if torch.cuda.get_device_capability() != (12, 1):
            self.skipTest("SM121 decode MoE path")
        import spark_ergo.vllm_plugin.decode_moe_sm121 as dm

        layer = _make_layer(torch, em, torch.device("cuda"), hidden=2048, num_experts=256, top_k=8)
        overlap_calls = []
        real_overlap = em._overlap_router_with_shared

        def spy(*a):
            overlap_calls.append(1)
            return real_overlap(*a)

        outs = {}
        x = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda")
        for flag in ("0", "1"):
            env = {"SPARK_ERGO_DECODE_MOE_SM121": "1", "SPARK_ERGO_DECODE_ROUTER_OVERLAP": flag}
            with (
                mock.patch.dict(os.environ, env),
                mock.patch.object(dm, "decode_moe_sm121_into", _fake_decode_moe),
                mock.patch.object(em, "_overlap_router_with_shared", spy),
                mock.patch.object(em, "get_tensor_model_parallel_world_size", return_value=1),
                mock.patch.object(em, "tensor_model_parallel_all_reduce", side_effect=lambda t: t),
            ):
                eager = layer._forward_chunk(x)
                g, graph = _graph_replay(torch, layer._forward_chunk, x)
            outs[flag] = (eager, graph, g)  # keep g: its pool backs `graph`
        self.assertGreater(len(overlap_calls), 0)
        ref_r, ref_s = outs["0"][0]
        for r, s in (outs["0"][1], outs["1"][0], outs["1"][1]):
            self.assertTrue(torch.equal(r, ref_r))
            self.assertTrue(torch.equal(s, ref_s))

    def test_fused_nope_decode_graph_replay(self) -> None:
        torch, em = self.torch, self.em
        dev = "cuda"
        q_size, kv_size = 2048, 256
        w = torch.randn(1024, q_size + 2 * kv_size, dtype=torch.bfloat16, device=dev) * 0.05
        qw = (1 + 0.1 * torch.randn(128, device=dev)).to(torch.bfloat16)
        kw = (1 + 0.1 * torch.randn(128, device=dev)).to(torch.bfloat16)
        attn = SimpleNamespace(
            rotary_emb=None, sequence_parallel=False, fuses_all_gather=False, fuses_reduce_scatter=False,
            wqkv=lambda x: (x @ w, None),
            attn=lambda q, k, v: q + k.repeat(1, q_size // kv_size) + v.repeat(1, q_size // kv_size),
            wo=lambda o: (o, None),
            q_norm=SimpleNamespace(weight=qw), k_norm=SimpleNamespace(weight=kw),
            eps=1e-5, q_size=q_size, kv_size=kv_size, head_dim=128,
        )

        def orig(positions, x):
            q, k, v = (x @ w).split([q_size, kv_size, kv_size], dim=-1)

            def norm(t, wt):
                tf = t.float().reshape(t.shape[0], -1, 128)
                return (tf * torch.rsqrt(tf.square().mean(-1, keepdim=True) + 1e-5) * wt.float()).to(t.dtype).reshape(t.shape)

            return attn.attn(norm(q, qw), norm(k, kw), v)

        attn.forward = orig
        block = SimpleNamespace(attention=attn)
        x = torch.randn(8, 1024, dtype=torch.bfloat16, device=dev)
        env = {"SPARK_ERGO_FUSED_NOPE_QK_NORM": "1", "SPARK_ERGO_DECODE_FUSED_NOPE_NORM": "1"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(em._install_fused_nope_qk_norm([block]), 1)
            fused_eager = attn.forward(None, x)
            g, fused_graph = _graph_replay(torch, lambda t: attn.forward(None, t), x)
        self.assertTrue(torch.equal(fused_graph, fused_eager))
        ref = orig(None, x)
        cos = torch.nn.functional.cosine_similarity(fused_eager.float().flatten(), ref.float().flatten(), dim=0)
        self.assertGreaterEqual(float(cos), 0.99999)
        x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        with mock.patch.dict(os.environ, env):
            self.assertTrue(torch.equal(fused_graph, attn.forward(None, x)))


class TestAttnSegmentsCuda(unittest.TestCase):
    def test_t8_segments_16_32_64_match_stock(self) -> None:
        try:
            import torch
            from vllm.v1.attention.ops import triton_unified_attention as tua
        except ImportError:
            self.skipTest("torch/vllm not installed locally")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 1):
            self.skipTest("SM121 GPU required")
        from spark_ergo.vllm_plugin.triton_attn_sm121 import _sm121_fast_unified_attention

        dev = torch.device("cuda")
        h_q, h_kv, d, blk, kv_len, t = 16, 2, 128, 64, 4001, 8
        n_blks = -(-kv_len // blk) + 2
        torch.manual_seed(31)
        k_cache = (torch.randn((n_blks, blk, h_kv, d), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
        v_cache = (torch.randn((n_blks, blk, h_kv, d), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
        ones = torch.ones((1, h_kv), dtype=torch.float32, device=dev)
        bt = torch.randperm(n_blks, dtype=torch.int32, device=dev).unsqueeze(0)
        q = torch.randn((t, h_q, d), dtype=torch.bfloat16, device=dev) * 0.5
        base = dict(
            q=q, k=k_cache, v=v_cache, cu_seqlens_q=torch.tensor([0, t], dtype=torch.int32, device=dev),
            max_seqlen_q=t, seqused_k=torch.tensor([kv_len], dtype=torch.int32, device=dev), max_seqlen_k=kv_len,
            softmax_scale=d ** -0.5, causal=True, window_size=(-1, -1), block_table=bt, softcap=0.0,
            q_descale=None, k_descale=ones, v_descale=ones,
        )
        ref = torch.empty_like(q)
        tua.unified_attention(out=ref, **base)

        def kw(segs):
            return dict(
                base, seq_threshold_3D=48, num_par_softmax_segments=segs,
                softmax_segm_output=torch.empty((t, h_q, segs, d), dtype=torch.float32, device=dev),
                softmax_segm_max=torch.empty((t, h_q, segs), dtype=torch.float32, device=dev),
                softmax_segm_expsum=torch.empty((t, h_q, segs), dtype=torch.float32, device=dev),
            )

        with mock.patch.dict(os.environ, {"SPARK_ERGO_SM121_TRITON_ATTN": "1"}):
            for segs in (16, 32, 64):
                with self.subTest(segs=segs):
                    k = kw(segs)
                    out = torch.empty_like(q)
                    _sm121_fast_unified_attention(tua.unified_attention, out=out, **k)
                    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertGreater(float(cos), 0.998)
                    out_g = torch.empty_like(q)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _sm121_fast_unified_attention(tua.unified_attention, out=out_g, **k)
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out_g, out))


if __name__ == "__main__":
    unittest.main()
