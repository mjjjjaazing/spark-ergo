"""CPU tests for the 2-micro-chunk prefill overlaps: the split attention `wo` AllReduce overlapped with the pipelined
MoE (Stage B), and the cross-layer overlap of a block's MoE tail with the next block's half-0 attention (Stage C)."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import io
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

H, D, MC = 128, 64, 64  # hidden, local q width, micro-chunk rows
T = 100  # prefill rows: micro-chunks [0, 64) and [64, 100)
B, CTX = 16, 20  # KV block size, cached prefix tokens
ENV = {
    "SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": str(MC),
    "SPARK_ERGO_PREFILL_WO_OVERLAP": "1",
    "SPARK_ERGO_PREFILL_STAGE_C": "1",
}


def _modules(test: unittest.TestCase):
    """(torch, ergo_exl3_model, grouped_prefill); vLLM is stubbed when it is not installed."""
    try:
        import torch
    except ImportError:
        test.skipTest("torch not installed locally")
    from spark_ergo.vllm_plugin import grouped_prefill as gp

    try:
        from spark_ergo.vllm_plugin import ergo_exl3_model as em
        return torch, em, gp
    except ImportError:
        pass

    class Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            value = type(name, (torch.nn.Module,), {})
            setattr(self, name, value)
            return value

    names = [
        "vllm", "vllm.config", "vllm.distributed", "vllm.model_executor", "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear", "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.models", "vllm.models.ergo", "vllm.models.ergo.model",
    ]
    stubs = {name: Stub(name) for name in names}
    for name in names[1:]:
        parent, _, child = name.rpartition(".")
        setattr(stubs[parent], child, stubs[name])
    import spark_ergo.vllm_plugin as pkg

    importlib.import_module("spark_ergo.vllm_plugin.ergoq_loader")
    with mock.patch.dict(sys.modules, stubs):
        em = importlib.import_module("spark_ergo.vllm_plugin.ergo_exl3_model")
    pkg.__dict__.pop("ergo_exl3_model", None)
    return torch, em, gp


def _ref_residual_norm(branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                       shared=None, shared_scale=None):
    """Per-row fp32 Ergo residual_norm (no shared term), same contract as upstream."""
    import torch

    assert shared is None
    b = branch.float()
    b = b * torch.rsqrt(b.square().mean(-1, keepdim=True) + eps) * post_weight
    r = branch_coef * b + residual_coef * residual
    return r, (r * torch.rsqrt(r.square().mean(-1, keepdim=True) + eps) * next_weight).to(branch.dtype)


def _fake_residual_norm_op(branch, shared, shared_scale, post_weight, branch_coef, residual_coef, residual,
                           next_weight, eps, residual_out, next_input):
    r, n = _ref_residual_norm(branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps)
    residual_out.copy_(r)
    next_input.copy_(n)


@dataclasses.dataclass
class FakeMeta:
    """The TritonAttentionMetadata fields the split reads or must leave alone."""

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


class FakeStream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log, self.last = name, log, None

    def op(self, text: str) -> None:
        self.last = f"{self.name}:{text}"
        self.log.append(self.last)

    def wait_event(self, event) -> None:
        self.log.append(f"{self.name}:wait({event.label})")

    def wait_stream(self, other) -> None:
        self.log.append(f"{self.name}:wait_stream({other.name})")


class TestPrefillOverlap(unittest.TestCase):
    def setUp(self) -> None:
        self.torch, self.em, self.gp = _modules(self)

    @contextlib.contextmanager
    def fake_runtime(self, fc=None):
        """CUDA streams/events, NCCL and the MoE kernels replaced by logging CPU fakes.

        all_reduce sums 4 identical rank partials (x4, exact in bf16). The fake MoE output of each micro-chunk is
        tanh of its input, written by the AllGather into the pipelined output rows. `fc` is the forward context.
        """
        torch, gp = self.torch, self.gp
        log: list[str] = []
        main, comm, add = FakeStream("main", log), FakeStream("comm", log), FakeStream("add", log)
        cur = [main]
        moe_inputs: list = []

        class Event:
            def __init__(self, *args, **kwargs) -> None:
                self.label = None

            def record(self, stream=None) -> None:
                self.label = (stream or cur[-1]).last

        @contextlib.contextmanager
        def use_stream(stream):
            cur.append(stream)
            try:
                yield
            finally:
                cur.pop()

        def all_reduce(t, group=None):
            cur[-1].op(f"all_reduce[{t.shape[0]}]")
            t.mul_(4)

        def moe_pack(x_mc, *args):
            cur[-1].op(f"moe[{x_mc.shape[0]}]")
            moe_inputs.append(x_mc)

        def all_gather(out, local, group=None):
            x_mc = moe_inputs.pop(0)
            cur[-1].op(f"all_gather[{x_mc.shape[0]}]")
            out[: x_mc.shape[0]].copy_(torch.tanh(x_mc.float()).to(torch.bfloat16))

        with contextlib.ExitStack() as stack:
            for target, attr, value in (
                (torch.cuda, "Event", Event),
                (torch.cuda, "current_stream", lambda device=None: cur[-1]),
                (torch.cuda, "stream", use_stream),
                (torch.distributed, "all_reduce", all_reduce),
                (torch.distributed, "all_gather_into_tensor", all_gather),
                (gp, "_tp_ring", lambda group, rank, world_size: ("tp", 0)),
                (gp, "get_ring_comm_stream", lambda device: comm),
                (gp, "_stream", lambda name, device, priority=0: add),
                (gp, "pack_bf16_to_fp8_b128", lambda *args, **kwargs: None),
                (gp, "grouped_prefill_fp8_tp4_pack", moe_pack),
                (gp, "_ring_fused_hops", lambda *args: comm.op("ring")),
                (self.em._ergo_model_mod, "residual_norm", _ref_residual_norm),
                (self.em, "_forward_context", lambda: fc),
            ):
                stack.enter_context(mock.patch.object(target, attr, value, create=True))
            stack.enter_context(mock.patch.dict(os.environ, ENV))
            yield log

    # ---- model pieces -------------------------------------------------------------------------------------------

    def parts(self, gen):
        torch, em = self.torch, self.em
        nn = torch.nn

        def randn(*shape):
            return torch.randn(*shape, generator=gen)

        class Quant:
            def apply(self, layer, x, bias=None):
                torch.cuda.current_stream().op(f"wo_gemm[{x.shape[0]}]")
                out = (x.float() @ layer.weight.float()).to(torch.bfloat16)
                return out if bias is None else out + bias

        class QuantOut:
            """A linear method whose `apply` takes `out=` and writes the result straight into it."""

            def __init__(self) -> None:
                self.outs: list = []

            def apply(self, layer, x, bias=None, out=None):
                torch.cuda.current_stream().op(f"wo_gemm[{x.shape[0]}]")
                self.outs.append(out)
                y = (x.float() @ layer.weight.float()).to(torch.bfloat16)
                if out is None:
                    return y
                out.copy_(y)
                return out

        class RowParallel(nn.Module):
            def __init__(self, out_param: bool = False) -> None:
                super().__init__()
                # Integer weights and inputs keep every GEMM sum exact, whatever the row blocking.
                self.weight = torch.randint(-2, 3, (D, H), generator=gen).to(torch.bfloat16)
                self.bias = None
                self.output_size = H
                self.reduce_results = self.input_is_parallel = self.return_bias = True
                self.quant_method = QuantOut() if out_param else Quant()

            def forward(self, x):
                out = self.quant_method.apply(self, x, bias=self.bias)
                torch.distributed.all_reduce(out)
                return out, None

        def norm():
            return SimpleNamespace(weight=randn(H).abs() + 0.5, variance_epsilon=1e-6)

        def mix():
            s = torch.sigmoid(randn(H))
            return SimpleNamespace(branch_coefficient=s, residual_coefficient=torch.sqrt(1 - s * s))

        def moe():
            ff = em.ErgoExl3TPMoEFeedForward.__new__(em.ErgoExl3TPMoEFeedForward)
            nn.Module.__init__(ff)
            ff._use_pipelined_prefill = lambda x: True
            ff._shared_expert = torch.zeros_like
            ff._route = lambda x: (torch.zeros(x.shape[0], 2), torch.zeros(x.shape[0], 2, dtype=torch.int32))
            ff._exl3_up_ptrs = ff._exl3_down_ptrs = ff._exl3_mixedk_bits = ff._exl3_up_inv_scale_sq = None
            ff.inter_local, ff.mul1, ff.eps = 128, True, 1e-6
            ff.expert_output_norm_scale = torch.ones(4, H)
            ff.shared_expert_output_norm = SimpleNamespace(scale=torch.ones(H))
            return ff

        class Dense(nn.Module):
            def forward(self, x):
                return torch.tanh(x.float()).to(x.dtype), None

        class Block(nn.Module):
            """Upstream Ergo decoder block forward."""

            def __init__(self, attention, feed_forward) -> None:
                super().__init__()
                self.attention = attention
                self.attention_norm = norm()
                self.post_attention_norm, self.post_attention_residual = norm(), mix()
                self.ffn_norm = norm()
                self.feed_forward = feed_forward
                self.post_ffn_norm, self.post_ffn_residual = norm(), mix()

            def forward(self, positions, residual, attention_input, next_norm):
                rn = em._ergo_model_mod.residual_norm
                residual, ffn_input = rn(
                    self.attention(positions, attention_input), residual, self.post_attention_norm.weight,
                    self.post_attention_residual.branch_coefficient,
                    self.post_attention_residual.residual_coefficient,
                    self.ffn_norm.weight, self.post_attention_norm.variance_epsilon,
                )
                ffn_output, shared = self.feed_forward(ffn_input)
                return rn(
                    ffn_output, residual, self.post_ffn_norm.weight, self.post_ffn_residual.branch_coefficient,
                    self.post_ffn_residual.residual_coefficient, next_norm.weight,
                    self.post_ffn_norm.variance_epsilon, shared=shared,
                )

        return SimpleNamespace(randn=randn, RowParallel=RowParallel, norm=norm, moe=moe, Dense=Dense, Block=Block)

    def make_block(self, rope: bool, seed: int = 0, out_param: bool = False):
        """One MoE block whose attention ignores the attention metadata (Stage B tests)."""
        torch = self.torch
        gen = torch.Generator().manual_seed(seed)
        p = self.parts(gen)

        class Attention(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.wqkv = p.randn(H, 3 * D) * 0.3
                self.rotary_emb = SimpleNamespace(base=10000.0) if rope else None
                self.wo = p.RowParallel(out_param)

            def forward(self, positions, x):
                q, k, v = (x.float() @ self.wqkv).split(D, dim=-1)
                if self.rotary_emb is not None:
                    angle = positions.float()[:, None] / self.rotary_emb.base ** (torch.arange(D) / D)
                    q, k = q * angle.cos() - k * angle.sin(), k * angle.cos() + q * angle.sin()
                output, _ = self.wo(torch.round(q + k + v).to(torch.bfloat16))
                return output

        block = p.Block(Attention(), p.moe())
        next_norm = p.norm()

        def inputs(num_tokens: int):
            return (
                torch.arange(num_tokens),
                p.randn(num_tokens, H) * 2,
                p.randn(num_tokens, H).to(torch.bfloat16),
                next_norm,
            )

        return block, inputs

    def make_model(self, num_layers: int = 5, aux=(), seed: int = 0, num_tokens: int = T, two_groups: bool = True):
        """Dense layer 0, then MoE layers, alternating RoPE / NoPE, over a paged causal attention that reads the
        forward context's metadata, writes its KV slots and attends to `[0, ctx + i]` through the block table."""
        torch = self.torch
        gen = torch.Generator().manual_seed(seed)
        p = self.parts(gen)
        fc = SimpleNamespace(attn_metadata=None)
        nblocks = -(-(CTX + num_tokens) // B) + 3

        def group_meta():
            table = torch.randperm(nblocks, generator=gen)[None, : -(-(CTX + num_tokens) // B)].to(torch.int32)
            pos = torch.arange(CTX + num_tokens)
            slots = (table[0, pos // B] * B + pos % B).to(torch.int64)
            return FakeMeta(
                num_actual_tokens=num_tokens, max_query_len=num_tokens,
                query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32), max_seq_len=CTX + num_tokens,
                seq_lens=torch.tensor([CTX + num_tokens], dtype=torch.int32), block_table=table,
                slot_mapping=slots[CTX:],
            ), slots

        groups = [group_meta() for _ in range(2 if two_groups else 1)]

        class PagedAttention(torch.nn.Module):
            def __init__(self, name: str, rope: bool, group: int) -> None:
                super().__init__()
                self.name, self.group = name, group
                self.wqkv = torch.randint(-1, 2, (H, 3 * D), generator=gen).float()
                self.rotary_emb = SimpleNamespace() if rope else None
                self.wo = p.RowParallel()
                self.k_cache = torch.zeros(nblocks * B, D)
                self.v_cache = torch.zeros(nblocks * B, D)
                prefix = groups[group][1][:CTX]  # the cached prefix the request already has
                self.k_cache[prefix] = torch.randint(-8, 9, (CTX, D), generator=gen).float()
                self.v_cache[prefix] = torch.randint(-8, 9, (CTX, D), generator=gen).float()
                self.fail = False

            def forward(self, positions, x):
                meta = fc.attn_metadata
                meta = meta[self.name] if isinstance(meta, dict) else meta
                torch.cuda.current_stream().op(f"{self.name}[{x.shape[0]}]")
                if self.fail:
                    raise RuntimeError("attention failed")
                qsl = meta.query_start_loc
                qlen = int(qsl[1] - qsl[0])
                assert x.shape[0] == positions.shape[0] == qlen == meta.num_actual_tokens == meta.max_query_len
                slots_src = (
                    fc.slot_mapping[self.name]
                    if getattr(fc, "slot_mapping", None) is not None
                    else meta.slot_mapping
                )
                assert slots_src.shape[0] == qlen and int(meta.seq_lens[0]) == meta.max_seq_len
                # Integer q/k/v keep every sum below exact in fp32, whatever the row blocking.
                q, k, v = (torch.round(x.float() * 4) @ self.wqkv).split(D, dim=-1)
                if self.rotary_emb is not None:
                    r = (positions % 3 - 1).float()[:, None]
                    q, k = q * r - k, k * r + q
                self.k_cache[slots_src] = k
                self.v_cache[slots_src] = v
                seq = int(meta.seq_lens[0])
                kv_pos = torch.arange(seq)
                slots = meta.block_table[0, kv_pos // B].long() * B + kv_pos % B
                keys, values = self.k_cache[slots], self.v_cache[slots]
                mask = kv_pos[None, :] <= (seq - qlen + torch.arange(qlen))[:, None]
                weights = mask * torch.remainder(q @ keys.T, 7)
                output, _ = self.wo(torch.round((weights @ values) / 64).to(torch.bfloat16))
                return output

        layers = []
        for i in range(num_layers):
            name = f"attn.{i}"
            attention = PagedAttention(name, rope=i % 2 == 1, group=i % len(groups))
            layers.append(p.Block(attention, p.Dense() if i == 0 else p.moe()))
        names = [layer.attention.name for layer in layers]
        fc.attn_metadata = {name: groups[i % len(groups)][0] for i, name in enumerate(names)}
        model = SimpleNamespace(layers=layers, aux_hidden_state_layers=tuple(aux), norm=p.norm())
        positions = torch.arange(CTX, CTX + num_tokens)
        embeds = p.randn(num_tokens, H) * 2
        return model, fc, positions, embeds

    def model_forward(self, model, positions, embeds):
        """Upstream `ErgoModel.forward` loop."""
        torch = self.torch
        layers = model.layers
        residual = embeds.float()
        w0 = layers[0].attention_norm.weight
        hidden = (residual * torch.rsqrt(residual.square().mean(-1, keepdim=True) + 1e-6) * w0).to(torch.bfloat16)
        aux = []
        for layer_id, layer in enumerate(layers):
            if layer_id in model.aux_hidden_state_layers:
                aux.append(residual.to(torch.bfloat16))
            next_norm = layers[layer_id + 1].attention_norm if layer_id + 1 < len(layers) else model.norm
            residual, hidden = layer(positions, residual, hidden, next_norm)
        return residual, hidden, aux

    def install(self, block, rn_op=None) -> None:
        with mock.patch.object(self.em, "_residual_norm_out_op", return_value=rn_op):
            self.assertEqual(self.em._install_wo_overlap([block]), 1)

    def install_model(self, model, rn_op=None) -> dict:
        with mock.patch.object(self.em, "_residual_norm_out_op", return_value=rn_op):
            self.assertEqual(self.em._install_wo_overlap(model.layers, model), len(model.layers) - 1)
        return model.layers[1].forward.args[3]

    def assert_same(self, got, ref) -> None:
        torch = self.torch
        g_res, g_hid, g_aux = got
        r_res, r_hid, r_aux = ref
        self.assertEqual(len(g_aux), len(r_aux))
        for g, r in zip((g_res, g_hid, *g_aux), (r_res, r_hid, *r_aux)):
            self.assertEqual(g.dtype, r.dtype)
            torch.testing.assert_close(g, r, rtol=0, atol=0)

    def run_pair(self, rn_op=None, aux=(), patch=contextlib.nullcontext, **kwargs):
        """(reference run, Stage C run, Stage C log, Stage C model, Stage C state) on two identical models."""
        model, fc, positions, embeds = self.make_model(aux=aux, **kwargs)
        with self.fake_runtime(fc):
            ref = self.model_forward(model, positions, embeds)
            ref_kv = [(layer.attention.k_cache.clone(), layer.attention.v_cache.clone()) for layer in model.layers]
        model, fc, positions, embeds = self.make_model(aux=aux, **kwargs)
        state = self.install_model(model, rn_op)
        with self.fake_runtime(fc) as log, patch():
            got = self.model_forward(model, positions, embeds)
        for layer, (k, v) in zip(model.layers, ref_kv):
            self.torch.testing.assert_close(layer.attention.k_cache, k, rtol=0, atol=0)
            self.torch.testing.assert_close(layer.attention.v_cache, v, rtol=0, atol=0)
        self.assert_same(got, ref)
        return log, model, fc, state

    # ---- Stage B ------------------------------------------------------------------------------------------------

    def test_split_matches_unsplit_on_rope_and_nope_blocks(self) -> None:
        torch = self.torch
        for rope in (True, False):
            for rn_op in (None, _fake_residual_norm_op):
                with self.subTest(rope=rope, residual_norm_op=rn_op is not None), self.fake_runtime() as log:
                    block, inputs = self.make_block(rope)
                    args = inputs(100)
                    residual_before = args[1].clone()
                    ref = type(block).forward(block, *args)
                    self.assertIn("main:all_reduce[100]", log)
                    del log[:]
                    self.install(block, rn_op)
                    got = block(*args)
                    issued = [e for e in log if e.partition(":")[2].startswith("all_reduce")]
                    self.assertEqual(issued, ["comm:all_reduce[64]", "comm:all_reduce[36]"])
                    for g, r in zip(got, ref):
                        self.assertEqual(g.dtype, r.dtype)
                        torch.testing.assert_close(g, r, rtol=0, atol=0)
                    torch.testing.assert_close(args[1], residual_before, rtol=0, atol=0)

    def test_wo_chunk1_allreduce_is_queued_before_moe_chunk0(self) -> None:
        with self.fake_runtime() as log:
            block, inputs = self.make_block(rope=True)
            self.install(block)
            block(*inputs(100))
        self.assertEqual([e for e in log if not e.startswith("add:")], [
            # The wo GEMM writes the AllReduce workspace, so the comm stream must be done with it first.
            "main:wait_stream(comm)",
            "main:wo_gemm[64]",
            "comm:wait(main:wo_gemm[64])",
            "comm:all_reduce[64]",
            "main:wo_gemm[36]",
            "comm:wait(main:wo_gemm[36])",
            "comm:all_reduce[36]",
            # MoE micro-chunk 0 needs only the first wo chunk; the second one is still on the wire.
            "main:wait(comm:all_reduce[64])",
            "main:moe[64]",
            "comm:wait(main:moe[64])",
            "comm:ring",
            "comm:wait_stream(add)",
            "comm:all_gather[64]",
            # The MoE ring of chunk 0 is queued behind the second wo AllReduce, which chunk 1 waits for.
            "main:wait(comm:all_reduce[36])",
            "main:moe[36]",
            "comm:wait(main:moe[36])",
            "comm:ring",
            "comm:wait_stream(add)",
            "comm:all_gather[36]",
            "main:wait_stream(comm)",
            "main:wait_stream(add)",
        ])

    def test_wo_gemm_writes_allreduce_workspace_in_place(self) -> None:
        torch = self.torch
        with self.fake_runtime():
            block, inputs = self.make_block(rope=True, out_param=True)
            args = inputs(100)
            ref = type(block).forward(block, *args)
            block.attention.wo.quant_method.outs.clear()
            self.install(block)
            got = block(*args)
        outs = block.attention.wo.quant_method.outs
        ws = self.gp._workspace("allreduce_chunks", (100, H), torch.bfloat16, "cpu")
        self.assertEqual([o.data_ptr() for o in outs], [ws[0:64].data_ptr(), ws[64:100].data_ptr()])
        for g, r in zip(got, ref):
            torch.testing.assert_close(g, r, rtol=0, atol=0)

    def test_guards_fall_back_to_upstream_forward(self) -> None:
        torch, em = self.torch, self.em
        cases = {
            "T <= micro_chunk": (MC, {}, None),
            "T > 2 * micro_chunk": (2 * MC + 8, {}, None),
            "overlap disabled": (100, {"SPARK_ERGO_PREFILL_WO_OVERLAP": "0"}, None),
            "wo has a bias": (100, {}, "bias"),
        }
        for name, (num_tokens, env, tweak) in cases.items():
            with self.subTest(name), self.fake_runtime() as log, mock.patch.dict(os.environ, env):
                block, inputs = self.make_block(rope=False)
                if tweak == "bias":
                    block.attention.wo.bias = torch.ones(H, dtype=torch.bfloat16)
                args = inputs(num_tokens)
                self.assertIsNone(em._wo_overlap_bounds(block, args[2]))
                ref = type(block).forward(block, *args)
                del log[:]
                self.install(block)
                got = block(*args)
                self.assertFalse([e for e in log if e.startswith("comm:all_reduce")])
                for g, r in zip(got, ref):
                    torch.testing.assert_close(g, r, rtol=0, atol=0)
        with self.subTest("MoE not on the pipelined prefill"), self.fake_runtime():
            block, inputs = self.make_block(rope=False)
            block.feed_forward._use_pipelined_prefill = lambda x: False
            self.assertIsNone(em._wo_overlap_bounds(block, inputs(100)[2]))
        with self.subTest("unexpected block signature"), self.fake_runtime():
            block, _ = self.make_block(rope=False)
            orig = block.forward
            block.forward = lambda positions, attention_input, residual, next_norm: None
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(em._install_wo_overlap([block]), 0)
            self.assertIn("overlap off", out.getvalue())
            block.forward = orig

    def test_pipelined_gate_skips_graph_capture_ep4_and_small_batches(self) -> None:
        torch, em = self.torch, self.em
        ff = em.ErgoExl3TPMoEFeedForward.__new__(em.ErgoExl3TPMoEFeedForward)
        torch.nn.Module.__init__(ff)
        ff.mcg, ff.mul1, ff.k_up, ff.k_down, ff.ep4_mode = True, False, 2, 3, False
        ff._exl3_mixedk_bits = (None, None)
        ff._ensure_ptr_tables = lambda: None
        env = {"SPARK_ERGO_FP8_PREFILL": "1", "SPARK_ERGO_FP8_RING_RS": "1", "SPARK_ERGO_FP8_PREFILL_PIPELINED": "1"}
        cases = [
            ("eager T=8192", {}, 8192, False, True),
            ("CUDA graph capture", {}, 8192, True, False),
            ("EP4", {"ep4_mode": True}, 8192, False, False),
            ("T below pipelined minimum", {}, 512, False, False),
        ]
        for name, attrs, num_tokens, capturing, expected in cases:
            with (
                self.subTest(name),
                mock.patch.dict(os.environ, env),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)),
                mock.patch.object(em, "get_tensor_model_parallel_world_size", return_value=4),
                mock.patch.multiple(ff, **attrs) if attrs else contextlib.nullcontext(),
            ):
                x = SimpleNamespace(is_cuda=True, shape=(num_tokens, H), device="cuda:0")
                self.assertEqual(ff._use_pipelined_prefill(x), expected)

    # ---- Stage C ------------------------------------------------------------------------------------------------

    def test_stage_c_matches_sequential_model(self) -> None:
        for aux in ((1, 3), ()):
            for rn_op in (None, _fake_residual_norm_op):
                for two_groups in (True, False):
                    with self.subTest(aux=aux, residual_norm_op=rn_op is not None, two_groups=two_groups):
                        log, model, fc, state = self.run_pair(rn_op, aux, two_groups=two_groups)
                        # Every MoE layer ran attention per half; the dense layer 0 ran it once.
                        self.assertIn("main:attn.0[100]", log)
                        for i in range(1, 5):
                            self.assertEqual([e for e in log if e.startswith(f"main:attn.{i}[")],
                                             [f"main:attn.{i}[64]", f"main:attn.{i}[36]"])
                        # Layers feeding an aux layer (and the last one) finish their tail before returning.
                        deferring = [i for i in range(1, 4) if i + 1 not in aux]
                        self.assertEqual(self.deferred_layers(log), deferring)
                        self.assertIsNone(state["pending"])
                        self.assertIsInstance(fc.attn_metadata, dict)
                        self.assertFalse(any("forward" in vars(layer.attention.wo) for layer in model.layers))

    def deferred_layers(self, log) -> list[int]:
        """MoE layers whose MoE returned before main joined the comm stream (a join closes every other layer)."""
        out, layer = [], None
        for i, e in enumerate(log):
            if e.startswith("main:attn."):
                layer = int(e.split(".")[1].split("[")[0])
            if e == "comm:all_gather[36]" and log[i + 1] != "main:wait_stream(comm)":
                out.append(layer)
        return out

    def test_stage_c_half0_attention_runs_before_previous_tail_wait(self) -> None:
        log, *_ = self.run_pair()
        start = log.index("main:attn.2[64]") - 1  # layer 1 deferred its tail into layer 2
        segment = [e for e in log[start:] if not e.startswith("add:")][:17]
        self.assertEqual(segment, [
            # Layer 1's half 0 is gathered; its half 1 (Ring-FP8-RS + AllGather) is still queued on comm.
            "main:wait(comm:all_gather[64])",
            "main:attn.2[64]",
            "main:wo_gemm[64]",
            "comm:wait(main:wo_gemm[64])",
            "comm:all_reduce[64]",
            # Only now does main wait for layer 1's tail.
            "main:wait(comm:all_gather[36])",
            "main:attn.2[36]",
            "main:wo_gemm[36]",
            "comm:wait(main:wo_gemm[36])",
            "comm:all_reduce[36]",
            "main:wait(comm:all_reduce[64])",
            "main:moe[64]",
            "comm:wait(main:moe[64])",
            "comm:ring",
            "comm:wait_stream(add)",
            "comm:all_gather[64]",
            "main:wait(comm:all_reduce[36])",
        ])
        # Layer 1 is the first MoE layer: nothing pending, so it joins the comm stream before its first wo GEMM.
        first = log.index("main:attn.1[64]")
        self.assertEqual(log[first - 1], "main:wait_stream(comm)")
        # The pipelined MoE of a deferring layer never joins the side streams; the last layer does.
        self.assertEqual(log[-2:], ["main:wait_stream(comm)", "main:wait_stream(add)"])
        self.assertEqual(log.count("main:wait_stream(add)"), 1)

    def test_split_metadata_fields(self) -> None:
        torch, em = self.torch, self.em
        model, fc, *_ = self.make_model()
        meta = fc.attn_metadata["attn.1"]
        before = dataclasses.asdict(meta)
        m0, m1 = em._split_one_metadata(meta, T, MC)
        n1 = T - MC
        self.assertEqual((m0.num_actual_tokens, m0.max_query_len, m0.max_seq_len), (MC, MC, CTX + MC))
        self.assertEqual((m1.num_actual_tokens, m1.max_query_len, m1.max_seq_len), (n1, n1, CTX + T))
        self.assertEqual(m0.query_start_loc.tolist(), [0, MC])
        self.assertEqual(m1.query_start_loc.tolist(), [0, n1])
        self.assertEqual(m0.query_start_loc.dtype, meta.query_start_loc.dtype)
        self.assertEqual(m0.seq_lens.tolist(), [CTX + MC])
        self.assertEqual(m1.seq_lens.tolist(), [CTX + T])
        self.assertEqual(m0.seq_lens.dtype, meta.seq_lens.dtype)
        self.assertTrue(torch.equal(m0.slot_mapping, meta.slot_mapping[:MC]))
        self.assertTrue(torch.equal(m1.slot_mapping, meta.slot_mapping[MC:]))
        for m in (m0, m1):
            self.assertIsInstance(m, FakeMeta)
            self.assertIs(m.block_table, meta.block_table)
            self.assertIs(m.causal, True)
        after = dataclasses.asdict(meta)
        for name, value in before.items():
            self.assertTrue(torch.equal(value, after[name]) if torch.is_tensor(value) else value == after[name], name)
        # A dict of per-layer metadata splits each distinct object once and keeps the layer names.
        halves = em._split_attn_metadata(fc.attn_metadata, T, MC)
        for h in range(2):
            self.assertEqual(list(halves[h]), list(fc.attn_metadata))
            self.assertIs(halves[h]["attn.1"], halves[h]["attn.3"])
            self.assertIsNot(halves[h]["attn.1"], halves[h]["attn.2"])
        self.assertTrue(torch.equal(halves[0]["attn.2"].slot_mapping, fc.attn_metadata["attn.2"].slot_mapping[:MC]))
        # A single (non-dict) metadata object.
        self.assertEqual(em._split_attn_metadata(meta, T, MC)[1].num_actual_tokens, n1)

    def test_metadata_and_wo_restored_on_exception_then_stale_tail_dropped(self) -> None:
        model, fc, positions, embeds = self.make_model()
        with self.fake_runtime(fc):
            ref = self.model_forward(model, positions, embeds)
        model, fc, positions, embeds = self.make_model()
        state = self.install_model(model)
        meta = fc.attn_metadata
        model.layers[2].attention.fail = True
        with self.fake_runtime(fc) as log:
            with self.assertRaisesRegex(RuntimeError, "attention failed"):
                self.model_forward(model, positions, embeds)
            self.assertIs(fc.attn_metadata, meta)
            self.assertNotIn("forward", vars(model.layers[2].attention.wo))
            # Layer 1's tail stays referenced until a later forward has waited for it.
            self.assertIsNotNone(state["pending"])
            del log[:]
            model.layers[2].attention.fail = False
            got = self.model_forward(model, positions, embeds)
        self.assertEqual(log[log.index("main:attn.1[64]") - 2:log.index("main:attn.1[64]")],
                         ["main:wait(comm:all_gather[36])", "main:wait_stream(comm)"])
        self.assertIsNone(state["pending"])
        self.assert_same(got, ref)

    def test_stage_c_mispredicted_next_layer_finishes_the_tail_first(self) -> None:
        em = self.em
        real = em._stage_c_plan
        calls: list = []

        def flaky(block, x, state):
            if block.attention.name == "attn.2":
                calls.append(1)
                if len(calls) == 2:  # layer 1 predicted Stage C for layer 2; layer 2 itself then falls back
                    return None
            return real(block, x, state)

        log, *_ = self.run_pair(patch=lambda: mock.patch.object(em, "_stage_c_plan", flaky))
        self.assertEqual([e for e in log if e.startswith("main:attn.2[")], ["main:attn.2[100]"])
        i = log.index("main:attn.2[100]")
        self.assertIn("main:wait(comm:all_gather[64])", log[i - 6:i])
        self.assertIn("main:wait(comm:all_gather[36])", log[i - 6:i])

    def test_stage_c_guards(self) -> None:
        torch, em = self.torch, self.em
        model, fc, positions, embeds = self.make_model()
        good = fc.attn_metadata["attn.1"]
        bad = {
            "multi-request": dict(seq_lens=torch.tensor([CTX + 60, T - 60], dtype=torch.int32),
                                  query_start_loc=torch.tensor([0, 60, T], dtype=torch.int32)),
            "padded token count": dict(num_actual_tokens=T + 8),
            "max_query_len != T": dict(max_query_len=T - 1),
            "tensor causal": dict(causal=torch.tensor([True])),
            "non-causal": dict(causal=False),
            "cascade": dict(use_cascade=True),
            "mm prefix range": dict(mm_prefix_range=[(0, 4)]),
            "rswa prefix lens": dict(rswa_prefix_lens=torch.zeros(1)),
            "scheduler metadata": dict(scheduler_metadata=torch.zeros(1)),
            "tensor max_seq_len": dict(max_seq_len=torch.tensor(CTX + T)),
            "slot_mapping not T rows": dict(slot_mapping=good.slot_mapping[:-1]),
        }
        for name, change in bad.items():
            with self.subTest(name):
                m = dataclasses.replace(good, **change)
                self.assertIsNone(em._split_one_metadata(m, T, MC))
                self.assertIsNone(em._split_attn_metadata({**fc.attn_metadata, "attn.4": m}, T, MC))
        with self.subTest("not a dataclass"):
            self.assertIsNone(em._split_one_metadata(SimpleNamespace(**vars(good)), T, MC))
        with self.subTest("T <= mc"):
            self.assertIsNone(em._split_one_metadata(good, T, T))
        for name, meta in (("no metadata", None), ("empty dict", {}), ("list (micro-batched)", [good])):
            with self.subTest(name):
                self.assertIsNone(em._split_attn_metadata(meta, T, MC))

        block = model.layers[1]
        x = torch.zeros(T, H, dtype=torch.bfloat16)
        state = {"split": None}
        multi = SimpleNamespace(attn_metadata={"attn.1": dataclasses.replace(good, **bad["multi-request"])})
        cases = {
            "Stage C disabled": ({"SPARK_ERGO_PREFILL_STAGE_C": "0"}, fc, None),
            "wo overlap disabled": ({"SPARK_ERGO_PREFILL_WO_OVERLAP": "0"}, fc, None),
            "no forward context": ({}, None, None),
            "non-dict forward context slot_mapping": (
                {}, SimpleNamespace(attn_metadata=fc.attn_metadata, slot_mapping=torch.zeros(T)), None,
            ),
            "short forward context slot_mapping": (
                {}, SimpleNamespace(attn_metadata=fc.attn_metadata, slot_mapping={"attn.1": torch.zeros(T - 1)}), None,
            ),
            "graph capture / EP4 / not TP4 (pipelined gate off)": ({}, fc, "gate"),
            "multi-request": ({}, multi, None),
            "T <= mc": ({}, fc, "short"),
        }
        for name, (env, ctx, tweak) in cases.items():
            with self.subTest(name), self.fake_runtime(ctx), mock.patch.dict(os.environ, env), \
                    contextlib.redirect_stdout(io.StringIO()):
                if tweak == "gate":
                    block.feed_forward._use_pipelined_prefill = lambda x: not torch.cuda.is_current_stream_capturing()
                    stack = mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True)
                else:
                    stack = contextlib.nullcontext()
                with stack:
                    self.assertIsNone(em._stage_c_plan(block, x[:MC] if tweak == "short" else x, state))
                block.feed_forward._use_pipelined_prefill = lambda x: True
        with self.fake_runtime(fc):
            self.assertIsNotNone(em._stage_c_plan(block, x, state))
        fc_with_slots = SimpleNamespace(
            attn_metadata=fc.attn_metadata,
            slot_mapping={name: m.slot_mapping for name, m in fc.attn_metadata.items()},
        )
        with self.fake_runtime(fc_with_slots):
            self.assertIsNotNone(em._stage_c_plan(block, x, state))

    def test_stage_c_splits_forward_context_slot_mapping_end_to_end(self) -> None:
        model, fc, positions, embeds = self.make_model()
        fc.slot_mapping = {name: m.slot_mapping for name, m in fc.attn_metadata.items()}
        with self.fake_runtime(fc):
            ref = self.model_forward(model, positions, embeds)
        model, fc, positions, embeds = self.make_model()
        orig_slots = {name: m.slot_mapping for name, m in fc.attn_metadata.items()}
        fc.slot_mapping = orig_slots
        self.install_model(model)
        with self.fake_runtime(fc) as log:
            got = self.model_forward(model, positions, embeds)
        self.assertIs(fc.slot_mapping, orig_slots)
        self.assertEqual(self.deferred_layers(log), [1, 2, 3])
        self.assert_same(got, ref)

    def test_stage_c_disabled_runs_stage_b_with_same_outputs(self) -> None:
        with self.subTest("SPARK_ERGO_PREFILL_STAGE_C=0"):
            env = {"SPARK_ERGO_PREFILL_STAGE_C": "0"}
            log, *_ = self.run_pair(patch=lambda: mock.patch.dict(os.environ, env))
            for i in range(1, 5):
                self.assertEqual([e for e in log if e.startswith(f"main:attn.{i}[")], [f"main:attn.{i}[100]"])
            self.assertEqual(self.deferred_layers(log), [])
        with self.subTest("no forward context"):
            model, fc, positions, embeds = self.make_model()
            with self.fake_runtime(fc):
                ref = self.model_forward(model, positions, embeds)
            model, fc, positions, embeds = self.make_model()
            self.install_model(model)
            with self.fake_runtime(fc) as log, mock.patch.object(self.em, "_forward_context", lambda: None):
                got = self.model_forward(model, positions, embeds)
            self.assertEqual(self.deferred_layers(log), [])
            self.assert_same(got, ref)


if __name__ == "__main__":
    unittest.main()
