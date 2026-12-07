"""CUDA parity tests for SM121 FP8-MMA grouped EXL3 prefill and compact EP4 combine."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest import mock


def _require_sm121(test: unittest.TestCase):
    try:
        import torch
    except ImportError:
        test.skipTest("torch not installed locally")
    if not torch.cuda.is_available():
        test.skipTest("CUDA is required for SM121 FP8 grouped prefill")
    if torch.cuda.get_device_capability(0) != (12, 1):
        test.skipTest("SM121 is required for grouped_prefill_fp8")
    return torch


def _dequant_pack(pack, hidden: int):
    """Block-128 FP8 pack [..., hidden + hidden/32] -> FP32 [..., hidden], same math as the CUDA dequant."""
    import torch

    lead = pack.shape[:-1]
    flat = pack.reshape(-1, pack.shape[-1])
    q = flat[:, :hidden].contiguous().view(torch.float8_e4m3fn).float().view(-1, hidden // 128, 128)
    sc = flat[:, hidden:].contiguous().view(torch.float32).view(-1, hidden // 128, 1)
    return (q * sc).view(*lead, hidden)


def _q8_blocks(torch, v, block: int):
    """E4M3 round trip with one amax / 240 scale per `block` columns, the kernels' quantizer (via FP16)."""
    vb = v.float().reshape(v.shape[0], -1, block)
    amax = vb.abs().amax(-1, keepdim=True)
    sc = torch.where(amax > 1e-12, amax / 240.0, torch.ones_like(amax))
    return ((vb * (1.0 / sc)).half().to(torch.float8_e4m3fn).float() * sc).reshape(v.shape)


def _make_moe(
    torch, kernels, device, experts: int, hidden: int, inter: int, k_up: int = 2, k_dn: int = 3, dn_suh_gain=None,
) -> dict:
    up_tr = torch.randint(-32768, 32767, (experts, hidden // 16, inter // 16, 16 * k_up), dtype=torch.int16, device=device)
    dn_tr = torch.randint(-32768, 32767, (experts, inter // 16, hidden // 16, 16 * k_dn), dtype=torch.int16, device=device)
    up_suh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
    up_svh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
    dn_suh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
    if dn_suh_gain is not None:
        dn_suh = dn_suh * dn_suh_gain
    dn_svh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
    safe_up_svh, inv_s2 = kernels.prepare_safe_moe_up_svh(up_svh, dn_suh)
    return {
        "up_tr": up_tr, "dn_tr": dn_tr, "k_up": k_up, "k_dn": k_dn,
        "up_suh": up_suh, "safe_up_svh": safe_up_svh, "dn_suh": dn_suh, "dn_svh": dn_svh, "inv_s2": inv_s2,
        "up_ptrs": kernels.build_mgemm_ptr_tables(up_tr, up_suh, safe_up_svh),
        "dn_ptrs": kernels.build_mgemm_ptr_tables(dn_tr, dn_suh, dn_svh),
        "bits": kernels.build_mixedk_bit_tables(up_tr, k_up, k_dn),
    }


def _reference_routes(torch, ext, moe: dict, x, ids, mcg: bool, mul1: bool, fp8: bool = False):
    """Exact FP16/FP32 per-route down output [rows, top_k, hidden]; routes with ids < 0 stay zero.

    `fp8=True` also applies the kernels' E4M3 rounding points: per-row input scale, E4M3 weights and block-128
    activation scales. Then only rare one-ulp E4M3 flips separate it from the kernels.
    """
    def q8(v, block):
        return _q8_blocks(torch, v, block) if fp8 else v.float()

    def w8(w):
        return w.to(torch.float8_e4m3fn).float() if fp8 else w.float()

    rows, top_k = ids.shape
    hidden = x.shape[1]
    inter = moe["dn_suh"].shape[1]
    ref = torch.zeros((rows, top_k, hidden), device=x.device, dtype=torch.float32)
    for e in range(moe["up_tr"].shape[0]):
        t_idx, k_idx = torch.nonzero(ids == e, as_tuple=True)
        if t_idx.numel() == 0:
            continue
        w_up = torch.empty((hidden, inter), dtype=torch.half, device=x.device)
        w_dn = torch.empty((inter, hidden), dtype=torch.half, device=x.device)
        ext.reconstruct(w_up, moe["up_tr"][e], moe["k_up"], mcg, mul1)
        ext.reconstruct(w_dn, moe["dn_tr"][e], moe["k_dn"], mcg, mul1)
        xe = x.index_select(0, t_idx).to(torch.half)
        xe_h = torch.empty_like(xe)
        ext.had_r_128(xe, xe_h, moe["up_suh"][e], None, 1.0)
        u = torch.mm(q8(xe_h, hidden), w8(w_up)).to(torch.half)
        u_h = torch.empty_like(u)
        ext.had_r_128(u, u_h, None, moe["safe_up_svh"][e], 1.0)
        act = torch.relu(u_h.float()).square().to(torch.half)
        act_h = torch.empty_like(act)
        ext.had_r_128(act, act_h, moe["dn_suh"][e], None, 1.0)
        d = torch.mm(q8(act_h, 128), w8(w_dn)).to(torch.half)
        d_h = torch.empty_like(d)
        ext.had_r_128(d, d_h, None, moe["dn_svh"][e], 1.0)
        inv_s2 = moe["inv_s2"]
        ref[t_idx, k_idx] = d_h.float() * (1.0 if inv_s2 is None else inv_s2[e])
    return ref


def _shared_norm_bf16(torch, shared_fp32, scale, eps: float):
    """Mirror of ErgoExl3TPMoEFeedForward._combine_shared_and_routed's shared branch."""
    return (shared_fp32 * torch.rsqrt(shared_fp32.square().mean(-1, keepdim=True) + eps) * scale.float()).to(torch.bfloat16)


def _cos(torch, a, b) -> float:
    return torch.nn.functional.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


_RING_TEST = unittest.skipUnless(
    os.environ.get("SPARK_ERGO_RING_TEST") == "1",
    "4-rank NCCL ring: SPARK_ERGO_RING_TEST=1 torchrun --nnodes 4 --nproc-per-node 1 --node-rank <ring pos> "
    "--master-addr <rank0> --master-port 29511 -m unittest tests.test_grouped_prefill_fp8 -k ring",
)


def _ring_setup(test: unittest.TestCase):
    """Init the 4-rank NCCL group once per process; it is torn down after the last test of this module."""
    torch = _require_sm121(test)
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if not dist.is_initialized():
        dist.init_process_group("nccl")
        unittest.addModuleCleanup(dist.destroy_process_group)
    test.assertEqual(dist.get_world_size(), 4)
    return torch, dist, dist.get_rank(), dist.group.WORLD


class TestMicroChunkPlan(unittest.TestCase):
    """CPU-only: micro-chunk boundaries, ring padding and per-rank valid rows of the pipelined TP4 prefill."""

    def test_defaults_and_tails(self) -> None:
        from spark_ergo.vllm_plugin.grouped_prefill import _micro_chunk_plan

        with mock.patch.dict(os.environ, {"SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": ""}):
            self.assertEqual([c[:2] for c in _micro_chunk_plan(8192, None, 0)],
                             [(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)])
            self.assertEqual([c[:2] for c in _micro_chunk_plan(3000, None, 0)], [(0, 1024), (1024, 2048), (2048, 3000)])
            self.assertEqual(_micro_chunk_plan(1500, None, 1), [(0, 1500, 1504, 376)])
        with mock.patch.dict(os.environ, {"SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK": "512"}):
            self.assertEqual(len(_micro_chunk_plan(4096, None, 0)), 8)
        # 13-row tail: padded to 16, shards of 4, rank 3 holds 1 real row.
        tail = [_micro_chunk_plan(2061, 1024, r)[-1] for r in range(4)]
        self.assertEqual(tail, [(2048, 2061, 16, 4), (2048, 2061, 16, 4), (2048, 2061, 16, 4), (2048, 2061, 16, 1)])
        self.assertEqual(_micro_chunk_plan(3, 1024, 2), [(0, 3, 8, 0)])

    def test_invariants(self) -> None:
        from spark_ergo.vllm_plugin.grouped_prefill import _micro_chunk_plan, _round_up

        for num_tokens in (1, 7, 8, 9, 1000, 1023, 2047, 2061, 4095, 4096, 8191, 8200):
            for micro_chunk in (None, 1, 1000, 1001, 1024, 2048, 100000):
                plans = [_micro_chunk_plan(num_tokens, micro_chunk, r) for r in range(4)]
                with self.subTest(num_tokens=num_tokens, micro_chunk=micro_chunk):
                    self.assertEqual(len({tuple(c[:3] for c in p) for p in plans}), 1, "ranks must agree")
                    plan = plans[0]
                    self.assertEqual(plan[0][0], 0)
                    self.assertEqual(plan[-1][1], num_tokens)
                    for (lo, hi, t_pad, _), nxt in zip(plan, plan[1:] + [None]):
                        self.assertTrue(hi > lo and t_pad % 8 == 0 and hi - lo <= t_pad < hi - lo + 8)
                        self.assertLessEqual(lo + t_pad, _round_up(num_tokens, 8))
                        if nxt is not None:
                            self.assertEqual(nxt[0], hi)
                            self.assertEqual(t_pad, hi - lo, "only the last micro-chunk may pad")
                    for i, (lo, hi, _, _) in enumerate(plan):
                        self.assertEqual(sum(p[i][3] for p in plans), hi - lo, "shards cover each real row once")


def _conflict_free(accesses) -> bool:
    """One shared-memory wavefront: (byte offset, bytes) per lane. Distinct 4-byte words on one bank conflict."""
    words_by_bank: dict[int, set[int]] = {}
    for offset, size in accesses:
        for word in range(offset // 4, (offset + size) // 4):
            words_by_bank.setdefault(word % 32, set()).add(word)
    return all(len(words) == 1 for words in words_by_bank.values())


class TestFp8GemmSmemBanks(unittest.TestCase):
    """CPU-only: the FP8 GEMM shared-memory layouts as written in grouped_prefill_fp8.cu are bank-conflict-free."""

    @classmethod
    def setUpClass(cls) -> None:
        src = (Path(__file__).resolve().parents[1] / "spark_ergo" / "csrc" / "grouped_prefill_fp8.cu").read_text()
        cls.c = {name: int(re.search(rf"constexpr int {name} = (\d+);", src).group(1))
                 for name in ("BLOCK_N", "BLOCK_K", "SEGMENT_ROWS", "A_SWZ_SHIFT", "EPI_PAD", "EPI_ROWS")}
        # Both A sites (cp.async write, ldmatrix read) must use the same swizzle.
        cls.swizzle_sites = len(re.findall(r"\^ \(\((?:r|R) >> A_SWZ_SHIFT\) & 1\)", src))

    def _ldmatrix_ok(self, shift: int) -> bool:
        row = self.c["BLOCK_K"]
        for r0 in range(0, self.c["SEGMENT_ROWS"], 16):
            for matrix in range(4):  # one ldmatrix.x4 phase per 8x16 B matrix
                lanes = range(8 * matrix, 8 * matrix + 8)
                rows = [r0 + (lane & 7) + 8 * ((lane >> 3) & 1) for lane in lanes]
                chunks = [((lane >> 4) & 1) ^ ((r >> shift) & 1) for lane, r in zip(lanes, rows)]
                if not _conflict_free([(r * row + c * 16, 16) for r, c in zip(rows, chunks)]):
                    return False
        return True

    def _cp_async_ok(self, shift: int) -> bool:
        per_row = self.c["BLOCK_K"] // 16
        for base in range(0, self.c["SEGMENT_ROWS"] * per_row, 8):  # 16 B stores: 8 threads per wavefront
            idx = range(base, base + 8)
            offsets = [(i // per_row) * self.c["BLOCK_K"] + ((i % per_row) ^ (((i // per_row) >> shift) & 1)) * 16
                       for i in idx]
            if not _conflict_free([(o, 16) for o in offsets]):
                return False
        return True

    def _epilogue_ok(self, ld: int) -> bool:
        for warp in range(8):
            for nh in range(2):
                for half in (range(16), range(16, 32)):  # float2 stores: one wavefront per half-warp
                    for row_off in range(0, self.c["EPI_ROWS"], 8):
                        if not _conflict_free([(((lane >> 2) + row_off) * ld * 4 + (warp * 16 + nh * 8 + 2 * (lane & 3)) * 4, 8)
                                               for lane in half]):
                            return False
        reads = all(_conflict_free([(lr * ld * 4 + lane * 16, 16) for lane in range(q * 8, q * 8 + 8)])
                    for lr in range(self.c["EPI_ROWS"]) for q in range(4))
        return reads and (ld * 4) % 16 == 0

    def test_a_tile_ldmatrix_and_cp_async_conflict_free(self) -> None:
        self.assertEqual(self.swizzle_sites, 2)
        self.assertTrue(self._ldmatrix_ok(self.c["A_SWZ_SHIFT"]))
        self.assertTrue(self._cp_async_ok(self.c["A_SWZ_SHIFT"]))
        self.assertFalse(self._ldmatrix_ok(1), "control: the old row-bit-1 swizzle is 2-way conflicted")

    def test_epilogue_tile_conflict_free(self) -> None:
        self.assertTrue(self._epilogue_ok(self.c["BLOCK_N"] + self.c["EPI_PAD"]))
        self.assertFalse(self._epilogue_ok(self.c["BLOCK_N"]), "control: the unpadded tile is conflicted")


class TestFp8GemmPipeline(unittest.TestCase):
    """CPU-only: the cp.async stage ring in fp8_gemm_tile is race-free with B decoded one K step ahead."""

    @classmethod
    def setUpClass(cls) -> None:
        src = (Path(__file__).resolve().parents[1] / "spark_ergo" / "csrc" / "grouped_prefill_fp8.cu").read_text()
        cls.stages = int(re.search(r"constexpr int STAGES = (\d+);", src).group(1))
        # Groups allowed pending: the pre-loop wait (before B(0) is decoded), then the in-loop wait.
        cls.waits = [cls.stages - int(w) for w in re.findall(r"cp_async_wait<STAGES - (\d+)>\(\)", src)]
        cls.refill = "issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES)" in src
        cls.dq_ahead = "dq_b(min(step + 1, k_steps - 1) % STAGES, b_next)" in src

    @staticmethod
    def _ring_ok(stages: int, pre_wait: int, loop_wait: int, k_steps: int) -> bool:
        """Replay: the prologue commits steps 0..stages-2 (one group each); iteration `step` waits, barriers, refills
        stage (step + stages - 1) % stages, then reads A(step) and B(step + 1). False if a read hits a step that has
        not landed or was overwritten, or a refill lands on a step some warp has yet to read."""
        resident = {s: s % stages for s in range(stages - 1)}  # step -> stage holding it
        committed = stages - 1
        landed = committed - pre_wait
        if landed < 1 or resident.get(0) != 0:  # B(0) is decoded before the loop
            return False
        for step in range(k_steps):
            landed = max(landed, committed - loop_wait)
            target = step + stages - 1
            stage = target % stages
            if any(st == stage and s >= step for s, st in resident.items()):
                return False
            resident = {s: st for s, st in resident.items() if st != stage}
            resident[target] = stage
            committed += 1
            for need in (step, min(step + 1, k_steps - 1)):
                if need >= landed or resident.get(need) != need % stages:
                    return False
        return True

    def test_dq_ahead_ring_is_race_free(self) -> None:
        self.assertTrue(self.refill and self.dq_ahead, "refill / dq-ahead lines changed: update this replay")
        self.assertEqual(len(self.waits), 2)
        pre, loop = self.waits
        for k_steps in (4, 5, 8, 33, 256):  # K = 128 .. 8192
            self.assertTrue(self._ring_ok(self.stages, pre, loop, k_steps), k_steps)
        self.assertFalse(self._ring_ok(self.stages, pre, pre, 32), "control: the dq-then-MMA wait misses B(step + 1)")


class TestGroupedPrefillFp8(unittest.TestCase):
    def test_compact_fp8_prefill_and_rmsnorm_match_reference(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for SM121 FP8 grouped prefill")
        if torch.cuda.get_device_capability(0) != (12, 1):
            self.skipTest("SM121 is required for grouped_prefill_fp8")

        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import grouped_prefill_fp8_compact

        ext = kernels.get_exl3_ext()
        device = torch.device("cuda")
        torch.manual_seed(42)

        rows, hidden, inter, experts, top_k = 192, 512, 256, 4, 4
        k_up, k_dn = 2, 3
        for mul1, mcg in ((False, True), (True, False)):
            with self.subTest(mul1=mul1, mcg=mcg):
                x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
                # Mix valid local experts [0..experts-1] and -1 (non-local EP4 routes)
                local_ids = torch.randint(-2, experts, (rows, top_k), device=device, dtype=torch.int64)
                local_ids = torch.where(local_ids < 0, torch.full_like(local_ids, -1), local_ids)
                weights = torch.rand((rows, top_k), device=device, dtype=torch.float32)

                up_tr = torch.randint(-32768, 32767, (experts, hidden // 16, inter // 16, 16 * k_up), dtype=torch.int16, device=device)
                dn_tr = torch.randint(-32768, 32767, (experts, inter // 16, hidden // 16, 16 * k_dn), dtype=torch.int16, device=device)
                up_suh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
                up_svh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
                dn_suh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
                dn_svh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
                # Include one outlier expert to test power-of-2 inv_scale_sq rescaling
                up_svh[2, 0] = 64.0
                dn_suh[2, 0] = 0.25

                safe_up_svh, inv_s2 = kernels.prepare_safe_moe_up_svh(up_svh, dn_suh)
                self.assertIsNotNone(inv_s2)
                up_ptrs = kernels.build_mgemm_ptr_tables(up_tr, up_suh, safe_up_svh)
                dn_ptrs = kernels.build_mgemm_ptr_tables(dn_tr, dn_suh, dn_svh)
                bits = kernels.build_mixedk_bit_tables(up_tr, k_up, k_dn)
                norm_scales = torch.randn((experts, hidden), dtype=torch.float32, device=device)

                compact_out, slot_pos = grouped_prefill_fp8_compact(
                    x, local_ids, up_ptrs, dn_ptrs, bits, inter, mul1, inv_s2,
                )
                got = kernels.ergo_ep_rmsnorm_combine_compact(
                    compact_out, norm_scales, slot_pos, local_ids, weights, eps=1e-12, out_dtype=torch.bfloat16,
                )

                # Reference via exact FP16/FP32 reconstruct + per-expert RMSNorm
                ref = torch.zeros((rows, hidden), device=device, dtype=torch.float32)
                for e in range(experts):
                    w_up = torch.empty((hidden, inter), dtype=torch.half, device=device)
                    w_dn = torch.empty((inter, hidden), dtype=torch.half, device=device)
                    ext.reconstruct(w_up, up_tr[e], k_up, mcg, mul1)
                    ext.reconstruct(w_dn, dn_tr[e], k_dn, mcg, mul1)
                    t_idx, k_idx = torch.nonzero(local_ids == e, as_tuple=True)
                    if t_idx.numel() == 0:
                        continue
                    xe = x.index_select(0, t_idx).to(torch.half)
                    xe_h = torch.empty_like(xe)
                    ext.had_r_128(xe, xe_h, up_suh[e], None, 1.0)
                    u = torch.mm(xe_h.float(), w_up.float()).to(torch.half)
                    u_h = torch.empty_like(u)
                    ext.had_r_128(u, u_h, None, safe_up_svh[e], 1.0)
                    act = torch.relu(u_h.float()).square().to(torch.half)
                    act_h = torch.empty_like(act)
                    ext.had_r_128(act, act_h, dn_suh[e], None, 1.0)
                    d = torch.mm(act_h.float(), w_dn.float()).to(torch.half)
                    d_h = torch.empty_like(d)
                    ext.had_r_128(d, d_h, None, dn_svh[e], 1.0)
                    d_f32 = d_h.float() * inv_s2[e]
                    normed = kernels._ergo_expert_rmsnorm_bf16(d_f32, norm_scales[e], 1e-12)
                    ref.index_add_(0, t_idx, normed * weights[t_idx, k_idx].unsqueeze(-1))

                self.assertTrue(torch.isfinite(got).all())
                rel_err = (got.float() - ref).norm() / ref.norm().clamp_min(1e-6)
                cos = torch.nn.functional.cosine_similarity(
                    got.float().reshape(-1), ref.float().reshape(-1), dim=0
                )
                # Synthetic 64x single-entry spike stresses ReLU^2 + FP8 row-amax; real layers hit ~0.021 / 0.9998.
                self.assertGreater(cos.item(), 0.985)
                self.assertLess(rel_err.item(), 0.18)

    def test_tp4_scatter_b128_and_ring_sum_match_reference(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for SM121 FP8 grouped prefill")
        if torch.cuda.get_device_capability(0) != (12, 1):
            self.skipTest("SM121 is required for grouped_prefill_fp8")

        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import (
            fp8_b128_add_inplace,
            fp8_b128_add_to_bf16,
            fp8_b128_row_bytes,
            grouped_prefill_fp8_compact,
            grouped_prefill_fp8_tp4_pack,
            pack_bf16_to_fp8_b128,
        )

        device = torch.device("cuda")
        torch.manual_seed(7)
        rows, hidden, inter, experts, top_k = 136, 512, 256, 8, 4
        k_up, k_dn = 2, 3
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
        shared = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
        topk_ids = torch.randint(0, experts, (rows, top_k), device=device, dtype=torch.int32)
        up_tr = torch.randint(-32768, 32767, (experts, hidden // 16, inter // 16, 16 * k_up), dtype=torch.int16, device=device)
        dn_tr = torch.randint(-32768, 32767, (experts, inter // 16, hidden // 16, 16 * k_dn), dtype=torch.int16, device=device)
        up_suh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
        up_svh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
        dn_suh = torch.randn((experts, inter), dtype=torch.float16, device=device) * 0.1
        dn_svh = torch.randn((experts, hidden), dtype=torch.float16, device=device) * 0.1
        safe_up_svh, inv_s2 = kernels.prepare_safe_moe_up_svh(up_svh, dn_suh)
        up_ptrs = kernels.build_mgemm_ptr_tables(up_tr, up_suh, safe_up_svh)
        dn_ptrs = kernels.build_mgemm_ptr_tables(dn_tr, dn_suh, dn_svh)
        bits = kernels.build_mixedk_bit_tables(up_tr, k_up, k_dn)

        # Compare scatter-b128 + 4-rank simulated ring sum vs compact FP8 * 4
        row_bytes = fp8_b128_row_bytes(hidden)
        pack0 = torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
        pack_bf16_to_fp8_b128(shared, pack0, slot_idx=0)
        grouped_prefill_fp8_tp4_pack(x, topk_ids, up_ptrs, dn_ptrs, bits, inter, False, inv_s2, pack0)

        # Simulate 4-rank ring sum: (pack0 + pack0) + pack0 + pack0 = 4 * pack0
        acc = pack0.clone()
        fp8_b128_add_inplace(acc, pack0, hidden)
        fp8_b128_add_inplace(acc, pack0, hidden)
        out_bf16 = torch.empty((rows, top_k + 1, hidden), dtype=torch.bfloat16, device=device)
        fp8_b128_add_to_bf16(out_bf16, acc, pack0, hidden)

        compact, sp = grouped_prefill_fp8_compact(x, topk_ids, up_ptrs, dn_ptrs, bits, inter, False, inv_s2)
        ref_routed = compact.index_select(0, sp.reshape(-1)).view(rows, top_k, hidden).float() * 4.0
        ref_shared = shared.float() * 4.0
        ref_all = torch.cat([ref_shared.unsqueeze(1), ref_routed], dim=1)
        cos = torch.nn.functional.cosine_similarity(out_bf16.float().reshape(-1), ref_all.reshape(-1), dim=0)
        rel = (out_bf16.float() - ref_all).norm() / ref_all.norm().clamp_min(1e-6)
        self.assertTrue(torch.isfinite(out_bf16).all())
        self.assertGreater(cos.item(), 0.999)
        self.assertLess(rel.item(), 0.03)


    def test_tp4_pack_bf16_token_rotation_partial_tiles_match_fp16_reference(self) -> None:
        torch = _require_sm121(self)
        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import fp8_b128_row_bytes, grouped_prefill_fp8_tp4_pack

        ext = kernels.get_exl3_ext()
        device = torch.device("cuda")
        torch.manual_seed(11)
        rows, hidden, inter, experts, top_k = 96, 512, 256, 8, 4
        # Route counts that are not multiples of 16: BLOCK_M 128/64/32 with a partial last m-tile,
        # a two-segment expert (130 = 128 + 2) and a single-route expert.
        counts = torch.tensor([1, 17, 33, 65, 130, 50, 47, 41])
        self.assertEqual(int(counts.sum()), rows * top_k)
        base_ids = torch.repeat_interleave(torch.arange(experts), counts)[torch.randperm(rows * top_k)]
        base_ids = base_ids.view(rows, top_k).to(device=device, dtype=torch.int32)
        row_bytes = fp8_b128_row_bytes(hidden)

        for mul1, mcg, all_valid in ((False, True, True), (True, False, True), (False, True, False)):
            with self.subTest(mul1=mul1, all_valid=all_valid):
                moe = _make_moe(torch, kernels, device, experts, hidden, inter)
                x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
                ids = base_ids.clone()
                if not all_valid:
                    ids.view(-1)[torch.randperm(rows * top_k, device=device)[:37]] = -1
                pack = torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
                grouped_prefill_fp8_tp4_pack(
                    x, ids, moe["up_ptrs"], moe["dn_ptrs"], moe["bits"], inter, mul1, moe["inv_s2"], pack,
                    all_valid=all_valid,
                )
                again = torch.zeros_like(pack)
                grouped_prefill_fp8_tp4_pack(
                    x, ids, moe["up_ptrs"], moe["dn_ptrs"], moe["bits"], inter, mul1, moe["inv_s2"], again,
                    all_valid=all_valid,
                )
                self.assertTrue(torch.equal(pack, again), "cp.async pipeline must be race-free and deterministic")
                got = _dequant_pack(pack[:, 1:], hidden)
                ref = _reference_routes(torch, ext, moe, x, ids, mcg, mul1)
                valid = ids >= 0

                self.assertTrue(torch.isfinite(got).all())
                self.assertFalse(bool(pack[:, 0].any()), "shared slot 0 must stay untouched")
                self.assertFalse(bool(pack[:, 1:][~valid].any()), "skipped routes must stay untouched")
                cos = torch.nn.functional.cosine_similarity(got[valid].reshape(-1), ref[valid].reshape(-1), dim=0)
                self.assertGreater(cos.item(), 0.99)
                # A wrongly skipped m-tile zeroes whole routes, which a global cosine can hide.
                row_cos = torch.nn.functional.cosine_similarity(got[valid], ref[valid], dim=-1)
                self.assertGreater(row_cos.min().item(), 0.9)

    def test_fused_act_fp8_block128_matches_fp8_emulated_reference(self) -> None:
        """Up epilogue writes block-128 E4M3 act + scales; the down K loop applies one scale per 128 K."""
        torch = _require_sm121(self)
        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import (
            fp8_b128_row_bytes,
            grouped_prefill_fp8_compact,
            grouped_prefill_fp8_tp4_pack,
        )

        ext = kernels.get_exl3_ext()
        device = torch.device("cuda")
        torch.manual_seed(5)
        # inter / 128 = 3 K blocks: two rescale steps in the down K loop.
        rows, hidden, inter, experts, top_k = 160, 512, 384, 8, 4
        row_bytes = fp8_b128_row_bytes(hidden)
        # Per-block act gains on even experts: moderate ones keep every block's contribution visible, so a wrong
        # block scale or rescale ratio shows in the cosine; 2^12 ones exercise the rescale's range (no inf/NaN).
        cases = {"moderate": (4.0, 0.25, 1.0), "wide": (4096.0, 1.0 / 4096.0, 1.0)}
        for (name, gains), (mul1, mcg) in zip(cases.items(), ((False, True), (True, False))):
            with self.subTest(gains=name, mul1=mul1):
                gain = torch.ones((experts, inter), device=device, dtype=torch.float16)
                for b, g in enumerate(gains):
                    gain[0::2, b * 128:(b + 1) * 128] = g
                moe = _make_moe(torch, kernels, device, experts, hidden, inter, dn_suh_gain=gain)
                x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
                ids = torch.randint(0, experts, (rows, top_k), device=device, dtype=torch.int32)
                args = (moe["up_ptrs"], moe["dn_ptrs"], moe["bits"], inter, mul1, moe["inv_s2"])

                pack = torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
                grouped_prefill_fp8_tp4_pack(x, ids, *args, pack)
                compact, slot_pos = grouped_prefill_fp8_compact(x, ids, *args)
                ref8 = _reference_routes(torch, ext, moe, x, ids, mcg, mul1, fp8=True)
                ref = _reference_routes(torch, ext, moe, x, ids, mcg, mul1)
                outs = {
                    # The pack also rounds the down output to block-128 E4M3; the compact output is BF16.
                    "tp4_pack": (_dequant_pack(pack[:, 1:], hidden), _q8_blocks(torch, ref8.view(-1, hidden), 128)),
                    "compact": (compact.float().index_select(0, slot_pos.reshape(-1).long()), ref8.view(-1, hidden)),
                }
                for path, (got, want) in outs.items():
                    got = got.reshape(-1, hidden)
                    self.assertTrue(bool(torch.isfinite(got).all()), path)
                    self.assertGreater(_cos(torch, got, want), 0.9995, path)
                    row_cos = torch.nn.functional.cosine_similarity(got, want, dim=-1)
                    self.assertGreater(row_cos.min().item(), 0.995, path)
                    if name == "moderate":
                        self.assertGreater(_cos(torch, got, ref.view(-1, hidden)), 0.99, path)
                self.assertFalse(bool(pack[:, 0].any()), "shared slot 0 must stay untouched")

    def test_final_rmsnorm_combine_matches_reference(self) -> None:
        torch = _require_sm121(self)
        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import (
            fp8_b128_final_rmsnorm_combine,
            fp8_b128_row_bytes,
            pack_bf16_to_fp8_b128,
        )

        device = torch.device("cuda")
        torch.manual_seed(3)
        rows, valid, top_k, experts, eps = 40, 37, 8, 16, 1e-5
        for hidden in (512, 8192):
            with self.subTest(hidden=hidden):
                row_bytes = fp8_b128_row_bytes(hidden)
                packs = []
                for _ in range(2):
                    pack = torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
                    for slot in range(top_k + 1):
                        src = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.5
                        pack_bf16_to_fp8_b128(src, pack, slot_idx=slot)
                    packs.append(pack)
                a_pack, b_pack = packs
                ids = torch.randint(0, experts, (rows, top_k), device=device, dtype=torch.int32)
                weights = torch.rand((rows, top_k), device=device)
                weights = weights / weights.sum(-1, keepdim=True)
                e_scale = torch.randn((experts, hidden), device=device) * 0.25 + 0.5
                s_scale = torch.randn((hidden,), device=device) * 0.25 + 0.5
                out = torch.full((rows, hidden), 7.0, device=device, dtype=torch.bfloat16)
                fp8_b128_final_rmsnorm_combine(
                    out, a_pack, b_pack, e_scale, s_scale, ids[:valid], weights[:valid], valid, eps,
                )

                v = _dequant_pack(a_pack, hidden) + _dequant_pack(b_pack, hidden)
                with mock.patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "0"}):
                    routed = kernels.ergo_expert_rmsnorm_combine(
                        v[:valid, 1:], e_scale, ids[:valid], weights[:valid], eps=eps, out_dtype=torch.bfloat16,
                    )
                shared = _shared_norm_bf16(torch, v[:valid, 0], s_scale, eps)
                ref = (routed.float() + shared.float()).to(torch.bfloat16).float()

                self.assertFalse(bool((out[valid:].float() != 0).any()), "padded tail rows must be zero")
                got = out[:valid].float()
                diff = (got - ref).abs()
                # Only reduction order differs from torch, so allow <= 2 BF16 ULP of the largest term.
                mag = torch.maximum(ref.abs(), torch.maximum(routed.float().abs(), shared.float().abs()))
                ulp = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0 ** -126))) - 7)
                self.assertTrue(bool((diff <= 2 * ulp).all()), f"max_abs_err={diff.max().item()}")
                self.assertGreater((got == ref).float().mean().item(), 0.98)
                cos = torch.nn.functional.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0)
                self.assertGreater(cos.item(), 0.9999)

    @_RING_TEST
    def test_ring_fused_matches_unfused_on_4_ranks(self) -> None:
        torch, dist, rank, group = _ring_setup(self)
        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import (
            fp8_b128_row_bytes,
            pack_bf16_to_fp8_b128,
            ring_fp8_b128_reduce_scatter,
            ring_fp8_b128_reduce_scatter_fused,
        )

        device = torch.device("cuda")
        hidden, top_k, experts, chunk, eps = 8192, 8, 16, 520, 1e-5
        valid_n = chunk - 3 if rank == 3 else chunk
        row_bytes = fp8_b128_row_bytes(hidden)

        torch.manual_seed(1000 + rank)
        pack = torch.zeros((4 * chunk, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
        for slot in range(top_k + 1):
            src = torch.randn((4 * chunk, hidden), device=device, dtype=torch.bfloat16) * 0.25
            pack_bf16_to_fp8_b128(src, pack, slot_idx=slot)
        pack = pack.view(4, chunk, top_k + 1, row_bytes)
        ids = torch.randint(0, experts, (valid_n, top_k), device=device, dtype=torch.int32)
        weights = torch.rand((valid_n, top_k), device=device)
        e_scale = torch.randn((experts, hidden), device=device) * 0.25 + 0.5
        s_scale = torch.randn((hidden,), device=device) * 0.25 + 0.5

        routes = ring_fp8_b128_reduce_scatter(pack.clone(), hidden, group=group, rank=rank, world_size=4)
        outs = [
            ring_fp8_b128_reduce_scatter_fused(
                pack.clone(), hidden, e_scale, s_scale, ids, weights, valid_n, eps,
                group=group, rank=rank, world_size=4, n_sub=n_sub,
            )
            for n_sub in (1, 4)
        ]
        torch.cuda.synchronize()

        # Sub-chunking only splits rows, so the FP8 hop arithmetic and the output bits are identical.
        self.assertTrue(torch.equal(outs[0], outs[1]))
        self.assertFalse(bool((outs[1][valid_n:].float() != 0).any()))
        # The unfused ring rounds the summed routes to BF16 before the norms; the fused hop keeps FP32.
        with mock.patch.dict(os.environ, {"SPARK_ERGO_TRITON_EXPERT_NORM": "0"}):
            routed = kernels.ergo_expert_rmsnorm_combine(
                routes[:valid_n, 1:], e_scale, ids, weights, eps=eps, out_dtype=torch.bfloat16,
            )
        shared = _shared_norm_bf16(torch, routes[:valid_n, 0].float(), s_scale, eps)
        ref = routed.float() + shared.float()
        got = outs[1][:valid_n].float()
        cos = torch.nn.functional.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0)
        rel = (got - ref).norm() / ref.norm().clamp_min(1e-6)
        self.assertGreater(cos.item(), 0.9999)
        self.assertLess(rel.item(), 1e-2)

    @_RING_TEST
    def test_ring_pipelined_matches_per_chunk_on_4_ranks(self) -> None:
        """Ping-pong overlap must not change a bit vs running the same micro-chunks one after another."""
        torch, dist, rank, group = _ring_setup(self)
        from spark_ergo.vllm_plugin import kernels
        from spark_ergo.vllm_plugin.grouped_prefill import (
            _cache,
            _micro_chunk_plan,
            clear_grouped_prefill_workspaces,
            fp8_b128_row_bytes,
            grouped_prefill_fp8_tp4_pack,
            grouped_prefill_fp8_tp4_pipelined,
            pack_bf16_to_fp8_b128,
            ring_fp8_b128_reduce_scatter_fused,
        )

        device = torch.device("cuda")
        # 3 micro-chunks of 1024: slot 0 is reused by the 13-row tail (padded to 16, rank 3 holds 1 real row).
        num_tokens, hidden, inter, experts, top_k, eps = 2061, 1024, 256, 16, 8, 1e-5
        row_bytes = fp8_b128_row_bytes(hidden)
        torch.manual_seed(0)  # same tokens, router and norms on every rank
        x = torch.randn((num_tokens, hidden), device=device, dtype=torch.bfloat16) * 0.25
        gate = torch.randn((hidden, experts), device=device) * 0.05
        e_scale = torch.randn((experts, hidden), device=device) * 0.25 + 0.5
        s_scale = torch.randn((hidden,), device=device) * 0.25 + 0.5
        torch.manual_seed(100 + rank)  # this rank's expert slices and shared-expert partial
        moe = _make_moe(torch, kernels, device, experts, hidden, inter)
        w_shared = torch.randn((hidden, hidden), device=device) * 0.02

        def shared_fn(xm):
            return (xm.float() @ w_shared).to(torch.bfloat16)

        def route_fn(xm):
            vals, ids = torch.topk(xm.float() @ gate, top_k, dim=-1)
            return torch.softmax(vals, dim=-1), ids.to(torch.int32)

        args = (moe["up_ptrs"], moe["dn_ptrs"], moe["bits"], inter, False, moe["inv_s2"])

        def per_chunk(micro_chunk):
            out = torch.empty((num_tokens, hidden), device=device, dtype=torch.bfloat16)
            for lo, hi, t_pad, valid_n in _micro_chunk_plan(num_tokens, micro_chunk, rank):
                xm = x[lo:hi]
                pack = torch.zeros((t_pad, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
                pack_bf16_to_fp8_b128(shared_fn(xm), pack, slot_idx=0)
                weights, ids = route_fn(xm)
                grouped_prefill_fp8_tp4_pack(xm, ids, *args, pack)
                chunk = t_pad // 4
                start = rank * chunk
                local = ring_fp8_b128_reduce_scatter_fused(
                    pack.view(4, chunk, top_k + 1, row_bytes), hidden, e_scale, s_scale,
                    ids[start:start + valid_n], weights[start:start + valid_n], valid_n, eps,
                    group=group, rank=rank, world_size=4,
                )
                full = torch.empty((t_pad, hidden), device=device, dtype=torch.bfloat16)
                dist.all_gather_into_tensor(full, local, group=group)
                out[lo:hi] = full[:hi - lo]
            return out

        outs = {}
        for micro_chunk in (1024, 1 << 20):
            with self.subTest(micro_chunk=micro_chunk):
                got = grouped_prefill_fp8_tp4_pipelined(
                    x, shared_fn, route_fn, *args, e_scale, s_scale, eps, micro_chunk=micro_chunk,
                    group=group, rank=rank, world_size=4,
                )
                want = per_chunk(micro_chunk)
                torch.cuda.synchronize()
                self.assertEqual(tuple(got.shape), (num_tokens, hidden))
                self.assertTrue(bool(torch.isfinite(got.float()).all()))
                self.assertTrue(torch.equal(got, want))
                outs[micro_chunk] = got
        # Micro-chunking only moves rows between ring shards (another FP8 hop order), so it stays close.
        self.assertGreater(_cos(torch, outs[1024], outs[1 << 20]), 0.999)

        clear_grouped_prefill_workspaces()
        self.assertFalse([k for k, v in _cache().items() if isinstance(v, torch.Tensor)])

    @_RING_TEST
    def test_ring_fp8_allreduce_matches_bf16_allreduce_on_4_ranks(self) -> None:
        torch, dist, rank, group = _ring_setup(self)
        from spark_ergo.vllm_plugin.grouped_prefill import ring_fp8_b128_allreduce_prefill

        device = torch.device("cuda")
        torch.manual_seed(2000 + rank)
        for num_tokens in (1029, 4096):  # 1029: padded to 1032, rank 3 shard holds 255 real rows
            with self.subTest(num_tokens=num_tokens):
                x = torch.randn((num_tokens, 2048), device=device, dtype=torch.bfloat16)
                got = ring_fp8_b128_allreduce_prefill(x, group=group, rank=rank, world_size=4)
                want = x.float()
                dist.all_reduce(want, group=group)
                torch.cuda.synchronize()
                self.assertEqual(tuple(got.shape), tuple(x.shape))
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertTrue(bool(torch.isfinite(got.float()).all()))
                # 4 E4M3 partials + 2 requantized hop sums: ~3 * 2.7% / 2 = 4% RMS relative error on the sum.
                rel = ((got.float() - want).norm() / want.norm()).item()
                self.assertLess(rel, 0.06)
                self.assertGreater(_cos(torch, got, want), 0.998)
                gathered = [torch.empty_like(got) for _ in range(4)]
                dist.all_gather(gathered, got.contiguous(), group=group)
                self.assertTrue(all(torch.equal(g, gathered[0]) for g in gathered), "ranks must agree bitwise")


if __name__ == "__main__":
    unittest.main()
