"""M20 W3 sm_121a FP8 flash prefill attention, CPU only (stdlib):

  FragmentTest   lane-level model of ldmatrix (.trans), prmt and mma.m16n8k32 (PTX fragment layouts) driven by the
                 kernel's exact swizzle / lane-address / byte-pack formulas: S = Q K^T and O = P V come out exact, and
                 every ldmatrix phase is bank-conflict-free
  GeometryTest   the kernel's CTA decode (reversed q-blocks, vLLM q-block numbering, tile ranges, splits, CTA-uniform
                 mask skip, per-element mask) visits every allowed (query, key) pair exactly once
  PlanTest       split planner and scratch sizes
  ProxyTest      FlashPrefillProxy routing with fake tensors, install / env gating
  SourceTest     C prototype vs ctypes argtypes, sm_121a PTX hygiene, kernel lines the models above mirror
  BenchTest      bench script helpers (nvcc command, ptxas spill gate, packed batch, FLOPs)
"""

from __future__ import annotations

import ctypes
import random
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import bench_flash_prefill_fp8_sm121 as bench  # noqa: E402
from spark_ergo.vllm_plugin import flash_prefill_fp8_sm121 as fp  # noqa: E402
from spark_ergo.vllm_plugin import prefill_long_ctx as plc  # noqa: E402

CU = ROOT / "spark_ergo" / "csrc" / "flash_prefill_fp8_sm121.cu"
SRC = CU.read_text(encoding="utf-8")


# ---- PTX fragment model (registers = 4-byte lists, byte 0 = least significant) ------------------------------------


def tile_off(row: int, chunk: int) -> int:
    return (row << 7) + ((chunk ^ (row & 7)) << 4)


def store_tile(mat: list[list[int]]) -> list[int]:
    """64 x 128-byte tile -> swizzled SMEM bytes (what the cp.async loader writes)."""
    buf = [0] * (64 * 128)
    for r, row in enumerate(mat):
        for c, b in enumerate(row):
            buf[tile_off(r, c >> 4) + (c & 15)] = b
    return buf


def ldmatrix_x4(buf: list[int], addrs: list[int], trans: bool) -> list[list[list[int]]]:
    """ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16: matrix m's 8 rows (16 bytes each) come from lanes 8m..8m+7.
    Non-trans: lane gets row lane/4, b16 cols 2(lane%4), +1. Trans: b16 element (row 2(lane%4), col lane/4) in the low
    half and (row 2(lane%4)+1, col lane/4) in the high half."""
    regs = [[[] for _ in range(4)] for _ in range(32)]
    for m in range(4):
        rows = [buf[addrs[8 * m + r]: addrs[8 * m + r] + 16] for r in range(8)]
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            regs[lane][m] = (rows[g][4 * t: 4 * t + 4] if not trans
                             else rows[2 * t][2 * g: 2 * g + 2] + rows[2 * t + 1][2 * g: 2 * g + 2])
    return regs


def byte_perm(x: list[int], y: list[int], sel: int) -> list[int]:
    both = x + y
    return [both[(sel >> (4 * i)) & 7] for i in range(4)]


def s8(b: int) -> int:
    return b - 256 if b > 127 else b


def mma(c: list[list[int]], a: list[list[list[int]]], b0: list[list[int]], b1: list[list[int]]) -> None:
    """mma.m16n8k32.row.col: a0/a2 rows g, a1/a3 rows g+8, k = 4t+i (+16 for a2/a3, b1); b n = g; c rows g / g+8,
    cols 2t, 2t+1. Bytes read as int8 (the layout is type-agnostic)."""
    A = [[0] * 32 for _ in range(16)]
    B = [[0] * 8 for _ in range(32)]
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for i in range(4):
            A[g][4 * t + i] = s8(a[lane][0][i])
            A[g + 8][4 * t + i] = s8(a[lane][1][i])
            A[g][16 + 4 * t + i] = s8(a[lane][2][i])
            A[g + 8][16 + 4 * t + i] = s8(a[lane][3][i])
            B[4 * t + i][g] = s8(b0[lane][i])
            B[16 + 4 * t + i][g] = s8(b1[lane][i])
    C = [[sum(A[r][k] * B[k][n] for k in range(32)) for n in range(8)] for r in range(16)]
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for e, (r, n) in enumerate(((g, 2 * t), (g, 2 * t + 1), (g + 8, 2 * t), (g + 8, 2 * t + 1))):
            c[lane][e] += C[r][n]


def rand_bytes(rng: random.Random, rows: int, cols: int) -> list[list[int]]:
    return [[rng.randrange(256) for _ in range(cols)] for _ in range(rows)]


def matmul_s8(a: list[list[int]], b_t: list[list[int]]) -> list[list[int]]:
    """a [m][k] x b_t [n][k]^T with int8 bytes."""
    return [[sum(s8(x) * s8(y) for x, y in zip(ra, rb)) for rb in b_t] for ra in a]


class FragmentTest(unittest.TestCase):
    def test_qk_fragments(self) -> None:
        rng = random.Random(1)
        Q, K = rand_bytes(rng, 16, 128), rand_bytes(rng, 64, 128)
        kbuf = store_tile(K)
        ref = matmul_s8(Q, K)
        # qf[ks][0..3] = Q[g][32ks+4t..], Q[g+8][32ks+4t..], Q[g][32ks+16+4t..], Q[g+8][32ks+16+4t..]
        qf = [[[Q[r][32 * ks + off + 4 * (lane & 3): 32 * ks + off + 4 * (lane & 3) + 4]
                for r, off in (((lane >> 2), 0), ((lane >> 2) + 8, 0), ((lane >> 2), 16), ((lane >> 2) + 8, 16))]
               for lane in range(32)] for ks in range(4)]
        for j in range(8):
            s = [[0] * 4 for _ in range(32)]
            for half in range(2):
                regs = ldmatrix_x4(kbuf, [tile_off(j * 8 + (lane & 7), half * 4 + (lane >> 3)) for lane in range(32)],
                                   False)
                mma(s, qf[2 * half], [r[0] for r in regs], [r[1] for r in regs])
                mma(s, qf[2 * half + 1], [r[2] for r in regs], [r[3] for r in regs])
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                key = 8 * j + 2 * t
                self.assertEqual(s[lane], [ref[g][key], ref[g][key + 1], ref[g + 8][key], ref[g + 8][key + 1]])

    def test_pv_fragments(self) -> None:
        rng = random.Random(2)
        P, V = rand_bytes(rng, 16, 64), rand_bytes(rng, 64, 128)
        vbuf = store_tile(V)
        ref = matmul_s8(P, [list(col) for col in zip(*V)])  # [16][128]
        # S-accumulator layout of P: n-tile j, lane (g, t): (g, 8j+2t), (g, 8j+2t+1), (g+8, 8j+2t), (g+8, 8j+2t+1)
        sp = [[[P[(lane >> 2) + 8 * (e >> 1)][8 * j + 2 * (lane & 3) + (e & 1)] for e in range(4)]
               for j in range(8)] for lane in range(32)]
        acc = [[[[0] * 4 for _ in range(32)] for _ in range(2)] for _ in range(8)]
        for kb in range(2):
            j0 = 4 * kb
            # pa[0] = e4m3x2(s[j0][0], s[j0][1]) | e4m3x2(s[j0+1][0], s[j0+1][1]) << 16, etc.
            pa = [[[x[j0][0], x[j0][1], x[j0 + 1][0], x[j0 + 1][1]], [x[j0][2], x[j0][3], x[j0 + 1][2], x[j0 + 1][3]],
                   [x[j0 + 2][0], x[j0 + 2][1], x[j0 + 3][0], x[j0 + 3][1]],
                   [x[j0 + 2][2], x[j0 + 2][3], x[j0 + 3][2], x[j0 + 3][3]]] for x in sp]
            for dg in range(8):
                regs = ldmatrix_x4(vbuf, [tile_off(kb * 32 + lane, dg) for lane in range(32)], True)
                b0e = [byte_perm(r[0], r[1], 0x6420) for r in regs]
                b0o = [byte_perm(r[0], r[1], 0x7531) for r in regs]
                b1e = [byte_perm(r[2], r[3], 0x6420) for r in regs]
                b1o = [byte_perm(r[2], r[3], 0x7531) for r in regs]
                mma(acc[dg][0], pa, b0e, b1e)
                mma(acc[dg][1], pa, b0o, b1o)
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            for dg in range(8):
                d = 16 * dg + 4 * t
                for e, row in ((0, g), (2, g + 8)):  # store_row_bf16 / store_row_f32 order
                    got = [acc[dg][0][lane][e], acc[dg][1][lane][e], acc[dg][0][lane][e + 1], acc[dg][1][lane][e + 1]]
                    self.assertEqual(got, ref[row][d: d + 4], (lane, dg, e))

    def test_ldmatrix_phases_conflict_free(self) -> None:
        patterns = {
            "k": [[tile_off(j * 8 + (lane & 7), half * 4 + (lane >> 3)) for lane in range(32)]
                  for j in range(8) for half in range(2)],
            "v": [[tile_off(kb * 32 + lane, dg) for lane in range(32)] for kb in range(2) for dg in range(8)],
        }
        for name, launches in patterns.items():
            for addrs in launches:
                for m in range(4):
                    banks = {(a >> 4) & 7 for a in addrs[8 * m: 8 * m + 8]}
                    self.assertEqual(len(banks), 8, name)

    def test_loader_rows_keep_swizzle(self) -> None:
        # issue(): dst = tile_off(ld_row, ld_chunk) + i * 16 rows; valid because (row + 16 i) & 7 == row & 7.
        for tid in range(128):
            for i in range(4):
                self.assertEqual(tile_off(tid >> 3, tid & 7) + i * 16 * 128, tile_off((tid >> 3) + 16 * i, tid & 7))


# ---- kernel CTA decode model ---------------------------------------------------------------------------------------


def kernel_ctas(reqs: list[tuple[int, int]], kv_heads: int, splits: int, window: int):
    """Yield what each CTA of flash_prefill_fp8_sm121 does, in dispatch (blockIdx.x) order."""
    qsl = [0]
    for q_len, _ in reqs:
        qsl.append(qsl[-1] + q_len)
    num_qb = fp.num_q_blocks(qsl[-1], len(reqs))
    for x in range(num_qb * kv_heads * splits):
        split, pair_rev = x % splits, x // splits
        kvh, qb = pair_rev % kv_heads, num_qb - 1 - pair_rev // kv_heads
        lo, hi = 0, len(reqs) - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if qsl[mid] // fp.BLOCK_Q + mid <= qb:
                lo = mid
            else:
                hi = mid - 1
        q_len, ctx = reqs[lo]
        q0 = (qb - (qsl[lo] // fp.BLOCK_Q + lo)) * fp.BLOCK_Q
        if q0 >= q_len:
            continue
        t_lo, t_hi = fp.cta_tiles(q0, q_len, ctx, window)
        t_begin, t_end = fp.split_range(t_lo, t_hi, split, splits)
        yield {"seq": lo, "kvh": kvh, "qb": qb, "q0": q0, "split": split, "tiles": range(t_begin, t_end),
               "q_len": q_len, "ctx": ctx}


def allowed(key: int, pos: int, window: int) -> bool:
    return key <= pos and (window == 0 or key > pos - window)


class GeometryTest(unittest.TestCase):
    def check_cover(self, reqs: list[tuple[int, int]], kv_heads: int, splits: int, window: int) -> None:
        seen: dict[tuple, int] = {}
        rows: dict[tuple, int] = {}
        for c in kernel_ctas(reqs, kv_heads, splits, window):
            n_valid = min(fp.BLOCK_Q, c["q_len"] - c["q0"])
            seq_len = c["q_len"] + c["ctx"]
            p_min = c["ctx"] + c["q0"]
            p_max = p_min + n_valid - 1
            for qi in range(n_valid):
                rows[(c["seq"], c["kvh"], c["q0"] + qi)] = rows.get((c["seq"], c["kvh"], c["q0"] + qi), 0) + 1
            for tile in c["tiles"]:
                k0 = tile * fp.BLOCK_N
                need_mask = k0 + fp.BLOCK_N - 1 > p_min or (window > 0 and k0 <= p_max - window)
                for qi in range(fp.BLOCK_Q):
                    pos = min(p_min + qi, p_max)
                    for key in range(k0, k0 + fp.BLOCK_N):
                        ok = allowed(key, pos, window)
                        if not need_mask:  # the CTA-uniform skip must not drop a mask (padding rows included)
                            self.assertTrue(ok and key < seq_len, (c, qi, key))
                        if ok and qi < n_valid:
                            k = (c["seq"], c["kvh"], c["q0"] + qi, key)
                            seen[k] = seen.get(k, 0) + 1
        for s, (q_len, ctx) in enumerate(reqs):
            for kvh in range(kv_heads):
                for i in range(q_len):
                    self.assertEqual(rows.get((s, kvh, i)), splits, (s, kvh, i))
                    pos = ctx + i
                    for key in range(pos + 1):
                        self.assertEqual(seen.pop((s, kvh, i, key), 0), int(allowed(key, pos, window)),
                                         (reqs, splits, window, s, i, key))
        self.assertFalse(seen, "keys visited outside any causal / window range")

    def test_single_and_packed_cover(self) -> None:
        cases = [
            ([(70, 0)], 1, 1, 0), ([(70, 0)], 2, 3, 0), ([(64, 130)], 2, 2, 0), ([(129, 33)], 1, 8, 0),
            ([(70, 200)], 2, 1, 64), ([(70, 200)], 2, 3, 100), ([(40, 0)], 1, 2, 1), ([(90, 300)], 1, 4, 7),
            ([(17, 5), (0, 9), (64, 0), (33, 190), (1, 0)], 2, 3, 0),
            ([(17, 5), (0, 9), (64, 0), (33, 190), (1, 0)], 2, 2, 50),
            ([(200, 64)], 1, 1, 512), ([(8, 0), (8, 0)], 1, 1, 0),
        ]
        for reqs, kv_heads, splits, window in cases:
            with self.subTest(reqs=reqs, splits=splits, window=window):
                self.check_cover(reqs, kv_heads, splits, window)

    def test_random_cover(self) -> None:
        rng = random.Random(7)
        for _ in range(25):
            reqs = [(rng.randrange(0, 60), rng.randrange(0, 150)) for _ in range(rng.randrange(1, 4))]
            if not sum(q for q, _ in reqs):
                continue
            self.check_cover(reqs, rng.choice((1, 2)), rng.choice((1, 2, 3, 5)), rng.choice((0, 0, 1, 9, 64, 77)))

    def test_reversed_dispatch_longest_first(self) -> None:
        ctas = [c for c in kernel_ctas([(2736, 0)], 2, 1, 0)]
        work = [len(c["tiles"]) for c in ctas]
        self.assertEqual(work, sorted(work, reverse=True))
        self.assertEqual((ctas[0]["q0"], ctas[0]["kvh"], ctas[1]["kvh"]), (2728, 0, 1))  # heads interleaved
        self.assertEqual(len(ctas), plc.attn_ctas(2736))

    def test_splits_adjacent_in_dispatch(self) -> None:
        ctas = list(kernel_ctas([(64, 1000)], 2, 4, 0))
        for i in range(0, len(ctas), 4):
            self.assertEqual({(c["qb"], c["kvh"]) for c in ctas[i: i + 4]}, {(ctas[i]["qb"], ctas[i]["kvh"])})
            self.assertEqual([c["split"] for c in ctas[i: i + 4]], [0, 1, 2, 3])


class PlanTest(unittest.TestCase):
    def test_tiles_and_scratch(self) -> None:
        self.assertEqual(fp.num_q_blocks(2736, 1), 343)
        self.assertEqual(fp.scratch_sizes(2736, 1, 2, 4), (343 * 2 * 4 * 64 * 128, 343 * 2 * 4 * 64, 343 * 2))
        self.assertEqual(fp.cta_tiles(0, 2736, 0, 0), (0, 1))
        self.assertEqual(fp.cta_tiles(2728, 2736, 100000, 0), (0, (100000 + 2735) // 64 + 1))
        self.assertEqual(fp.cta_tiles(2728, 2736, 100000, 512), ((100000 + 2728 - 511) // 64, (100000 + 2735) // 64 + 1))
        self.assertEqual(fp.cta_tiles(0, 5, 0, 0), (0, 1))  # partial q-block: p_max = ctx + 4
        self.assertEqual([fp.split_range(3, 4, s, 4) for s in range(4)], [(3, 3), (3, 3), (3, 3), (3, 4)])

    def test_plan_splits(self) -> None:
        self.assertEqual(fp.plan_splits(2736, 100000, 512, 2, 144), 1)  # local layers never split
        self.assertEqual(fp.plan_splits(2736, 0, 0, 2, 144), 1)  # ctx 0: overhead beats the wave tail
        # 684 CTAs on 144 slots: S=1 4.75 -> 5 waves of the full walk, S=4 19 quarter-walk waves.
        self.assertEqual(fp.plan_splits(2736, 100000, 0, 2, 144), 4)
        self.assertEqual(fp.plan_splits(2736, 100000, 0, 2, 144, max_splits=1), 1)
        for ctx in (16384, 38000, 76000, 100000):
            for slots in (96, 144, 192):
                self.assertIn(fp.plan_splits(2736, ctx, 0, 2, slots), range(1, fp.AUTO_MAX_SPLITS + 1))

    def test_env_parsing(self) -> None:
        self.assertIsNone(fp.parse_splits("auto"))
        self.assertEqual(fp.parse_splits("4"), 4)
        for bad in ("0", "9", "x"):
            with self.assertRaises(ValueError):
                fp.parse_splits(bad)
        self.assertEqual(fp.config_from_env({}), {"p_mode": "fp8", "stages": 2, "splits": None,
                                                  "min_tokens": plc.MIN_TOKENS})
        cfg = fp.config_from_env({"SPARK_ERGO_FLASH_PREFILL_P": "fp8x2", "SPARK_ERGO_FLASH_PREFILL_STAGES": "3",
                                  "SPARK_ERGO_FLASH_PREFILL_SPLITS": "2", "SPARK_ERGO_FLASH_PREFILL_MAX_SPLITS": "2"})
        self.assertEqual((cfg["p_mode"], cfg["stages"], cfg["splits"], cfg["max_splits"]), ("fp8x2", 3, 2, 2))
        with self.assertRaises(ValueError):
            fp.config_from_env({"SPARK_ERGO_FLASH_PREFILL_MAX_SPLITS": "0"})
        with self.assertRaises(ValueError):
            fp.config_from_env({"SPARK_ERGO_FLASH_PREFILL_P": "bf16"})
        self.assertEqual(fp.lib_path({"SPARK_ERGO_FLASH_PREFILL_LIB": "/x/lib.so"}), Path("/x/lib.so"))
        self.assertEqual(fp.lib_path({}), ROOT / "spark_ergo" / "csrc" / fp.LIB_NAME)


# ---- proxy ---------------------------------------------------------------------------------------------------------


FP8, BF16, U8 = "float8_e4m3fn", "bfloat16", "uint8"
FAKE_TORCH = types.SimpleNamespace(float8_e4m3fn=FP8, bfloat16=BF16, uint8=U8)


def T(shape: tuple, dtype: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(shape=shape, dtype=dtype, device=types.SimpleNamespace(index=0))


class _Kernel:
    def __init__(self) -> None:
        self.calls: list = []
        self.marker = "orig-attr"

    def __getitem__(self, grid: tuple):
        return lambda *a, **kw: self.calls.append((grid, a, kw)) or "orig"


class ProxyTest(unittest.TestCase):
    def setUp(self) -> None:
        patch = mock.patch.dict(sys.modules, {"torch": FAKE_TORCH})
        patch.start()
        self.addCleanup(patch.stop)
        self.tua = types.SimpleNamespace(kernel_unified_attention=_Kernel(),
                                         KVQuantMode=types.SimpleNamespace(FP8_PER_TENSOR="fp8pt"))
        self.run = mock.Mock(return_value="flash")
        self.ctx = 100000

    def proxy(self, **kw):
        kw = {"run": self.run, "ctx_fn": lambda rows: self.ctx, "slots_fn": lambda dev: 144, **kw}
        return fp.FlashPrefillProxy(self.tua, **kw)

    def kw(self, rows: int = 2736, **over) -> dict:
        kw = dict(query_ptr=T((rows, 16, 128), FP8), key_cache_ptr=T((900, 64, 2, 128), FP8),
                  value_cache_ptr=T((900, 64, 2, 128), FP8), output_ptr=T((rows, 16, 128), BF16),
                  block_tables_ptr="bt", seq_lens_ptr="sl", query_start_len_ptr="qsl", scale=0.088,
                  q_scale="qs", k_scale="ks", v_scale="vs", SLIDING_WINDOW=0, BLOCK_SIZE=64, HEAD_SIZE=128,
                  num_queries_per_kv=8, USE_CAUSAL=True, IS_3D=False, USE_SINKS=False, USE_SOFTCAP=False,
                  KV_QUANT_MODE="fp8pt", CHUNK_LOOKBACK=-1, k_scale_cache_ptr=None, BLOCK_M=64)
        kw.update(over)
        return kw

    def test_eligible_launch_runs_cuda(self) -> None:
        kw = self.kw()
        self.assertEqual(self.proxy()[(343, 2)](**kw), "flash")
        args, call_kw = self.run.call_args
        self.assertEqual(args, (kw["query_ptr"], kw["key_cache_ptr"], kw["value_cache_ptr"], kw["output_ptr"], "bt",
                                "sl", "qsl"))
        self.assertEqual(call_kw, dict(softmax_scale=0.088, sliding_window=0, q_scale="qs", k_scale="ks",
                                       v_scale="vs", splits=fp.plan_splits(2736, 100000, 0, 2, 144), stages=2,
                                       p_mode="fp8"))
        self.assertEqual(call_kw["splits"], 4)
        self.assertFalse(self.tua.kernel_unified_attention.calls)

    def test_fallbacks(self) -> None:
        cases = {
            "3d": self.kw(IS_3D=True), "small": self.kw(rows=128), "bf16_q": self.kw(query_ptr=T((2736, 16, 128), BF16)),
            "sinks": self.kw(USE_SINKS=True), "softcap": self.kw(USE_SOFTCAP=True), "kv_mode": self.kw(KV_QUANT_MODE=0),
            "noncausal": self.kw(USE_CAUSAL=False), "block48": self.kw(BLOCK_SIZE=48), "gqa4": self.kw(num_queries_per_kv=4),
            "d64": self.kw(HEAD_SIZE=64), "lookback": self.kw(CHUNK_LOOKBACK=4), "fp16_out": self.kw(
                output_ptr=T((2736, 16, 128), "float16")), "kv_scales": self.kw(k_scale_cache_ptr="per-head"),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                self.assertEqual(self.proxy()[(1, 2)](**kw), "orig")
        self.assertEqual(self.proxy()[(1, 2)]("positional"), "orig")
        self.run.assert_not_called()
        self.assertEqual(len(self.tua.kernel_unified_attention.calls), len(cases) + 1)

    def test_split_choice(self) -> None:
        p = self.proxy()
        p[(1, 2)](**self.kw(SLIDING_WINDOW=512))
        self.assertEqual(self.run.call_args.kwargs["splits"], 1)
        for ctx, want in ((None, 1), (8192, 1), (100000, 4)):
            self.ctx = ctx
            p[(1, 2)](**self.kw())
            self.assertEqual(self.run.call_args.kwargs["splits"], want, ctx)
        q = self.proxy(splits=2)
        q[(1, 2)](**self.kw())
        self.assertEqual(self.run.call_args.kwargs["splits"], 2)
        q[(1, 2)](**self.kw(SLIDING_WINDOW=512))
        self.assertEqual(self.run.call_args.kwargs["splits"], 1)

    def test_install(self) -> None:
        orig = self.tua.kernel_unified_attention
        self.assertTrue(fp.install_flash_prefill(self.tua, run=self.run))
        self.assertFalse(fp.install_flash_prefill(self.tua, run=self.run))
        proxy = self.tua.kernel_unified_attention
        self.assertIs(proxy.orig, orig)
        self.assertEqual(proxy.marker, "orig-attr")  # attribute passthrough

    def test_install_from_env(self) -> None:
        self.assertFalse(fp.install_from_env({}, self.tua))
        with mock.patch("builtins.print"):
            self.assertTrue(fp.install_from_env({"SPARK_ERGO_FLASH_PREFILL_FP8": "1",
                                                 "SPARK_ERGO_FLASH_PREFILL_P": "fp8x2"}, self.tua))
        self.assertEqual(self.tua.kernel_unified_attention.p_mode, "fp8x2")


# ---- source / bench ------------------------------------------------------------------------------------------------


_CTYPE = {"const void*": ctypes.c_void_p, "void*": ctypes.c_void_p, "cudaStream_t": ctypes.c_void_p,
          "float": ctypes.c_float, "int64_t": ctypes.c_int64, "int": ctypes.c_int}


class SourceTest(unittest.TestCase):
    def test_prototype_matches_ctypes(self) -> None:
        m = re.search(r'extern "C" const char\* spark_ergo_flash_prefill_fp8_sm121\((.*?)\)\s*\{', SRC, re.S)
        self.assertIsNotNone(m)
        params = [" ".join(p.split()) for p in m.group(1).split(",")]
        types_ = [_CTYPE[p.rsplit(" ", 1)[0]] for p in params]
        self.assertEqual(types_, fp.RUN_ARGTYPES)

    def test_ptx_hygiene(self) -> None:
        code = re.sub(r"//[^\n]*", "", SRC)
        self.assertNotIn("createpolicy", code, "createpolicy raises CUDA_ERROR_ILLEGAL_INSTRUCTION on GB10")
        for needle in ("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;",
                       "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", "ex2.approx.ftz.f32",
                       "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", "cvt.rn.satfinite.e4m3x2.f32"):
            self.assertIn(needle, SRC)

    def test_kernel_lines_the_models_mirror(self) -> None:
        for line in (
            "return (row << 7) + ((chunk ^ (row & 7)) << 4);",
            "ldsm_x4(k_base + tile_off(j * 8 + (lane & 7), half * 4 + (lane >> 3)), b0, b1, b2, b3);",
            "mma_e4m3(s[j], qf[2 * half], b0, b1);", "mma_e4m3(s[j], qf[2 * half + 1], b2, b3);",
            "ldsm_x4_trans(v_base + tile_off(kb * 32 + lane, dg), r0, r1, r2, r3);",
            "const uint32_t b0e = __byte_perm(r0, r1, 0x6420), b0o = __byte_perm(r0, r1, 0x7531);",
            "const uint32_t b1e = __byte_perm(r2, r3, 0x6420), b1o = __byte_perm(r2, r3, 0x7531);",
            "pa[0] = h0 | (h1 << 16);", "pa[2] = h4 | (h5 << 16);",
            'asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\\n" : "=h"(r) : "f"(x1), "f"(x0));',
            "const int qb = p.num_qb - 1 - pair_rev / p.kv_heads;",
            "if (__ldg(p.qsl + mid) / BLOCK_Q + mid <= qb) lo = mid;",
            "const int tile_lo = (window > 0 ? max(0, p_min - window + 1) : 0) / BLOCK_N;",
            "const int n_tiles = p_max / BLOCK_N - tile_lo + 1;",
            "const int t_begin = tile_lo + int(int64_t(n_tiles) * split / splits);",
            "if (k0 + BLOCK_N - 1 > p_min || (window > 0 && k0 <= p_max - window)) {",
            "if (key > pos || (window > 0 && key <= pos - window)) s[j][e] = neg_inf();",
            "const int pos_a = min(p_min + qi_a, p_max);",
        ):
            self.assertIn(line, SRC)


class BenchTest(unittest.TestCase):
    def test_nvcc_command(self) -> None:
        cmd = bench.nvcc_command("nvcc", Path("/tmp/lib.so"))
        self.assertEqual(cmd[:7], ["nvcc", "-O3", "-std=c++17", "-arch=sm_121a", "--expt-relaxed-constexpr",
                                   "-Xcompiler=-fPIC", "-shared"])
        self.assertIn("-Xptxas=-v", cmd)
        self.assertEqual(cmd[-3:], [str(CU), "-o", "/tmp/lib.so"])

    def test_spill_gate(self) -> None:
        name = "_ZN12_GLOBAL__N_123flash_prefill_fp8_sm121ILi2ELb0EEEvNS_6ParamsE"
        clean = (f"ptxas info    : Compiling entry function '{name}' for 'sm_121a'\n"
                 f"ptxas info    : Function properties for {name}\n"
                 "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                 "ptxas info    : Used 160 registers, used 1 barriers, 4 bytes smem, 512 bytes cmem[0]\n")
        rep = bench.spill_report(clean)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["kernels"][0]["registers"], 160)
        self.assertFalse(bench.spill_report(clean.replace("0 bytes spill stores", "8 bytes spill stores"))["ok"])
        self.assertFalse(bench.spill_report(clean.replace("0 bytes stack frame", "16 bytes stack frame"))["ok"])
        self.assertFalse(bench.spill_report("")["ok"])

    def test_packed_and_flops(self) -> None:
        for t in (2736, 4096, 300):
            seqs = bench.packed_seqs(t, 100000)
            self.assertEqual(sum(q for q, _ in seqs), t)
            self.assertEqual([c for _, c in seqs], [100000, 50000, 0])
        self.assertEqual(bench.flops(1, 0), 4 * 16 * 128)
        self.assertEqual(bench.flops(3, 10, window=2), 4 * 16 * 128 * 6)
        args = bench.parse_args(["check"])
        self.assertEqual((args.tokens, args.ctx, args.min_cos, args.max_abs), (2736, [0, 16384, 38000, 76000, 100000],
                                                                              0.9999, 0.015))


if __name__ == "__main__":
    unittest.main()
