"""grouped_prefill_fp8_v2: CPU contracts (segments, route order, ABI, SMEM banks, pipeline, budgets) + SM121 parity."""

from __future__ import annotations

import ctypes
import os
import random
import re
import unittest
from pathlib import Path

from scripts import bench_grouped_prefill_v2 as bench
import tests.test_grouped_prefill_fp8 as v1_tests

REPO = Path(__file__).resolve().parents[1]
V1_SRC = (REPO / "spark_ergo" / "csrc" / "grouped_prefill_fp8.cu").read_text()
V2_SRC = (REPO / "spark_ergo" / "csrc" / "grouped_prefill_fp8_v2.cu").read_text()


def _exports(src: str) -> dict[str, list[str]]:
    """extern "C" function name -> normalized parameter declarations."""
    out = {}
    for m in re.finditer(r'extern "C" [^(]*?\b(\w+)\(([^)]*)\)\s*\{', src):
        params = re.sub(r"//[^\n]*", "", m.group(2))
        out[m.group(1)] = [" ".join(p.split()) for p in params.split(",") if p.strip()]
    return out


class TestSegmentPlan(unittest.TestCase):
    def test_every_count_and_policy(self) -> None:
        for max_rows in (128, 160):
            for balanced in (False, True):
                for count in range(0, 3000):
                    with self.subTest(max_rows=max_rows, balanced=balanced, count=count):
                        plan = bench.segment_plan([count], max_rows, balanced)
                        lens = [n for _, _, n in plan]
                        self.assertEqual(sum(lens), count)
                        self.assertTrue(all(0 < n <= max_rows for n in lens))
                        self.assertLessEqual(len(plan), bench.ceil_div(count, max_rows))
                        self.assertEqual([s for _, s, _ in plan], [sum(lens[:i]) for i in range(len(lens))])
                        # 16-row MMA tiles: no policy adds m-tiles over the minimum ceil(count / 16).
                        self.assertEqual(sum(bench.ceil_div(n, 16) for n in lens), bench.ceil_div(count, 16))
                        if balanced and lens:
                            self.assertTrue(all(n % 16 == 0 for n in lens[:-1]))

    def test_fixed_128_is_v1(self) -> None:
        rng = random.Random(3)
        counts = [rng.randrange(0, 400) for _ in range(256)]
        plan = bench.segment_plan(counts)
        row_ends = [sum(counts[:e + 1]) for e in range(256)]
        seg_ends = [sum(bench.ceil_div(c, 128) for c in counts[:e + 1]) for e in range(256)]
        for seg, (expert, start, rows) in enumerate(plan):
            e = next(i for i, end in enumerate(seg_ends) if seg < end)  # v1's device binary search
            first = (row_ends[e - 1] + (seg - seg_ends[e - 1]) * 128) if e else seg * 128
            self.assertEqual((expert, start, rows), (e, first, min(row_ends[e] - first, 128)))

    def test_capacity_bounds_every_policy(self) -> None:
        rng = random.Random(5)
        for trial in range(300):
            experts, rows, top_k = 256, rng.choice((1, 7, 100, 2048, 4096)), 8
            hot = rng.uniform(0.0, 1.5)
            weights = [1.0 / (i + 1) ** hot for i in range(experts)]
            counts = [0] * experts
            for _ in range(rows):
                for e in rng.choices(range(experts), weights, k=top_k):
                    counts[e] += 1
            routes = rows * top_k
            for max_rows in (128, 160):
                for balanced in (False, True):
                    self.assertLessEqual(len(bench.segment_plan(counts, max_rows, balanced)),
                                         bench.segment_capacity(routes, experts, max_rows))

    def test_bigger_segments_drop_tail_segments(self) -> None:
        counts = [150] * 100 + [100] * 156  # 129..160-route experts: two v1 segments each, one at 160
        self.assertEqual(len(bench.segment_plan(counts, 128)), 356)
        self.assertEqual(len(bench.segment_plan(counts, 160)), 256)


class TestRouteOrder(unittest.TestCase):
    def test_matches_stable_argsort(self) -> None:
        rng = random.Random(11)
        for top_k, experts in ((1, 4), (4, 8), (8, 256)):
            flat = [rng.randrange(-1, experts + 1) for _ in range(top_k * 97)]  # includes skipped ids -1, experts
            tok, slot, pos = bench.stable_route_order(flat, top_k, experts)
            order = sorted((i for i, e in enumerate(flat) if 0 <= e < experts), key=lambda i: (flat[i], i))
            self.assertEqual(tok, [i // top_k for i in order])
            self.assertEqual(slot, [i % top_k + 1 for i in order])
            for i, e in enumerate(flat):
                self.assertEqual(pos[i], order.index(i) if 0 <= e < experts else -1)


class TestV2Abi(unittest.TestCase):
    def test_every_v1_export_is_a_drop_in(self) -> None:
        v1, v2 = _exports(V1_SRC), _exports(V2_SRC)
        self.assertEqual(len(v1), 6)
        for name, params in v1.items():
            with self.subTest(name=name):
                self.assertIn(name, v2)
                self.assertEqual(v2[name], params)

    def test_ctypes_signatures_match_c(self) -> None:
        exports = _exports(V2_SRC)
        self.assertEqual(set(bench.V2_SIGNATURES), set(exports))
        for name, (argtypes, _) in bench.V2_SIGNATURES.items():
            with self.subTest(name=name):
                self.assertEqual(len(argtypes), len(exports[name]))
                for ctype, decl in zip(argtypes, exports[name]):
                    if ctype is ctypes.c_int64:
                        self.assertTrue(decl.startswith("int64_t"), decl)
                    elif ctype is ctypes.c_int:
                        self.assertTrue(decl.startswith("int "), decl)
                    elif ctype is ctypes.c_float:
                        self.assertTrue(decl.startswith("float "), decl)
                    else:
                        self.assertTrue("*" in decl or decl.startswith("cudaStream_t"), decl)

    def test_flag_values_match_c(self) -> None:
        for name, value in (("FLAG_SHARED_UP_SUH", bench.SHARED_UP_SUH), ("FLAG_EVICT_FIRST", bench.EVICT_FIRST),
                            ("FLAG_BLOCK_K64", bench.BLOCK_K64), ("FLAG_BALANCED", bench.BALANCED),
                            ("STAGE_PREP", bench.STAGE_PREP), ("STAGE_ROT", bench.STAGE_ROT),
                            ("STAGE_UP", bench.STAGE_UP), ("STAGE_DOWN", bench.STAGE_DOWN),
                            ("STAGE_ALL", bench.STAGE_ALL)):
            self.assertEqual(int(re.search(rf"\b{name} = (\d+)", V2_SRC).group(1)), value, name)

    def test_build_uses_dockerfile_flags(self) -> None:
        dockerfile = (REPO / "docker" / "Dockerfile").read_text()
        line = next(l for l in dockerfile.splitlines() if "nvcc" in l)
        cmd = bench.nvcc_command(Path("a.cu"), Path("a.so"), Path("h"), Path("t"))
        for flag in line.split()[1:]:
            if flag.startswith("-") and flag != "\\":
                self.assertIn(flag, cmd)
        self.assertIn("-Xptxas=-v", cmd)


class TestV2SmemBanks(unittest.TestCase):
    """The A-stage swizzles as written in a_swz<BK> are conflict-free for ldmatrix reads and cp.async writes."""

    @classmethod
    def setUpClass(cls) -> None:
        body = re.search(r"int a_swz\(int r, int c\) \{(.*?)\n\}", V2_SRC, re.S).group(1)
        cls.k64 = re.search(r"BK == 64\) return (c \^ [^;]+);", body).group(1)
        cls.k32 = re.search(r"else return (c \^ [^;]+);", body).group(1)

    @staticmethod
    def _swz(expr: str, r: int, c: int) -> int:
        return eval(expr, {}, {"r": r, "c": c})  # noqa: S307 - expression parsed from our own source

    def _ldmatrix_ok(self, expr: str, bk: int, rows: int) -> bool:
        for r0 in range(0, rows, 16):
            for sub in range(bk // 32):
                for matrix in range(4):
                    lanes = range(8 * matrix, 8 * matrix + 8)
                    rr = [r0 + (lane & 7) + 8 * ((lane >> 3) & 1) for lane in lanes]
                    cc = [self._swz(expr, r, 2 * sub + ((lane >> 4) & 1)) for lane, r in zip(lanes, rr)]
                    if not v1_tests._conflict_free([(r * bk + c * 16, 16) for r, c in zip(rr, cc)]):
                        return False
        return True

    def _cp_async_ok(self, expr: str, bk: int, rows: int) -> bool:
        per_row = bk // 16
        for base in range(0, rows * per_row, 8):
            offs = [(i // per_row) * bk + self._swz(expr, i // per_row, i % per_row) * 16 for i in range(base, base + 8)]
            if not v1_tests._conflict_free([(o, 16) for o in offs]):
                return False
        return True

    def test_both_block_k(self) -> None:
        for expr, bk in ((self.k32, 32), (self.k64, 64)):
            with self.subTest(bk=bk):
                self.assertTrue(self._ldmatrix_ok(expr, bk, 160))
                self.assertTrue(self._cp_async_ok(expr, bk, 160))
                self.assertTrue(all(0 <= self._swz(expr, r, c) < bk // 16 for r in range(160) for c in range(bk // 16)))
        self.assertFalse(self._ldmatrix_ok(self.k32, 64, 32), "control: the BK 32 swizzle conflicts at BK 64")

    def test_bk32_swizzle_is_v1(self) -> None:
        shift = int(re.search(r"constexpr int A_SWZ_SHIFT = (\d+);", V1_SRC).group(1))
        self.assertEqual(self.k32, f"c ^ ((r >> {shift}) & 1)")


class TestV2Pipeline(unittest.TestCase):
    """The stage ring stays race-free with B decoded 32 K ahead, for both stage depths."""

    def test_ring(self) -> None:
        self.assertIn("return bk == 64 ? 3 : 5;", V2_SRC)
        waits = [int(w) for w in re.findall(r"cp_async_wait<STAGES - (\d+)>\(\)", V2_SRC)]
        self.assertEqual(waits, [2, 3])
        self.assertIn("issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES)", V2_SRC)
        self.assertIn("if (sub + 1 < SUBS) dq_b(step % STAGES, sub + 1, b_next);", V2_SRC)
        self.assertIn("else dq_b(min(step + 1, k_steps - 1) % STAGES, 0, b_next);", V2_SRC)
        for bk in (32, 64):
            stages = bench.stages_for(bk)
            for k in (128, 1024, 8192):  # each iteration reads stages step and step + 1, as v1's replay checks
                self.assertTrue(v1_tests.TestFp8GemmPipeline._ring_ok(stages, stages - 2, stages - 3, k // bk), (bk, k))


class TestV2Budgets(unittest.TestCase):
    def test_tp4_smem_fits_two_ctas(self) -> None:
        for bk in (32, 64):
            for max_rows in (128, 160):
                for kb in (1, 1024 // 128):  # up, TP4 down (inter 1024)
                    smem = bench.proj_smem_bytes(bk, max_rows, kb)
                    with self.subTest(bk=bk, max_rows=max_rows, kb=kb, smem=smem):
                        self.assertLessEqual(smem, 48 * 1024)
                        self.assertLessEqual(2 * (smem + 1024), bench.SMEM_PER_SM)
        self.assertEqual(bench.proj_smem_bytes(32, 128, 1) - 128 * 2 * 4,
                         5 * (128 * 32 + 2 * (128 // 16) * (16 * 4) * 2), "v1 PIPE_SMEM")

    def test_workspace_layout(self) -> None:
        dims = (4096, 8, 256, 8192, 1024, 128)
        off_s, total_s = bench.workspace_layout(*dims, True)
        off_p, total_p = bench.workspace_layout(*dims, False)
        self.assertTrue(all(o % 256 == 0 for o in off_s + off_p))
        self.assertEqual(total_p - total_s, (4096 * 8 - 4096) * (8192 + 4))  # 7/8 of rot_fp8 + its scales
        self.assertEqual(len(off_s), len(bench.WORKSPACE_REGIONS))


class TestPtxasParse(unittest.TestCase):
    def test_entries_and_device_functions(self) -> None:
        text = """ptxas info    : Compiling entry function '_Z3fooPf' for 'sm_121a'
ptxas info    : Function properties for _Z3fooPf
    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, used 1 barriers, 400 bytes cmem[0]
ptxas info    : Function properties for _ZN12_GLOBAL__N_113fp8_gemm_tileILi2EEEvv
    96 bytes stack frame, 40 bytes spill stores, 44 bytes spill loads
"""
        report = bench.parse_ptxas(text)
        self.assertEqual(report["_Z3fooPf"], {"stack": 8, "spill_stores": 0, "spill_loads": 0, "regs": 128})
        self.assertEqual(report["_ZN12_GLOBAL__N_113fp8_gemm_tileILi2EEEvv"]["spill_stores"], 40)


class TestGroupedPrefillV2Cuda(unittest.TestCase):
    """SM121 parity of every v2 variant against v1. Needs SPARK_ERGO_V2_LIB (bench --build-only output)."""

    def test_all_variants_bit_exact_vs_v1(self) -> None:
        torch = v1_tests._require_sm121(self)
        lib_path = Path(os.environ.get("SPARK_ERGO_V2_LIB", bench.DEFAULT_V2_LIB))
        v1_path = next((p for p in bench.V1_LIB_CANDIDATES if p.exists()), None)
        if not lib_path.exists() or v1_path is None:
            self.skipTest("needs the built v1 and v2 libraries")
        v1_lib, v2_lib = bench.load_lib(v1_path, bench.V1_SIGNATURES), bench.load_lib(lib_path, bench.V2_SIGNATURES)
        device = torch.device("cuda")
        rows, top_k, experts = 136, 4, 8
        # Partial m-tiles, a 160-row tile, a 128 + 22 split and a single-route expert.
        counts = torch.tensor([1, 17, 33, 65, 130, 150, 100, 48])
        ids = torch.repeat_interleave(torch.arange(experts), counts)[torch.randperm(rows * top_k)]
        ids = ids.view(rows, top_k).to(device=device, dtype=torch.int32)
        args = type("A", (), dict(layer_file=None, experts=experts, hidden=512, inter=256, seed=7))
        for shared_weights in (True, False):
            w = bench.make_weights(torch, args, device, shared_weights)
            self.assertEqual(bench.suh_shared(torch, v2_lib, w, device), shared_weights)
            x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16) * 0.25
            row_bytes = 512 + 512 // 32
            ref = torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)
            bench.V1Path(torch, v1_lib, w, rows, top_k)(x, ids, ref)
            for name, (flags, max_rows) in bench.VARIANTS.items():
                flags |= bench.SHARED_UP_SUH if shared_weights else 0
                with self.subTest(shared=shared_weights, variant=name):
                    path = bench.V2Path(torch, v2_lib, w, rows, top_k, flags, max_rows)
                    got = torch.zeros_like(ref)
                    path(x, ids, got)
                    self.assertTrue(torch.equal(got, ref))
                    prep = bench.route_prep_parity(torch, path, ids, experts)
                    self.assertTrue(all(v for v in prep.values() if isinstance(v, bool)), prep)


if __name__ == "__main__":
    unittest.main()
