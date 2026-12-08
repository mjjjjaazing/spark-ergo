"""grouped_prefill_fp8_v3: CPU contracts (ABI, constants, dispatch, NVFP4B16E8 codec, pipeline, budgets) + SM121 parity."""

from __future__ import annotations

import ctypes
import math
import os
import random
import re
import unittest
from pathlib import Path

from scripts import bench_grouped_prefill_v2 as v2b
from scripts import bench_grouped_prefill_v3 as bench
from spark_ergo.vllm_plugin import prefill_comm_v2 as pc
import tests.test_grouped_prefill_fp8 as v1_tests
from tests.test_grouped_prefill_v2 import _exports

REPO = Path(__file__).resolve().parents[1]
V2_SRC = (REPO / "spark_ergo" / "csrc" / "grouped_prefill_fp8_v2.cu").read_text()
V3_SRC = (REPO / "spark_ergo" / "csrc" / "grouped_prefill_fp8_v3.cu").read_text()
V3_CODE = re.sub(r"//[^\n]*", "", V3_SRC)
C = {name: int(re.search(rf"constexpr int {name} = (\d+);", V3_CODE).group(1)) for name in ("THREADS", "BLOCK_N", "BK", "MAXM")}
C["STAGES"] = int(re.search(r"#define SPARK_ERGO_V3_STAGES (\d+)", V3_CODE).group(1))
STAGES = C["STAGES"]


class TestV3Abi(unittest.TestCase):
    def test_ctypes_signatures_match_c(self) -> None:
        exports = _exports(V3_SRC)
        self.assertEqual(set(bench.V3_SIGNATURES), set(exports))
        for name, (argtypes, _) in bench.V3_SIGNATURES.items():
            with self.subTest(name=name):
                self.assertEqual(len(argtypes), len(exports[name]))
                for ctype, decl in zip(argtypes, exports[name]):
                    if ctype is ctypes.c_int64:
                        self.assertTrue(decl.startswith("int64_t"), decl)
                    elif ctype is ctypes.c_int:
                        self.assertTrue(decl.startswith("int "), decl)
                    else:
                        self.assertTrue("*" in decl or decl.startswith("cudaStream_t"), decl)

    def test_constants_match_c(self) -> None:
        for name, value in (("FLAG_SHARED_UP_SUH", bench.SHARED_UP_SUH), ("FLAG_EVICT_FIRST", bench.EVICT_FIRST),
                            ("FLAG_BLOCK_K64", bench.BLOCK_K64), ("FLAG_BALANCED", bench.BALANCED),
                            ("FLAG_FINE_M", bench.FINE_M), ("FLAG_LEAD2", bench.LEAD2),
                            ("STAGE_PREP", bench.STAGE_PREP), ("STAGE_ROT", bench.STAGE_ROT),
                            ("STAGE_UP", bench.STAGE_UP), ("STAGE_DOWN", bench.STAGE_DOWN),
                            ("STAGE_ALL", bench.STAGE_ALL), ("OUT_FP8B128", bench.OUT_FP8B128),
                            ("OUT_NVFP4B16E8", bench.OUT_NVFP4B16E8), ("OUT_F32", bench.OUT_F32)):
            self.assertEqual(int(re.search(rf"\b{name} = (\d+)", V3_CODE).group(1)), value, name)
        self.assertEqual(C, dict(THREADS=256, BLOCK_N=128, BK=64, STAGES=3, MAXM=128))

    def test_v2_flag_bits_keep_their_meaning(self) -> None:
        # SPARK_ERGO_MOE_V2_FLAGS values carry over: v3 only adds bits above v2's.
        self.assertEqual((bench.SHARED_UP_SUH, bench.EVICT_FIRST, bench.BLOCK_K64, bench.BALANCED),
                         (v2b.SHARED_UP_SUH, v2b.EVICT_FIRST, v2b.BLOCK_K64, v2b.BALANCED))
        self.assertEqual(bench.V2_PROD_FLAGS, 7)

    def test_out_codes_follow_prefill_comm(self) -> None:
        self.assertEqual(bench.OUT_FP8B128, pc.FP8B128)
        self.assertNotIn(bench.OUT_NVFP4B16E8, set(pc.FORMATS.values()) | {pc.BF16, pc.NONE})
        self.assertNotIn(bench.OUT_F32, set(pc.FORMATS.values()) | {pc.BF16, pc.NONE})

    def test_no_extern_c_struct_from_anonymous_namespace(self) -> None:
        anon = V3_SRC[V3_SRC.index("namespace {"):V3_SRC.index("} // namespace")]
        local_types = set(re.findall(r"\b(?:struct|enum)\s+(\w+)", anon))
        self.assertTrue({"Projection", "Segments", "PrepArgs", "Workspace", "Launch"} <= local_types)
        for name, params in _exports(V3_SRC).items():
            for p in params:
                self.assertFalse(set(re.findall(r"\w+", p)) & local_types, (name, p))

    def test_no_l2_cache_policy(self) -> None:
        # createpolicy.fractional.L2::evict_first raises CUDA_ERROR_ILLEGAL_INSTRUCTION on GB10 sm_121a.
        self.assertNotIn("createpolicy", V3_CODE)
        self.assertNotIn("cp_async_stream", V3_CODE)
        self.assertIn("cp.async.cg.shared.global.L2::256B", V3_CODE)


class TestTileDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        body = re.search(r"if \(fine_m\) \{(.*?)\n    \} else \{(.*?)\n    \}", V3_CODE, re.S)
        parse = lambda text: [(int(a) if a else 0, int(b)) for a, b in  # noqa: E731
                              re.findall(r"(?:count > (\d+)\) )?SPARK_ERGO_V3_TILE\((\d+)\)", text)]
        cls.fine, cls.coarse = parse(body.group(1)), parse(body.group(2))

    def _c_tile(self, table, count: int) -> int:
        return next(tile for threshold, tile in table if count > threshold)

    def test_dispatch_matches_c(self) -> None:
        self.assertEqual([t for _, t in self.fine], [128, 96, 80, 64, 48, 32])
        self.assertEqual([t for _, t in self.coarse], [128, 64, 32])
        for count in range(1, 129):
            self.assertEqual(self._c_tile(self.fine, count), bench.tile_for(count, True), count)
            self.assertEqual(self._c_tile(self.coarse, count), bench.tile_for(count, False), count)

    def test_min_valid_matches_c(self) -> None:
        self.assertIn("return block_m == 128 ? 65 : block_m == 96 ? 81 : block_m == 80 ? 65 : block_m >= 48 ? 33 : 1;",
                      V3_CODE)
        c_eval = lambda b: 65 if b == 128 else 81 if b == 96 else 65 if b == 80 else 33 if b >= 48 else 1  # noqa: E731
        for tile in bench.FINE_TILES:
            self.assertEqual(bench.min_valid(tile), c_eval(tile))
            # Unguarded m-tiles hold rows for every count either policy dispatches to this tile.
            lowest = min(c for c in range(1, 129) if tile in (bench.tile_for(c, True), bench.tile_for(c, False)))
            self.assertLessEqual(bench.min_valid(tile), lowest, tile)

    def test_fine_block_m_issues_the_same_mmas_as_coarse(self) -> None:
        # The K loop runs an m-tile iff m * 16 < MIN_VALID || m * 16 < valid_m (v2 and v3), so both policies issue
        # exactly ceil(count / 16) m-tiles: fine BLOCK_M removes guards, not padded MMA rows.
        guard = "if (m * 16 < MIN_VALID || m * 16 < valid_m)"
        self.assertEqual(V2_SRC.count(guard), 2)
        self.assertEqual(V3_CODE.count(guard), 2)
        for count in range(1, 129):
            for fine in (False, True):
                self.assertEqual(bench.issued_m_tiles(bench.tile_for(count, fine), count), math.ceil(count / 16))


def _gauss(h: int, seed: int, scale: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    return [pc.f32(scale * rng.gauss(0.0, 1.0) / max(1e-3, rng.random()) ** 0.25) for _ in range(h)]


class TestNvfp4b16e8Codec(unittest.TestCase):
    def test_row_bytes(self) -> None:
        self.assertEqual(bench.row_bytes(bench.OUT_NVFP4B16E8, 8192), 4672)
        self.assertEqual(bench.row_bytes(bench.OUT_NVFP4B16E8, 8192, 1), 4704)
        self.assertEqual(bench.row_bytes(bench.OUT_FP8B128, 8192), pc.row_bytes(pc.FP8B128, 8192))
        self.assertEqual(bench.row_bytes(bench.OUT_F32, 8192), 32768)
        for h in range(128, 8193, 128):
            for n in (0, 1):
                rb = bench.row_bytes(bench.OUT_NVFP4B16E8, h, n)
                self.assertEqual(rb % 16, 0, h)
                self.assertGreaterEqual(bench.nvfp4b16e8_base_bytes(h), h // 2 + h // 16 + h // 128)
        self.assertIn("return (int64_t(h) / 2 + h / 16 + h / 128 + 15) / 16 * 16;", V3_CODE)

    def test_group_exponent_bounds_the_group_scale(self) -> None:
        values = [0.0, 1e-45, 1e-40, 2688.0 * 2.0 ** -130, 2688.0, 2688.0 * 4, 2688.0 * 0.75, 1.0, 1e-6, 3e30]
        values += [pc.f32(random.Random(i).uniform(0, 10) ** random.Random(i + 1).uniform(-20, 20)) for i in range(400)]
        for gmax in values:
            e = bench.group_exponent(gmax)
            r = pc.f32(gmax / 2688.0)
            self.assertTrue(1 <= e <= 254, gmax)
            self.assertGreaterEqual(2.0 ** (e - 127), r, gmax)
            if r >= 2.0 ** -126:
                self.assertLess(2.0 ** (e - 127), 2 * r, gmax)  # tight: at most one binade above r

    def test_e2m1_count_form_matches_prefill_comm(self) -> None:
        # The kernel's e2m1_code counts 7 thresholds; prefill_comm's e2m1_encode is a select chain.
        self.assertIn("uint32_t(a > 0.25f) + uint32_t(a >= 0.75f) + uint32_t(a > 1.25f) + uint32_t(a >= 1.75f) +",
                      V3_CODE)
        self.assertIn("uint32_t(a > 2.5f) + uint32_t(a >= 3.5f) + uint32_t(a > 5.0f);", V3_CODE)
        count = lambda x: sum((abs(x) > 0.25, abs(x) >= 0.75, abs(x) > 1.25, abs(x) >= 1.75,  # noqa: E731
                               abs(x) > 2.5, abs(x) >= 3.5, abs(x) > 5.0))
        for k in range(-160, 161):
            for x in (k / 16.0, math.nextafter(k / 16.0, math.inf), math.nextafter(k / 16.0, -math.inf)):
                idx = count(x)
                self.assertEqual(pc.e2m1_encode(x), idx | (8 if x < 0 and idx else 0), x)

    def test_roundtrip_error_bound_and_sideband(self) -> None:
        h = 1024
        for seed in range(4):
            row = _gauss(h, seed, scale=0.05)
            row[300] = pc.f32(400.0)  # sink channel far above the rest
            for ol in ((), (300,), (300, 7)):
                data = bench.ref_encode_nvfp4b16e8(row, ol)
                self.assertEqual(len(data), bench.row_bytes(bench.OUT_NVFP4B16E8, h, len(ol)))
                got = bench.ref_decode_nvfp4b16e8(data, h, ol)
                for ch in ol:
                    self.assertEqual(got[ch], row[ch])
                for b in range(h // 16):
                    eff = pc.E4M3[data[h // 2 + b]] * 2.0 ** (data[h // 2 + h // 16 + b // 8] - 127)
                    for i in range(16 * b, 16 * b + 16):
                        if i not in ol:
                            self.assertLessEqual(abs(got[i] - row[i]), eff * (1.0 + 2 ** -20), (seed, ol, i))
                # The side band keeps the sink from zeroing the rest of its 16-block (block scale 400 / 6 > 16 * |x|).
                rest = [i for i in range(288, 304) if i != 300]
                snr = bench.snr_db([row[i] for i in rest], [got[i] for i in rest])
                if 300 in ol:
                    self.assertGreater(snr, 12.0, (seed, ol))
                else:
                    self.assertLess(snr, 1.0, "control: without the side band the sink block collapses")

    def test_study_prefers_b16e8_over_b32h(self) -> None:
        study = bench.format_study(n_rows=1, hidden=1024, seed=3, outliers=(300,))
        single, ring = study["single_snr_db"], study["ring_snr_db"]
        self.assertGreater(single["nvfp4b16e8"], single["nvfp4b32h"] + 0.5)
        self.assertGreater(single["nvfp4b16e8"], single["nvfp4b16"] - 0.5)
        self.assertGreater(ring["nvfp4b16e8 local + wire (v3 direct)"], ring["nvfp4b32h local + wire"])
        # The honest cost: an FP4 local pack is noisier than today's FP8 local pack + FP4 wire.
        self.assertGreater(ring["fp8b128 local, nvfp4b16 wire (today)"], ring["nvfp4b16e8 local + wire (v3 direct)"])


class TestV3Pipeline(unittest.TestCase):
    """Both K-loop orders keep the 3-stage ring race-free (replay of commits, waits, refills and reads)."""

    @staticmethod
    def _ring_ok(stages: int, pre_wait: int, loop_wait: int, k_steps: int, ahead: bool) -> bool:
        """ahead=True (v2 order): B(0) is decoded before the loop and step reads A/B(step) + B(step + 1).
        ahead=False (LEAD2): step reads only stage `step`."""
        resident = {s: s % stages for s in range(stages - 1)}
        committed = stages - 1
        landed = committed - pre_wait
        if ahead and (landed < 1 or resident.get(0) != 0):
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
            for need in ((step, min(step + 1, k_steps - 1)) if ahead else (step,)):
                if need >= landed or resident.get(need) != need % stages:
                    return False
        return True

    def test_both_orders(self) -> None:
        self.assertIn("if constexpr (LEAD2) cp_async_wait<STAGES - 2>();\n        else cp_async_wait<STAGES - 3>();",
                      V3_CODE)
        self.assertIn("issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);", V3_CODE)
        self.assertIn("if constexpr (LEAD2) dq_b(stage, 0, b_cur);", V3_CODE)
        self.assertIn("else if constexpr (!LEAD2) dq_b(min(step + 1, k_steps - 1) % STAGES, 0, b_next);", V3_CODE)
        self.assertIn("if constexpr (!LEAD2) dq_b(0, 0, b_cur);", V3_CODE)
        self.assertIn("static_assert(STAGES == 3 || STAGES == 4,", V3_CODE)
        for s in (3, 4):  # default build and the -DSPARK_ERGO_V3_STAGES=4 A/B build
            for k_steps in (1, 2, 3, 16, 128):  # K = 64 .. 8192
                self.assertTrue(self._ring_ok(s, s - 2, s - 3, k_steps, ahead=True), (s, k_steps))
                self.assertTrue(self._ring_ok(s, s - 2, s - 2, k_steps, ahead=False), (s, k_steps))
        self.assertFalse(self._ring_ok(3, 1, 1, 16, ahead=True), "control: v2 order needs step + 1 landed")


class TestV3Budgets(unittest.TestCase):
    def test_smem_fits_two_ctas(self) -> None:
        self.assertIn("return STAGES * (MAXM * BK + (BK / 16) * (BLOCK_N / 16) * 32 * bits);", V3_CODE)
        self.assertIn("return pipe_smem_bytes(bits) + MAXM * (kb_count + 1) * int(sizeof(float));", V3_CODE)
        for bits in (2, 3, 4):
            c_pipe = C["STAGES"] * (C["MAXM"] * C["BK"] + (C["BK"] // 16) * (C["BLOCK_N"] // 16) * 32 * bits)
            self.assertEqual(bench.pipe_smem_bytes(bits), c_pipe)
            self.assertGreaterEqual(bench.pipe_smem_bytes(bits), 32 * (128 + 8) * 4, "epilogue tile fits")
            for kb in (1, 1024 // 128):
                smem = bench.proj_smem_bytes(bits, kb)
                self.assertLessEqual(smem, 48 * 1024, (bits, kb))
                self.assertLessEqual(2 * (smem + 1024), v2b.SMEM_PER_SM, (bits, kb))
        # The 4-stage A/B build keeps 2 CTAs/SM for the deployed widths (up 2-bit, kb 1; down 3-bit, kb 8), not 4-bit.
        for bits, kb in ((2, 1), (3, 1), (2, 8), (3, 8)):
            self.assertLessEqual(2 * (bench.proj_smem_bytes(bits, kb, stages=4) + 1024), v2b.SMEM_PER_SM, (bits, kb))
        self.assertGreater(2 * (bench.proj_smem_bytes(4, 8, stages=4) + 1024), v2b.SMEM_PER_SM)
        # Never more than v2's MAXM 128 / BLOCK_K 64 launch.
        self.assertLessEqual(bench.proj_smem_bytes(4, 8), v2b.proj_smem_bytes(64, 128, 8))


class TestGroupedPrefillV3Cuda(unittest.TestCase):
    """SM121: v3 FP8 variants byte-identical to v2, NVFP4B16E8 byte-identical to its torch twin. Needs the built libs
    (bench --build-only): SPARK_ERGO_V2_LIB / SPARK_ERGO_V3_LIB or the /tmp defaults."""

    def setUp(self) -> None:
        self.torch = v1_tests._require_sm121(self)
        v2_path = Path(os.environ.get("SPARK_ERGO_V2_LIB", v2b.DEFAULT_V2_LIB))
        v3_path = Path(os.environ.get("SPARK_ERGO_V3_LIB", bench.DEFAULT_V3_LIB))
        if not v2_path.exists() or not v3_path.exists():
            self.skipTest("needs the built v2 and v3 libraries")
        self.v2_lib = v2b.load_lib(v2_path, v2b.V2_SIGNATURES)
        self.v3_lib = v2b.load_lib(v3_path, bench.V3_SIGNATURES)

    def _case(self, shared: bool):
        torch = self.torch
        device = torch.device("cuda")
        rows, top_k, experts, hidden = 136, 4, 8, 512
        # Every fine tile (32, 48, 64, 80, 96, 128) and a 128 + 22 split.
        counts = torch.tensor([1, 17, 40, 56, 72, 88, 120, 150])
        ids = torch.repeat_interleave(torch.arange(experts), counts)[torch.randperm(rows * top_k)]
        ids = ids.view(rows, top_k).to(device=device, dtype=torch.int32)
        args = type("A", (), dict(layer_file=None, experts=experts, hidden=hidden, inter=256, seed=7))
        w = v2b.make_weights(torch, args, device, shared)
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
        pack = lambda fmt, n=0: torch.zeros((rows, top_k + 1, bench.row_bytes(fmt, hidden, n)),  # noqa: E731
                                            dtype=torch.uint8, device=device)
        return w, x, ids, pack

    def test_fp8_variants_bit_exact_vs_v2(self) -> None:
        torch = self.torch
        for shared in (True, False):
            w, x, ids, pack = self._case(shared)
            rows, top_k = ids.shape
            sh = bench.SHARED_UP_SUH if shared else 0
            ref = pack(bench.OUT_FP8B128)
            v2b.V2Path(torch, self.v2_lib, w, rows, top_k, (bench.V2_PROD_FLAGS & ~1) | sh, 128)(x, ids, ref)
            for name, (flags, max_rows) in bench.VARIANTS.items():
                with self.subTest(shared=shared, variant=name):
                    path = bench.V3Path(torch, self.v3_lib, w, rows, top_k, flags | sh, max_rows)
                    got = pack(bench.OUT_FP8B128)
                    path(x, ids, got)
                    self.assertTrue(torch.equal(got, ref))
                    prep = v2b.route_prep_parity(torch, path, ids, w["experts"])
                    self.assertTrue(all(v for v in prep.values() if isinstance(v, bool)), prep)
                    if shared:
                        rot = tuple(t.clone() for t in path.rotated(rows))
                        again = pack(bench.OUT_FP8B128)
                        path(x, ids, again, pre_rotated=rot)
                        self.assertTrue(torch.equal(again, ref))

    def test_nvfp4b16e8_matches_exact_torch_encoding(self) -> None:
        torch = self.torch
        w, x, ids, pack = self._case(True)
        rows, top_k = ids.shape
        hidden = w["hidden"]
        for flags in (bench.EVICT_FIRST | bench.FINE_M | bench.LEAD2, bench.EVICT_FIRST):
            for ol in ((), (300,), (0, 300, 511)):
                with self.subTest(flags=flags, outliers=ol):
                    path = bench.V3Path(torch, self.v3_lib, w, rows, top_k, flags | bench.SHARED_UP_SUH, 128)
                    f32 = pack(bench.OUT_F32)
                    path(x, ids, f32, out_fmt=bench.OUT_F32)
                    nv = pack(bench.OUT_NVFP4B16E8, len(ol))
                    ol_dev = torch.tensor(ol, dtype=torch.int32, device=x.device) if ol else None
                    path(x, ids, nv, out_fmt=bench.OUT_NVFP4B16E8, outliers=ol_dev)
                    vals = f32[:, 1:].contiguous().view(torch.float32).view(-1, hidden)
                    want = bench.encode_nvfp4b16e8(torch, vals, ol)
                    self.assertTrue(torch.equal(nv[:, 1:].reshape(-1, nv.shape[-1]), want))
                    self.assertTrue(torch.equal(nv[:, 0], torch.zeros_like(nv[:, 0])), "slot 0 untouched")
                    # The torch twin agrees with the pure-Python reference codec on a few rows.
                    for r in (0, 77, vals.shape[0] - 1):
                        self.assertEqual(bytes(want[r].cpu().tolist()), bench.ref_encode_nvfp4b16e8(vals[r].tolist(), ol))


if __name__ == "__main__":
    unittest.main()
