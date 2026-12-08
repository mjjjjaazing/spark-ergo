"""grouped_prefill_fp8_v4: CPU contracts (ABI, flags, layout, budgets, source invariants, FP4 reference) + SM121 parity."""

from __future__ import annotations

import ctypes
import itertools
import math
import os
import random
import re
import unittest
from pathlib import Path

from scripts import bench_grouped_prefill_v2 as v2b
from scripts import bench_grouped_prefill_v3 as v3b
from scripts import bench_grouped_prefill_v4 as bench
from spark_ergo.vllm_plugin import prefill_comm_v2 as pc
import tests.test_grouped_prefill_fp8 as v1_tests
import tests.test_grouped_prefill_v3 as v3_tests
from tests.test_grouped_prefill_v2 import _exports

CSRC = Path(__file__).resolve().parents[1] / "spark_ergo" / "csrc"
V3_SRC = (CSRC / "grouped_prefill_fp8_v3.cu").read_text()
V4_SRC = (CSRC / "grouped_prefill_fp8_v4.cu").read_text()
V3_CODE = re.sub(r"//[^\n]*", "", V3_SRC)
V4_CODE = re.sub(r"//[^\n]*", "", V4_SRC)
SMEM_BUDGET = v2b.SMEM_PER_SM  # 100 KiB / SM, 1 KiB reserved per CTA


def _fp8_build(code: str) -> str:
    """The source the default build compiles: drops `#if SPARK_ERGO_V4_ENABLE_FP4_MMA` blocks (nesting aware)."""
    out, stack = [], []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            stack.append(s == "#if SPARK_ERGO_V4_ENABLE_FP4_MMA")
            continue
        if s.startswith("#endif"):
            stack.pop()
            continue
        if not any(stack):
            out.append(line)
    return "\n".join(out)


def _func(code: str, name: str) -> str:
    """Normalized text of the definition of `name` (signature through its closing brace)."""
    m = re.search(rf"\b[\w:<>*&]+\s+{name}\s*\(", code)
    depth, i = 1, m.end()
    while depth:
        depth += {"(": 1, ")": -1}.get(code[i], 0)
        i += 1
    i = code.index("{", i)
    depth, j = 1, i + 1
    while depth:
        depth += {"{": 1, "}": -1}.get(code[j], 0)
        j += 1
    return " ".join(code[m.start():j].split())


class TestV4Abi(unittest.TestCase):
    def test_ctypes_signatures_match_c(self) -> None:
        exports = _exports(V4_SRC)
        self.assertEqual(set(bench.V4_SIGNATURES), set(exports))
        for name, (argtypes, _) in bench.V4_SIGNATURES.items():
            with self.subTest(name=name):
                self.assertEqual(len(argtypes), len(exports[name]))
                for ctype, decl in zip(argtypes, exports[name]):
                    if ctype is ctypes.c_int64:
                        self.assertTrue(decl.startswith("int64_t"), decl)
                    elif ctype is ctypes.c_int:
                        self.assertTrue(decl.startswith("int "), decl)
                    else:
                        self.assertTrue("*" in decl or decl.startswith("cudaStream_t"), decl)

    def test_v3_abi_pattern_kept(self) -> None:
        v3, v4 = _exports(V3_SRC), _exports(V4_SRC)
        for suffix in ("row_bytes", "suh_all_equal", "workspace_bytes", "workspace_offsets"):
            self.assertEqual(v4[f"spark_ergo_grouped_prefill_fp8_v4_{suffix}"],
                             v3[f"spark_ergo_grouped_prefill_fp8_v3_{suffix}"], suffix)
        self.assertEqual(v4["spark_ergo_grouped_prefill_fp8_tp4_v4"], v3["spark_ergo_grouped_prefill_fp8_tp4_v3"])
        # kernel_info: same arity, `flags` where v3 took `lead2`.
        self.assertEqual([p.replace("flags", "lead2") for p in v4["spark_ergo_grouped_prefill_fp8_v4_kernel_info"]],
                         v3["spark_ergo_grouped_prefill_fp8_v3_kernel_info"])

    def test_constants_match_c(self) -> None:
        names = {"FLAG_SHARED_UP_SUH": bench.SHARED_UP_SUH, "FLAG_EVICT_FIRST": bench.EVICT_FIRST,
                 "FLAG_BLOCK_K64": bench.BLOCK_K64, "FLAG_BALANCED": bench.BALANCED, "FLAG_FINE_M": bench.FINE_M,
                 "FLAG_LEAD2": bench.LEAD2, "FLAG_DOWN_N256": bench.DOWN_N256, "FLAG_DOWN_N512": bench.DOWN_N512,
                 "FLAG_INTERLEAVE_DQ": bench.INTERLEAVE_DQ, "FLAG_FP4_UP": bench.FP4_UP,
                 "FLAG_FP4_DOWN": bench.FP4_DOWN, "STAGE_PREP": bench.STAGE_PREP, "STAGE_ROT": bench.STAGE_ROT,
                 "STAGE_UP": bench.STAGE_UP, "STAGE_DOWN": bench.STAGE_DOWN, "STAGE_ALL": bench.STAGE_ALL,
                 "OUT_FP8B128": bench.OUT_FP8B128, "OUT_NVFP4B16E8": bench.OUT_NVFP4B16E8, "OUT_F32": bench.OUT_F32,
                 "OUT_ACT": bench.OUT_ACT, "OUT_ACT4": bench.OUT_ACT4}
        for name, value in names.items():
            self.assertEqual(int(re.search(rf"\b{name} = (-?\d+)", V4_CODE).group(1)), value, name)
        for name in ("THREADS", "BLOCK_N", "BK", "MAXM", "EPI_ROWS", "EPI_ROWS_NL", "FP4_SC_CHUNK"):
            self.assertEqual(int(re.search(rf"constexpr int {name} = (\d+);", V4_CODE).group(1)), getattr(bench, name))
        self.assertEqual(int(re.search(r"#define SPARK_ERGO_V4_STAGES (\d+)", V4_CODE).group(1)), bench.STAGES)
        self.assertIn("constexpr int EPI_LD = BLOCK_N + EPI_PAD;", V4_CODE)
        self.assertEqual(bench.EPI_LD, 128 + int(re.search(r"constexpr int EPI_PAD = (\d+);", V4_CODE).group(1)))
        self.assertIn("constexpr float FP4_G_DIV = 2688.0f;", V4_CODE)
        self.assertEqual(bench.FP4_G_DIV, 6 * 448.0)

    def test_flag_bits(self) -> None:
        # v3 bits keep their meaning (SPARK_ERGO_MOE_V3 flag values carry over); v4 adds distinct higher bits.
        self.assertEqual((bench.SHARED_UP_SUH, bench.EVICT_FIRST, bench.BLOCK_K64, bench.BALANCED, bench.FINE_M,
                          bench.LEAD2), (v3b.SHARED_UP_SUH, v3b.EVICT_FIRST, v3b.BLOCK_K64, v3b.BALANCED, v3b.FINE_M,
                                         v3b.LEAD2))
        new = (bench.DOWN_N256, bench.DOWN_N512, bench.INTERLEAVE_DQ, bench.FP4_UP, bench.FP4_DOWN)
        self.assertTrue(all(b & (b - 1) == 0 and b > v3b.LEAD2 for b in new))
        self.assertEqual(len(set(new)), len(new))
        self.assertEqual((bench.OUT_FP8B128, bench.OUT_NVFP4B16E8, bench.OUT_F32),
                         (v3b.OUT_FP8B128, v3b.OUT_NVFP4B16E8, v3b.OUT_F32))
        self.assertEqual(bench.V3_REF[1] | bench.SHARED_UP_SUH, 51)
        for name, (flags, max_rows) in {**bench.VARIANTS, **bench.FP4_VARIANTS}.items():
            self.assertFalse(flags & bench.SHARED_UP_SUH, name)
            self.assertIn(max_rows, (96, 128), name)

    def test_no_extern_c_struct_from_anonymous_namespace(self) -> None:
        anon = V4_SRC[V4_SRC.index("namespace {"):V4_SRC.index("} // namespace")]
        local_types = set(re.findall(r"\b(?:struct|enum)\s+(\w+)", anon))
        self.assertTrue({"Projection", "Segments", "PrepArgs", "Workspace", "Launch", "V4Flags", "OutFmt"} <= local_types)
        for name, params in _exports(V4_SRC).items():
            for p in params:
                self.assertFalse(set(re.findall(r"\w+", p)) & local_types, (name, p))
        # Every export lives after the anonymous namespace.
        self.assertNotIn('extern "C"', anon)

    def test_no_l2_cache_policy(self) -> None:
        # createpolicy.fractional.L2::evict_first raises CUDA_ERROR_ILLEGAL_INSTRUCTION on GB10 sm_121a.
        self.assertNotIn("createpolicy", V4_CODE)
        self.assertNotIn("cp_async_stream", V4_CODE)
        self.assertIn("cp.async.cg.shared.global.L2::256B", V4_CODE)

    def test_fp4_isolated_from_the_default_build(self) -> None:
        self.assertIn("#ifndef SPARK_ERGO_V4_ENABLE_FP4_MMA\n#define SPARK_ERGO_V4_ENABLE_FP4_MMA 0\n#endif", V4_CODE)
        fp8 = _fp8_build(V4_CODE)
        for token in ("e2m1x2", "mxf4", "block_scale", "kind::", "fp4_gemm_tile", "store_nvfp4_operand", "OUT_ACT4>"):
            self.assertNotIn(token, fp8, token)
        self.assertIn("fp8_gemm_tile", fp8)
        # The FP4 MMA PTX sits behind the architecture guard too.
        mma = V4_CODE.index("kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64")
        self.assertLess(V4_CODE.rindex("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200", 0, mma),
                        mma)
        self.assertGreater(V4_CODE.rindex("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200", 0, mma),
                           V4_CODE.rindex("#endif", 0, mma))
        self.assertIn("(flags & (FLAG_FP4_UP | FLAG_FP4_DOWN)) && !SPARK_ERGO_V4_ENABLE_FP4_MMA", V4_CODE)


class TestV4Layout(unittest.TestCase):
    def test_out_row_bytes(self) -> None:
        self.assertEqual(_func(V4_CODE, "out_row_bytes"), _func(V3_CODE, "out_row_bytes"))
        self.assertEqual(_func(V4_CODE, "nvfp4b16e8_base_bytes"), _func(V3_CODE, "nvfp4b16e8_base_bytes"))
        self.assertEqual(bench.row_bytes(bench.OUT_FP8B128, 8192), pc.row_bytes(pc.FP8B128, 8192))
        self.assertEqual(bench.row_bytes(bench.OUT_NVFP4B16E8, 8192), 4672)
        self.assertEqual(bench.row_bytes(bench.OUT_NVFP4B16E8, 8192, 1), 4704)
        self.assertEqual(bench.row_bytes(bench.OUT_F32, 8192), 32768)
        for fmt in (bench.OUT_ACT, bench.OUT_ACT4, 1, 7):
            with self.assertRaises(ValueError):
                bench.row_bytes(fmt, 8192)

    def test_workspace_is_v3s(self) -> None:
        self.assertEqual(_func(V4_CODE, "carve_workspace"), _func(V3_CODE, "carve_workspace"))
        self.assertEqual(_func(V4_CODE, "segment_capacity"), _func(V3_CODE, "segment_capacity"))
        # FP4 operands + E4M3 scales fit the front of v3's FP8 regions; the scale arrays stay 16-byte aligned.
        for rows, top_k, hidden, inter in ((2736, 8, 8192, 1024), (136, 4, 1024, 512), (1, 8, 512, 512)):
            routes = rows * top_k
            self.assertLessEqual(rows * hidden // 2 + rows * hidden // 16, rows * hidden)
            self.assertLessEqual(routes * inter // 2 + routes * inter // 16, routes * inter)
            self.assertEqual(rows * hidden // 2 % 16, 0)
            self.assertEqual(routes * inter // 2 % 16, 0)
        self.assertIn("uint8_t* const rot_sc4 = ws.rot_fp8 + int64_t(rows) * (hidden / 2);", V4_CODE)
        self.assertIn("uint8_t* const act_sc4 = ws.act_fp8 + int64_t(routes) * (inter / 2);", V4_CODE)

    def test_down_nt_mirror(self) -> None:
        self.assertIn("return (bits > 3 || out_fmt == OUT_F32 || (flags & FLAG_FP4_DOWN)) ? 1\n"
                      "         : (flags & FLAG_DOWN_N512) ? 4 : (flags & FLAG_DOWN_N256) ? 2 : 1;", V4_CODE)
        self.assertEqual(bench.down_nt(3, bench.OUT_FP8B128, bench.DOWN_N256), 2)
        self.assertEqual(bench.down_nt(3, bench.OUT_NVFP4B16E8, bench.DOWN_N512 | bench.DOWN_N256), 4)
        self.assertEqual(bench.down_nt(2, bench.OUT_FP8B128, bench.DOWN_N512), 4)
        self.assertEqual(bench.down_nt(4, bench.OUT_FP8B128, bench.DOWN_N512), 1)
        self.assertEqual(bench.down_nt(3, bench.OUT_F32, bench.DOWN_N512), 1)
        self.assertEqual(bench.down_nt(3, bench.OUT_FP8B128, bench.DOWN_N512 | bench.FP4_DOWN), 1)
        self.assertEqual(8192 % (bench.BLOCK_N * 4), 0)  # Ergo hidden takes N512

    def test_smem_budgets_two_ctas(self) -> None:
        self.assertIn("return pipe_smem_bytes(bits) + MAXM * (kb_count + 1) * int(sizeof(float)) + (nt > 1 ? epi_nl_bytes() : 0);",
                      V4_CODE)
        self.assertIn("return fp4_pipe_smem_bytes(bits) + 2 * MAXM * (FP4_SC_CHUNK / 16) + MAXM * (kb_count + 1) * int(sizeof(float));",
                      V4_CODE)
        knobs = (bench.DOWN_N256, bench.DOWN_N512, bench.INTERLEAVE_DQ, bench.FP4_UP, bench.FP4_DOWN)
        for bits in (2, 3):
            for n in range(len(knobs) + 1):
                for combo in itertools.combinations(knobs, n):
                    flags = sum(combo)
                    for is_up, fmt, k in ((True, bench.OUT_ACT, 8192), (False, bench.OUT_FP8B128, 1024),
                                          (False, bench.OUT_NVFP4B16E8, 1024)):
                        smem = bench.launch_smem(bits, is_up, fmt, flags, k)
                        self.assertLessEqual(2 * (smem + 1024), SMEM_BUDGET, (bits, flags, is_up))
                        self.assertEqual(bench.ctas_per_sm(smem), 2)
        for bits in (2, 3, 4):  # FP8 knobs off: v3's launch exactly
            self.assertEqual(bench.launch_smem(bits, False, bench.OUT_FP8B128, 0, 1024), v3b.proj_smem_bytes(bits, 8))
            self.assertEqual(bench.launch_smem(bits, True, bench.OUT_ACT, bench.INTERLEAVE_DQ, 8192),
                             v3b.proj_smem_bytes(bits, 1))
        # The N-loop epilogue tile ends exactly at the launch size; the FP4 epilogue fits its pipeline.
        for bits in (2, 3):
            end = v3b.pipe_smem_bytes(bits) + bench.MAXM * (8 + 1) * 4 + bench.epi_nl_bytes()
            self.assertEqual(end, bench.proj_smem_bytes(bits, 8, nt=2))
            self.assertGreaterEqual(bench.fp4_pipe_smem_bytes(bits), bench.EPI_ROWS * bench.EPI_LD * 4)
        self.assertIn("smem + PIPE_SMEM + MAXM * (kb_count + 1) * int(sizeof(float))", V4_CODE)

    def test_tile_dispatch_and_guards_match_v3(self) -> None:
        start = V4_CODE.index("#define SPARK_ERGO_V4_DISPATCH_BLOCK_M(TILE)")
        fine, coarse = V4_CODE[start:V4_CODE.index("\n\n", start)].split("} else {")
        parse = lambda t: [(int(a) if a else 0, int(b)) for a, b in  # noqa: E731
                           re.findall(r"(?:count > (\d+)\) )?TILE\((\d+)\);", t)]
        self.assertEqual([b for _, b in parse(fine)], [128, 96, 80, 64, 48, 32])
        self.assertEqual([b for _, b in parse(coarse)], [128, 64, 32])
        for table, is_fine in ((parse(fine), True), (parse(coarse), False)):
            for count in range(1, 129):
                self.assertEqual(next(t for th, t in table if count > th), v3b.tile_for(count, is_fine), count)
        self.assertEqual(_func(V4_CODE, "min_valid"), _func(V3_CODE, "min_valid"))
        guard = "if (m * 16 < MIN_VALID || m * 16 < valid_m)"
        self.assertEqual(V4_CODE.count(guard), 3)  # FP8 MMA, FP4 MMA, shared down rescale
        self.assertEqual(_fp8_build(V4_CODE).count(guard), 2)
        self.assertGreaterEqual(min(v3b.FINE_TILES) // 16, 2, "ILV decodes its two halves after m-tiles 0 and 1")


class TestV4BitExactSource(unittest.TestCase):
    """The FP8 path's per-element arithmetic is v3's: shared helpers are textually identical and the K loop / epilogue
    keep v3's statements. N-loop and ILV only move loads, decodes and CTA assignment."""

    SHARED = ("cvt_2half2_to_e4m3x4", "f32_to_e4m3", "e4m3_to_f32", "e2m1_code", "permute_cvt_e4m3x4",
              "store_fp8_b128_warp", "store_nvfp4b16e8_warp", "mma_m16n8k32_e4m3", "ldmatrix_x4_u32",
              "copy_streaming_weight", "had128_fp32", "activate_up_fp32", "store_act_fp8_b128", "rotate_down_fp32",
              "rotate_quant_permute_input_bf16_by_token", "rotate_token_shared_suh", "route_prep_block",
              "suh_all_equal_kernel", "a_swz", "pipe_smem_bytes")

    def test_shared_helpers_identical(self) -> None:
        for name in self.SHARED:
            with self.subTest(name=name):
                self.assertEqual(_func(V4_CODE, name), _func(V3_CODE, name))

    def test_k_loop_and_epilogue_statements_kept(self) -> None:
        for stmt in (
            "a_dst[i] = (r * A_CH + a_swz(r, c)) * 16;",
            "if (evict_first) copy_streaming_weight(dst_b, src_b);",
            "ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + (R * A_CH + a_swz(R, 2 * sub + ld_c)) * 16);",
            "mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[0], b_cur[1], acc[m][0][0], acc[m][0][1], acc[m][0][2], acc[m][0][3]);",
            "mma_m16n8k32_e4m3(a0, a1, a2, a3, b_cur[2], b_cur[3], acc[m][1][0], acc[m][1][1], acc[m][1][2], acc[m][1][3]);",
            "b[0] = cvt_2half2_to_e4m3x4(f0_k0[0], f0_k0[1]);",
            "b[1] = cvt_2half2_to_e4m3x4(f0_k1[0], f0_k1[1]);",
            "b[2] = cvt_2half2_to_e4m3x4(f1_k0[0], f1_k0[1]);",
            "b[3] = cvt_2half2_to_e4m3x4(f1_k1[0], f1_k1[1]);",
            "dst[kb - 1] = __fdividef(prev, cur);",
            "const float q0 = sh_sc[(m * 16 + g) * kb_count + kb - 1];",
            "acc[m][nh][2] *= q1;",
            "const float s = sh_sc[row * kb_count + kb_count - 1];",
            "const float4 v = {__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s), __fmul_rn(a.w, s)};",
            "const float4 y = rotate_down_fp32(v, svh4, lane, inv_scale_sq_val);",
            "store_nvfp4b16e8_warp(dst_row, N, n0, y, lane, ol_ch, ol_n, own_mask);",
            "sh_dst[i] = scatter_tokens[first + i] * stride_slots + scatter_slots[first + i];",
        ):
            with self.subTest(stmt=stmt[:50]):
                self.assertIn(stmt, V3_CODE)
                self.assertIn(stmt, V4_CODE)
        # LEAD2 is v4's only order: wait for `step`, decode its first slice at the top (v3 FLAG_LEAD2).
        self.assertIn("dq_b(stage, 0, b_cur);", V4_CODE)
        self.assertIn("if constexpr (LEAD2) dq_b(stage, 0, b_cur);", V3_CODE)

    def test_ilv_halves_rebuild_dq_b(self) -> None:
        # dq_b reads trellis tiles 2 sub (-> b[0], b[2]) and 2 sub + 1 (-> b[1], b[3]); dq_half(k) reads tile 2 sub + k
        # into b[k], b[2 + k], so k = 0, 1 together write the same four registers from the same tiles.
        self.assertIn("(2 * sub + k) * B_TILES_N * TILE_U16 + warp * TILE_U16", V4_CODE)
        self.assertIn("b[k] = cvt_2half2_to_e4m3x4(f0[0], f0[1]);", V4_CODE)
        self.assertIn("b[2 + k] = cvt_2half2_to_e4m3x4(f1[0], f1[1]);", V4_CODE)
        self.assertIn("if (m == 0) dq_half(stage, sub + 1, 0, b_next);", V4_CODE)
        self.assertIn("else if (m == 1) dq_half(stage, sub + 1, 1, b_next);", V4_CODE)

    def test_n_loop_offsets(self) -> None:
        # Tile j of the N-loop reads B columns n0 + 128 j (one B_INT4_PER_KT step per 128 columns of a 16-deep row),
        # svh + 128 j and writes columns n0 + 128 j.
        self.assertIn("const int4* src_b = b_src + ls * b_step + tile * B_INT4_PER_KT;", V4_CODE)
        self.assertIn("svh_ptr + tile * BLOCK_N", V4_CODE)
        self.assertIn("n0 + tile * BLOCK_N);", V4_CODE)
        self.assertIn("const int col = blockIdx.y * (COLS_PER_CTA);", V4_CODE)
        self.assertIn("dim3(1, hidden / (BLOCK_N * nt), capacity)", V4_CODE)
        tile_u16, b_tiles_n = 16 * 3, bench.BLOCK_N // 16
        b_int4_per_kt = b_tiles_n * tile_u16 // 8
        self.assertEqual(b_int4_per_kt * 8, (bench.BLOCK_N // 16) * tile_u16)  # 128 columns of trellis tiles


class TestV4Pipeline(unittest.TestCase):
    def test_n_loop_ring_is_one_long_ring(self) -> None:
        self.assertIn("issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);", V4_CODE)
        self.assertEqual(V4_CODE.count("issue_stage(step + STAGES - 1, (step + STAGES - 1) % STAGES);"), 2)
        self.assertIn("if constexpr (NT == 1) {\n            cp_async_wait<0>();", V4_CODE)
        for nt in (1, 2, 4):
            for k_steps in (2, 16, 128):  # K = 128 .. 8192
                for step in range(nt * k_steps):
                    tile = sum(1 for q in range(1, nt) if step >= q * k_steps)
                    self.assertEqual((tile, step - tile * k_steps), divmod(step, k_steps))
                for s in (3, 4):
                    self.assertTrue(v3_tests.TestV3Pipeline._ring_ok(s, s - 2, s - 2, nt * k_steps, ahead=False))

    @staticmethod
    def _chunk_ring_ok(stages: int, k_steps: int, spc: int) -> bool:
        """FP4 scale chunks: chunk c rides in step c * spc's cp.async group into buffer c & 1."""
        buf = {}
        for s in range(stages - 1):
            if s < k_steps and s % spc == 0:
                buf[(s // spc) & 1] = s // spc
        committed = stages - 1
        for step in range(k_steps):
            landed = committed - (stages - 2)  # wait<STAGES - 2>: groups [0, landed) complete (group g = step g)
            target = step + stages - 1         # issued after the barrier: every warp is past step - 1
            if target < k_steps and target % spc == 0:
                c = target // spc
                old = buf.get(c & 1)
                if old is not None and old * spc + spc - 1 >= step:
                    return False
                buf[c & 1] = c
            committed += 1
            c = step // spc
            if buf.get(c & 1) != c or c * spc >= landed:
                return False
        return True

    def test_fp4_scale_chunks(self) -> None:
        self.assertIn("cp_async(sh_asc + (c & 1) * MAXM * SC_ROW + s_dst, s_src + c * SC_ROW);", V4_CODE)
        spc = bench.FP4_SC_CHUNK // bench.BK
        for s in (3, 4):
            for k_steps in (spc, 2 * spc, 16, 128):  # down K 1024 = 16 steps, up K 8192 = 128 steps
                self.assertTrue(self._chunk_ring_ok(s, k_steps, spc), (s, k_steps))
        self.assertFalse(self._chunk_ring_ok(4, 16, 1), "control: one chunk per step overruns a double buffer")

    def test_fp4_a_swizzle_conflict_free(self) -> None:
        # ldmatrix 8x8 b16: 8 rows x 16 bytes per matrix; 32-byte rows with chunk ^ ((r >> 2) & 1) hit 32 banks.
        for chunk in (0, 1):
            banks = set()
            for r in range(8):
                addr = r * 32 + (chunk ^ ((r >> 2) & 1)) * 16
                banks |= {(addr // 4 + i) % 32 for i in range(4)}
            self.assertEqual(len(banks), 32)
        self.assertIn("ldmatrix_x4_u32(a0, a1, a2, a3, cur_a + R * A_ROW + (ld_c ^ ((R >> 2) & 1)) * 16);", V4_CODE)
        self.assertIn("const int a_dst = ar * A_ROW + (ac ^ ((ar >> 2) & 1)) * 16;", V4_CODE)


def _v3_fp8_byte_of_col() -> dict[int, int]:
    """Lane-level replay of v3's permute_cvt_e4m3x4 for one 16-byte group: column (0..15) -> byte."""
    out = {}
    for lane in range(4):
        src_lo = (lane & ~3) | ((lane & 3) >> 1)
        off = 2 if lane & 1 else 0  # odd lanes take qb = columns 4 L + 2, 4 L + 3 of the source lanes
        cols = (4 * src_lo + off, 4 * src_lo + off + 1, 4 * (src_lo + 2) + off, 4 * (src_lo + 2) + off + 1)
        for j, c in enumerate(cols):
            out[c] = 4 * lane + j
    return out


class TestFp4Reference(unittest.TestCase):
    def test_e2m1_is_rne_saturating(self) -> None:
        grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        for k in range(-512, 513):
            for x in (k / 64.0, math.nextafter(k / 64.0, math.inf), math.nextafter(k / 64.0, -math.inf)):
                a = abs(x)
                best = min(range(8), key=lambda i: (abs(grid[i] - a), i & 1))  # nearest, ties to even mantissa
                code = pc.e2m1_encode(x)
                self.assertEqual(code & 7, best, x)
                self.assertEqual(code >> 3, 1 if x < 0 and best else 0, x)

    def test_slot_map_matches_v3_fp8_permutation(self) -> None:
        fp8 = _v3_fp8_byte_of_col()
        self.assertEqual(sorted(fp8.values()), list(range(16)))
        for c, b in fp8.items():  # "byte 4r + j holds column {2r, 2r+1, 2r+8, 2r+9}[j]"
            r, j = divmod(b, 4)
            self.assertEqual(c, (2 * r, 2 * r + 1, 2 * r + 8, 2 * r + 9)[j])
        # FP4: lane t holds slots 8t..8t+7 = its FP8 K positions of k16 tile 2 kb, then of tile 2 kb + 1.
        for c in range(128):
            t, j = divmod(fp8[c & 15], 4)
            want = (c >> 6) * 64 + 32 * ((c >> 5) & 1) + 8 * t + 4 * ((c >> 4) & 1) + j
            self.assertEqual(bench.fp4_slot(c), want, c)
        self.assertEqual(sorted(bench.fp4_pair_byte(p) for p in range(32)), list(range(32)))
        for p in range(32):
            self.assertEqual(bench.fp4_slot(2 * p) & 1, 0)
            self.assertEqual(bench.fp4_slot(2 * p + 1), bench.fp4_slot(2 * p) + 1)
        self.assertIn("return (p >> 4) * 16 + (p & 3) * 4 + ((p >> 3) & 1) * 2 + ((p >> 2) & 1);", V4_CODE)

    def test_scale_blocks_are_slot_blocks(self) -> None:
        # MMA scale byte j covers slots 16j..16j+15; the row stores scale j at index j ([rows][K / 16]).
        for c in range(1024):
            self.assertEqual(bench.fp4_slot(c) >> 4, bench.fp4_scale_index(c), c)

    def test_store_nvfp4_operand_lane_map(self) -> None:
        self.assertIn("uint8_t* dst = row4 + (n0 >> 6) * 32 + (lane >> 4) * 32 + fp4_pair_byte(2 * (lane & 15));", V4_CODE)
        self.assertIn("if ((lane & 6) == 0) row_sc[(n0 >> 4) + 2 * (lane >> 3) + (lane & 1)] = uint8_t(sb);", V4_CODE)
        self.assertIn("amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));\n"
                      "    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));", V4_CODE)
        for n0 in (0, 128, 896):
            written = set()
            for lane in range(32):
                base = (n0 >> 6) * 32 + (lane >> 4) * 32 + bench.fp4_pair_byte(2 * (lane & 15))
                for off, col in ((0, n0 + 4 * lane), (4, n0 + 4 * lane + 2)):
                    self.assertEqual(bench.fp4_slot(col), 2 * (base + off))  # low nibble = even column
                    written.add(base + off)
                group = {lane ^ x for x in (0, 2, 4, 6)}  # the shuffle-xor 2, 4 reduction set
                self.assertEqual({l for l in range(32) if bench.fp4_scale_index(n0 + 4 * l) ==
                                  bench.fp4_scale_index(n0 + 4 * lane)}, group)
                if lane & 6 == 0:
                    self.assertEqual((n0 >> 4) + 2 * (lane >> 3) + (lane & 1), bench.fp4_scale_index(n0 + 4 * lane))
            self.assertEqual(written, set(range(n0 // 2, n0 // 2 + 64)))

    def test_roundtrip_bound_and_group_scale(self) -> None:
        rng = random.Random(5)
        for trial in range(6):
            row = [pc.f32(rng.gauss(0, 1) / max(1e-3, rng.random()) ** 0.3) for _ in range(512)]
            g = bench.fp4_group_scale(max(abs(x) for x in row))
            vals = [pc.f32(x * pc.f32(1.0 / g)) for x in row]
            row4, sc = bench.fp4_encode_row(vals)
            self.assertLessEqual(max(sc), pc.e4m3_encode(448.0))
            self.assertEqual(max(pc.E4M3[b] for b in sc), 448.0)  # the row's peak block sits at 448
            got = bench.fp4_decode_row(row4, sc)
            for c, (x, y) in enumerate(zip(vals, got)):
                eff = pc.E4M3[sc[bench.fp4_scale_index(c)]]
                # grid half-gap <= 1 code unit, plus the RN scale's saturation (x / eff <= 6 * (1 + 2^-4))
                self.assertLessEqual(abs(x - y), eff * 1.0 + abs(x) * 0.07 + 1e-30, (trial, c))
            self.assertGreater(v3b.snr_db(vals, got), 15.0)

    def test_block_scaled_mma_emulation_matches_natural_dot(self) -> None:
        """A via store_nvfp4_operand's layout, B via quant_b's lane layout; the MMA sums slot by slot with scale byte
        slot >> 4. Equal (exactly) to the dot of both operands' dequantized values in natural K order."""
        rng = random.Random(11)
        k = 512
        fp8 = _v3_fp8_byte_of_col()
        pos_of = {b: c for c, b in fp8.items()}  # lane-t FP8 byte -> K position within a k16 tile
        num = den = 0.0
        for col in range(24):
            a = [pc.f32(max(rng.gauss(0, 1), 0.0) ** 2) for _ in range(k)]   # relu^2-like activation
            w = [pc.f32(rng.uniform(-3.5, 3.5)) for _ in range(k)]           # decoded-trellis-like weights
            g = bench.fp4_group_scale(max(abs(x) for x in a))
            row4, sa = bench.fp4_encode_row([pc.f32(x * pc.f32(1.0 / g)) for x in a])
            a_val = lambda s: pc.e2m1_decode((row4[s >> 1] >> (4 * (s & 1))) & 0xF) * pc.E4M3[sa[s >> 4]]  # noqa: E731
            # B: per stage, lane t / K block kb holds tiles 2 kb, 2 kb + 1 at positions {2t, 2t+1, 2t+8, 2t+9};
            # lanes t, t ^ 1 share the 16-slot block 2 kb + (t >> 1).
            b_slot, b_code, sb = {}, {}, {}
            for stage in range(k // 64):
                for kb in range(2):
                    for t in range(4):
                        for half in range(2):
                            for j in range(4):
                                kpos = stage * 64 + 16 * (2 * kb + half) + pos_of[4 * t + j]
                                b_slot[stage * 64 + 32 * kb + 8 * t + 4 * half + j] = kpos
                    for tb in range(2):
                        slots = [stage * 64 + 32 * kb + 16 * tb + i for i in range(16)]
                        sb[slots[0] >> 4], inv = bench.nvfp4_scale(max(abs(w[b_slot[s]]) for s in slots))
                        for s in slots:
                            b_code[s] = pc.e2m1_encode(pc.f32(w[b_slot[s]] * inv))
            b_val = lambda s: pc.e2m1_decode(b_code[s]) * pc.E4M3[sb[s >> 4]]  # noqa: E731
            mma = math.fsum(a_val(s) * b_val(s) for s in range(k)) * g
            a_nat = bench.fp4_decode_row(row4, sa)
            slot_of_k = {kpos: s for s, kpos in b_slot.items()}
            for c in range(k):
                self.assertEqual(bench.fp4_slot(c), slot_of_k[c], c)  # A and B put column c in the same slot
            natural = math.fsum(a_nat[c] * b_val(slot_of_k[c]) for c in range(k)) * g
            self.assertEqual(mma, natural)
            exact = math.fsum(x * y for x, y in zip(a, w))
            num, den = num + (mma - exact) ** 2, den + exact ** 2
        self.assertGreater(10 * math.log10(den / num), 15.0)  # FP4 x FP4 dot, emulated

    def test_c_scale_math_mirrored(self) -> None:
        self.assertIn("const uint32_t sb = f32_to_e4m3(__fdiv_rn(amax, 6.0f));", V4_CODE)
        self.assertIn("inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;", V4_CODE)
        self.assertIn("(m > 1e-12f) ? __fdiv_rn(m, FP4_G_DIV) : 1.0f;", V4_CODE)
        self.assertIn("(amax > 1e-12f) ? __fdiv_rn(amax, FP4_G_DIV) : 1.0f;", V4_CODE)
        self.assertIn("amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));", _func(V4_CODE, "fp4_gemm_tile"))
        self.assertIn("return own | (__shfl_xor_sync(0xffffffff, own, 2) << 8);", V4_CODE)
        self.assertIn("const int sc_row = g + (lane & 1) * 8;", V4_CODE)


class TestGroupedPrefillV4Cuda(unittest.TestCase):
    """SM121: v4 FP8 variants byte-identical to v3, 0 local bytes, FP4 variants close to v3's FP32. Needs the built
    libs (bench --build-only): SPARK_ERGO_V3_LIB / SPARK_ERGO_V4_LIB / SPARK_ERGO_V4_FP4_LIB or the /tmp defaults."""

    def setUp(self) -> None:
        self.torch = v1_tests._require_sm121(self)
        v3_path = Path(os.environ.get("SPARK_ERGO_V3_LIB", v3b.DEFAULT_V3_LIB))
        v4_path = Path(os.environ.get("SPARK_ERGO_V4_LIB", bench.DEFAULT_V4_LIB))
        fp4_path = Path(os.environ.get("SPARK_ERGO_V4_FP4_LIB", bench.DEFAULT_V4_FP4_LIB))
        if not v3_path.exists() or not v4_path.exists():
            self.skipTest("needs the built v3 and v4 libraries")
        self.v3_lib = v2b.load_lib(v3_path, v3b.V3_SIGNATURES)
        self.v4_lib = v2b.load_lib(v4_path, bench.V4_SIGNATURES)
        self.fp4_lib = v2b.load_lib(fp4_path, bench.V4_SIGNATURES) if fp4_path.exists() else None

    def _case(self, shared: bool):
        torch = self.torch
        device = torch.device("cuda")
        rows, top_k, experts, hidden = 136, 4, 8, 1024
        counts = torch.tensor([1, 17, 40, 56, 72, 88, 120, 150])  # every fine tile and a 128 + 22 split
        ids = torch.repeat_interleave(torch.arange(experts), counts)[torch.randperm(rows * top_k)]
        ids = ids.view(rows, top_k).to(device=device, dtype=torch.int32)
        args = type("A", (), dict(layer_file=None, experts=experts, hidden=hidden, inter=512, seed=7))
        w = v2b.make_weights(torch, args, device, shared)
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16) * 0.25
        pack = lambda fmt, n=0: torch.zeros((rows, top_k + 1, bench.row_bytes(fmt, hidden, n)),  # noqa: E731
                                            dtype=torch.uint8, device=device)
        return w, x, ids, pack

    def test_kernels_have_no_local_memory(self) -> None:
        for lib, fp4 in ((self.v4_lib, False), (self.fp4_lib, True)):
            if lib is None:
                continue
            self.assertEqual(lib.spark_ergo_grouped_prefill_fp8_v4_fp4_enabled(), int(fp4))
            for info in bench.kernel_report(lib, 1024, fp4):
                self.assertTrue(info["ok"], info)

    def test_fp8_variants_bit_exact_vs_v3(self) -> None:
        torch = self.torch
        ol = (0, 300, 1023)
        for shared in (True, False):
            w, x, ids, pack = self._case(shared)
            rows, top_k = ids.shape
            sh = bench.SHARED_UP_SUH if shared else 0
            ol_dev = torch.tensor(ol, dtype=torch.int32, device=x.device)
            v3 = v3b.V3Path(torch, self.v3_lib, w, rows, top_k, bench.V3_REF[1] | sh, 128)
            ref8, ref_nv = pack(bench.OUT_FP8B128), pack(bench.OUT_NVFP4B16E8, len(ol))
            v3(x, ids, ref8)
            v3(x, ids, ref_nv, out_fmt=bench.OUT_NVFP4B16E8, outliers=ol_dev)
            for name, (flags, max_rows) in bench.VARIANTS.items():
                with self.subTest(shared=shared, variant=name):
                    path = bench.V4Path(torch, self.v4_lib, w, rows, top_k, flags | sh, max_rows)
                    got8, got_nv = pack(bench.OUT_FP8B128), pack(bench.OUT_NVFP4B16E8, len(ol))
                    path(x, ids, got8)
                    path(x, ids, got_nv, out_fmt=bench.OUT_NVFP4B16E8, outliers=ol_dev)
                    self.assertTrue(torch.equal(got8, ref8))
                    self.assertTrue(torch.equal(got_nv, ref_nv))
                    prep = v2b.route_prep_parity(torch, path, ids, w["experts"])
                    self.assertTrue(all(v for v in prep.values() if isinstance(v, bool)), prep)

    def test_fp4_flags_rejected_without_fp4_build(self) -> None:
        torch = self.torch
        w, x, ids, pack = self._case(True)
        path = bench.V4Path(torch, self.v4_lib, w, *ids.shape, bench.SHARED_UP_SUH | bench.FP4_DOWN, 128)
        with self.assertRaisesRegex(RuntimeError, "SPARK_ERGO_V4_ENABLE_FP4_MMA"):
            path(x, ids, pack(bench.OUT_FP8B128))

    def test_fp4_variants_track_v3(self) -> None:
        if self.fp4_lib is None:
            self.skipTest("needs the FP4 build (-DSPARK_ERGO_V4_ENABLE_FP4_MMA=1)")
        torch = self.torch
        w, x, ids, pack = self._case(True)
        rows, top_k = ids.shape
        hidden = w["hidden"]
        ref = pack(bench.OUT_F32)
        v3b.V3Path(torch, self.v3_lib, w, rows, top_k, bench.V3_REF[1] | bench.SHARED_UP_SUH, 128)(
            x, ids, ref, out_fmt=bench.OUT_F32)
        ref_v = ref[:, 1:].contiguous().view(torch.float32).view(-1, hidden)
        for name, (flags, max_rows) in bench.FP4_VARIANTS.items():
            with self.subTest(variant=name):
                path = bench.V4Path(torch, self.fp4_lib, w, rows, top_k, flags | bench.SHARED_UP_SUH, max_rows)
                got = pack(bench.OUT_F32)
                path(x, ids, got, out_fmt=bench.OUT_F32)
                got_v = got[:, 1:].contiguous().view(torch.float32).view(-1, hidden)
                acc = v3b.accuracy(ref_v, lambda lo, hi: got_v[lo:hi])
                self.assertTrue(bool(torch.isfinite(got_v).all()))
                # Layout sanity bar (a slot / scale mix-up lands near 0 dB, cos ~ 0); quality: the bench's SNR bar.
                self.assertGreater(acc["snr_db"], 8.0, acc)
                self.assertGreater(acc["cos"], 0.9, acc)


if __name__ == "__main__":
    unittest.main()
