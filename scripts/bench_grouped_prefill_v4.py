#!/usr/bin/env python3
"""Build, verify and time grouped_prefill_fp8_v4 against v3 on one SM121 GPU (run inside the spark-ergo image).

    python3 scripts/bench_grouped_prefill_v4.py --build-only                 # nvcc v3, v4 FP8, v4 FP4 + spill table
    python3 scripts/bench_grouped_prefill_v4.py --rows 2048 2736 4096        # build, parity, FP4 accuracy, timing
    python3 scripts/bench_grouped_prefill_v4.py --rows 2736 --sass           # + SASS opcode mix of the K loops
    python3 scripts/bench_grouped_prefill_v4.py --layer-file <tp4 rank-local layer-005.safetensors> --rows 2736

Checks, in order: ptxas reports 0 spill bytes for every v4 function (FP8 and FP4 builds); every v4 projection kernel
has 0 local bytes and >= 2 CTAs/SM; every FP8-MMA v4 variant (N256 / N512 down N-loop, interleaved dequant, balanced
96-row segments) is byte-identical to v3's FP8B128 pack and v3's NVFP4B16E8 pack; FP4-MMA variants (FP4 down, FP4 up,
both) report SNR dB / rel L2 / cosine of their FP32 and FP8B128 outputs against v3's FP32 (FP8-MMA) output; then
interleaved 0/1/0/1 CUDA-event timing of v3 vs every v4 variant for moe.up, moe.down and total_moe, with TFLOP/s and
weight-stream GB/s. Everything above `# ---- GPU ----` is pure Python (tests/test_grouped_prefill_v4.py imports it).
"""

from __future__ import annotations

import argparse
import ctypes
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import bench_grouped_prefill_v2 as v2b  # noqa: E402
from scripts import bench_grouped_prefill_v3 as v3b  # noqa: E402
from spark_ergo.vllm_plugin import prefill_comm_v2 as pc  # noqa: E402

CSRC = REPO / "spark_ergo" / "csrc"
V4_SRC = CSRC / "grouped_prefill_fp8_v4.cu"
DEFAULT_V4_LIB = Path("/tmp/libgrouped_prefill_fp8_v4.so")
DEFAULT_V4_FP4_LIB = Path("/tmp/libgrouped_prefill_fp8_v4_fp4.so")
FP4_DEFINE = "SPARK_ERGO_V4_ENABLE_FP4_MMA=1"
HW_E2M1_DEFINE = "SPARK_ERGO_HW_E2M1=1"  # v4 as the Dockerfile builds it; v3 stays software, so parity = HW vs SW

# grouped_prefill_fp8_v4.cu V4Flags / OutFmt (bits 1..32 and the out codes are v3's).
SHARED_UP_SUH, EVICT_FIRST, BLOCK_K64, BALANCED, FINE_M, LEAD2 = 1, 2, 4, 8, 16, 32
DOWN_N256, DOWN_N512, INTERLEAVE_DQ, FP4_UP, FP4_DOWN = 64, 128, 256, 512, 1024
STAGE_PREP, STAGE_ROT, STAGE_UP, STAGE_DOWN, STAGE_ALL = 1, 2, 4, 8, 15
OUT_FP8B128, OUT_NVFP4B16E8, OUT_F32, OUT_ACT, OUT_ACT4 = 0, 4, 9, -1, -2
THREADS, BLOCK_N, BK, STAGES, MAXM = 256, 128, 64, 3, 128
EPI_LD, EPI_ROWS, EPI_ROWS_NL = 136, 32, 16
FP4_SC_CHUNK, FP4_G_DIV = 512, 2688.0

# v3 reference: its fastest bit-exact production variant (flags 51 with shared up_suh), 128-row segments.
V3_REF = ("v3_fine_lead2", EVICT_FIRST | FINE_M | LEAD2, 128)
V3_BAL96 = ("v3_fine_lead2_bal96", EVICT_FIRST | FINE_M | LEAD2 | BALANCED, 96)
_V4 = EVICT_FIRST | FINE_M
# name -> (flags without SHARED_UP_SUH, max_rows). Each must equal v3's FP8B128 and NVFP4B16E8 packs byte for byte.
VARIANTS = {
    "v4_base": (_V4, 128),
    "v4_ilv": (_V4 | INTERLEAVE_DQ, 128),
    "v4_n256": (_V4 | DOWN_N256, 128),
    "v4_n512": (_V4 | DOWN_N512, 128),
    "v4_n256_ilv": (_V4 | DOWN_N256 | INTERLEAVE_DQ, 128),
    "v4_n512_ilv": (_V4 | DOWN_N512 | INTERLEAVE_DQ, 128),
    "v4_bal96": (_V4 | BALANCED, 96),
    "v4_n256_bal96": (_V4 | BALANCED | DOWN_N256, 96),
    "v4_n512_bal96": (_V4 | BALANCED | DOWN_N512, 96),
}
# Lossy FP4-MMA variants (need the FP4 build; FP4 up needs a shared up_suh).
FP4_VARIANTS = {
    "fp4_down": (_V4 | FP4_DOWN, 128),
    "fp4_up": (_V4 | FP4_UP, 128),
    "fp4_both": (_V4 | FP4_UP | FP4_DOWN, 128),
}

_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
V4_SIGNATURES = {
    "spark_ergo_grouped_prefill_fp8_v4_fp4_enabled": ([], ctypes.c_int),
    "spark_ergo_grouped_prefill_fp8_v4_row_bytes": ([_I32] * 3, ctypes.c_int64),
    "spark_ergo_grouped_prefill_fp8_v4_suh_all_equal": ([_P, _I32, _I32, _P, _P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v4_workspace_bytes": ([_I32] * 7, ctypes.c_int64),
    "spark_ergo_grouped_prefill_fp8_v4_workspace_offsets": ([_I32] * 7 + [_P], None),
    "spark_ergo_grouped_prefill_fp8_tp4_v4": (
        [_P] * 2 + [_I32] * 6 + [_P] * 3 + [_I32] + [_P] * 3 + [_I32] + [_P] * 3 + [_P, _I64]
        + [_P, _I32, _P, _I32] + [_I32] * 3 + [_P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v4_kernel_info": ([_I32] * 5 + [_P], ctypes.c_char_p),
}


# ---------------------------------------------------------------------------------------------- layout mirrors

row_bytes = v3b.row_bytes


def down_nt(bits: int, out_fmt: int, flags: int) -> int:
    """Mirror of down_nt: 128-column tiles per down CTA."""
    if bits > 3 or out_fmt == OUT_F32 or flags & FP4_DOWN:
        return 1
    return 4 if flags & DOWN_N512 else 2 if flags & DOWN_N256 else 1


def b_stage_bytes(bits: int) -> int:
    return (BK // 16) * (BLOCK_N // 16) * 32 * bits


def epi_nl_bytes() -> int:
    return EPI_ROWS_NL * EPI_LD * 4


def proj_smem_bytes(bits: int, kb_count: int, nt: int = 1, stages: int = STAGES) -> int:
    return v3b.proj_smem_bytes(bits, kb_count, stages) + (epi_nl_bytes() if nt > 1 else 0)


def fp4_pipe_smem_bytes(bits: int, stages: int = STAGES) -> int:
    return stages * (MAXM * (BK // 2) + b_stage_bytes(bits))


def fp4_proj_smem_bytes(bits: int, kb_count: int, stages: int = STAGES) -> int:
    return fp4_pipe_smem_bytes(bits, stages) + 2 * MAXM * (FP4_SC_CHUNK // 16) + MAXM * (kb_count + 1) * 4


def launch_smem(bits: int, is_up: bool, out_fmt: int, flags: int, k: int, stages: int = STAGES) -> int:
    """Mirror of launch_smem (k: the projection's K)."""
    kb = 1 if is_up else k // 128
    if flags & (FP4_UP if is_up else FP4_DOWN):
        return fp4_proj_smem_bytes(bits, kb, stages)
    return proj_smem_bytes(bits, kb, 1 if is_up else down_nt(bits, out_fmt, flags), stages)


def ctas_per_sm(smem: int) -> int:
    return min(2, v2b.SMEM_PER_SM // (smem + 1024))  # __launch_bounds__(256, 2): 128 regs/thread cap 2 CTAs


# ------------------------------------------------------- FP4 (E2M1 + E4M3 per 16 + FP32 row / group) reference

def fp4_pair_byte(p: int) -> int:
    """Byte of a 64-K FP4 stage row holding columns 2p (low nibble), 2p + 1 (mirror of the .cu helper)."""
    return (p >> 4) * 16 + (p & 3) * 4 + ((p >> 3) & 1) * 2 + ((p >> 2) & 1)


def fp4_slot(c: int) -> int:
    """MMA K slot (nibble index in the row) of column c."""
    return (c >> 6) * 64 + 2 * fp4_pair_byte((c & 63) >> 1) + (c & 1)


def fp4_scale_index(c: int) -> int:
    """E4M3 scale ([rows][K / 16]) of column c: slots 16j..16j+15 of the row = scale j."""
    return 2 * (c >> 5) + ((c >> 2) & 1)


def nvfp4_scale(amax: float) -> tuple[int, float]:
    """(E4M3 byte RN(amax / 6), 1 / its value or 0): nvfp4_scale in the .cu."""
    sb = pc.e4m3_encode(pc.f32(amax / 6.0))
    eff = pc.E4M3[sb]
    return sb, (pc.f32(1.0 / eff) if eff > 0 else 0.0)


def fp4_encode_row(values) -> tuple[bytes, bytes]:
    """Row already divided by its FP32 row / group scale (len % 64 == 0) -> (E2M1 bytes in operand order [K / 2],
    E4M3 scales [K / 16]), as store_nvfp4_operand writes them."""
    k = len(values)
    row4, sc = bytearray(k // 2), bytearray(k // 16)
    blocks: dict[int, list[int]] = {}
    for c in range(k):
        blocks.setdefault(fp4_scale_index(c), []).append(c)
    for j, cols in blocks.items():
        sc[j], inv = nvfp4_scale(max(abs(pc.f32(values[c])) for c in cols))
        for c in cols:
            s = fp4_slot(c)
            row4[s >> 1] |= pc.e2m1_encode(pc.f32(pc.f32(values[c]) * inv)) << (4 * (s & 1))
    return bytes(row4), bytes(sc)


def fp4_decode_row(row4: bytes, sc: bytes) -> list[float]:
    out = []
    for c in range(2 * len(row4)):
        s = fp4_slot(c)
        out.append(pc.e2m1_decode((row4[s >> 1] >> (4 * (s & 1))) & 0xF) * pc.E4M3[sc[fp4_scale_index(c)]])
    return out


def fp4_group_scale(amax: float) -> float:
    """FP32 row / group scale: the largest E4M3 block scale lands at 448 (FP4_G_DIV = 6 x 448)."""
    return pc.f32(amax / FP4_G_DIV) if amax > 1e-12 else 1.0


# ---- GPU ----

def _ptr(t):
    return t.data_ptr() if t is not None else None


class V4Path:
    """spark_ergo_grouped_prefill_fp8_tp4_v4 with one workspace per (flags, max_rows); same calls as v3b.V3Path."""

    def __init__(self, torch, lib, w, rows: int, top_k: int, flags: int, max_rows: int):
        self.torch, self.lib, self.w, self.flags, self.max_rows = torch, lib, w, flags, max_rows
        dims = (rows, top_k, w["experts"], w["hidden"], w["inter"], max_rows, flags)
        need = lib.spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(*dims)
        offsets = (ctypes.c_int64 * len(v2b.WORKSPACE_REGIONS))()
        lib.spark_ergo_grouped_prefill_fp8_v4_workspace_offsets(*dims, offsets)
        mirror = v2b.workspace_layout(*dims[:6], bool(flags & SHARED_UP_SUH))
        if (list(offsets), need) != mirror:
            raise RuntimeError(f"workspace layout mismatch: C {list(offsets)}, {need} vs Python {mirror}")
        self.ws = torch.empty(need, dtype=torch.uint8, device=w["up_tr"].device)
        self.offsets = dict(zip(v2b.WORKSPACE_REGIONS, offsets))

    def region(self, name: str, count: int):
        start = self.offsets[name]
        return self.ws[start:start + 4 * count].view(self.torch.int32)

    def __call__(self, x_bf16, ids, out_pack, stage_mask: int = STAGE_ALL, out_fmt: int = OUT_FP8B128, outliers=None):
        torch, w = self.torch, self.w
        rows, top_k = ids.shape
        n_ol = 0 if outliers is None else int(outliers.numel())
        v2b.check_error(self.lib.spark_ergo_grouped_prefill_fp8_tp4_v4(
            x_bf16.data_ptr(), ids.data_ptr(), rows, top_k, w["experts"], w["hidden"], w["inter"],
            int(out_pack.shape[1]), *(t.data_ptr() for t in w["ptrs"][:3]), w["k_up"],
            *(t.data_ptr() for t in w["ptrs"][4:7]), w["k_dn"], _ptr(w["inv_s2"]), None, None,
            self.ws.data_ptr(), self.ws.numel(), out_pack.data_ptr(), out_fmt, _ptr(outliers), n_ol,
            self.flags, self.max_rows, stage_mask, torch.cuda.current_stream().cuda_stream), "tp4_v4")


def build_checked(src: Path, out: Path, exl3_ext: Path, defines) -> bool:
    """v3b.build + 0 spill bytes in every function ptxas reports."""
    report = v3b.build(src, out, exl3_ext, defines)
    spills = {n: i for n, i in report.items() if i.get("spill_stores") or i.get("spill_loads")}
    v2b.emit({"spill_check": str(out), "functions": len(report), "with_spills": len(spills),
              "max_regs": max((i.get("regs", 0) for i in report.values()), default=0),
              "max_stack": max((i.get("stack", 0) for i in report.values()), default=0), "pass": not spills})
    return not spills


def kernel_report(lib, inter: int, fp4: bool, stages: int = STAGES) -> list[dict]:
    out, rows = (ctypes.c_int * 6)(), []
    fp8_down = [0, INTERLEAVE_DQ, DOWN_N256, DOWN_N512, DOWN_N256 | INTERLEAVE_DQ, DOWN_N512 | INTERLEAVE_DQ]
    combos = [(1, OUT_ACT, f) for f in (0, INTERLEAVE_DQ)]
    combos += [(0, fmt, f) for fmt in (OUT_FP8B128, OUT_NVFP4B16E8) for f in fp8_down] + [(0, OUT_F32, 0)]
    fp4_combos = [(1, OUT_ACT, FP4_UP), (1, OUT_ACT, FP4_UP | FP4_DOWN), (1, OUT_ACT, FP4_DOWN)]
    fp4_combos += [(0, fmt, FP4_DOWN) for fmt in (OUT_FP8B128, OUT_NVFP4B16E8, OUT_F32)]
    for bits in (2, 3, 4):
        for is_up, fmt, flags in combos + (fp4_combos if fp4 and bits <= 3 else []):
            v2b.check_error(lib.spark_ergo_grouped_prefill_fp8_v4_kernel_info(bits, is_up, fmt, flags, inter, out),
                            "kernel_info")
            regs, local, _static, _threads, ctas, smem = list(out)
            nt = 1 if is_up else down_nt(bits, fmt, flags)
            want = launch_smem(bits, bool(is_up), fmt, flags, inter, stages)  # kernel_info passes inter as K
            rows.append({"kernel": "up" if is_up else f"down_{v3b.OUT_NAMES[fmt]}", "bits": bits, "flags": flags,
                         "nt": nt, "regs": regs, "local_bytes": local, "ctas_per_sm": ctas, "dyn_smem": smem,
                         "smem_mirror_ok": smem == want,
                         # the 4-stage A/B build gives 4-bit and the N-loop 1 CTA/SM; accepted only there
                         "ok": local == 0 and smem == want and (ctas >= 2 or (stages == 4 and (bits == 4 or nt > 1)))})
    return rows


def sass_mix(lib_path: Path) -> list[dict]:
    """Opcode counts of the BLOCK_M 128 tile functions (2-/3-bit FP8, FP4) from cuobjdump -sass."""
    if shutil.which("cuobjdump") is None:
        return [{"sass": "skipped: cuobjdump not on PATH"}]
    dump = subprocess.run(["cuobjdump", "-sass", str(lib_path)], capture_output=True, text=True).stdout
    demangle = shutil.which("c++filt")
    out = []
    for name, body in re.findall(r"Function : (\S+)\n(.*?)(?=\n\s*Function : |\Z)", dump, re.S):
        pretty = subprocess.run([demangle, name], capture_output=True, text=True).stdout.strip() if demangle else name
        if not re.search(r"(fp8|fp4)_gemm_tile<[23], 128", pretty):
            continue
        ops = Counter(m.split(".")[0] for m in re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", body))
        out.append({"sass": pretty[:160], "total": sum(ops.values()), "top": dict(ops.most_common(14))})
    return out


def suh_shared(torch, lib, w, device) -> bool:
    mismatch = torch.zeros(1, dtype=torch.int32, device=device)
    v2b.check_error(lib.spark_ergo_grouped_prefill_fp8_v4_suh_all_equal(
        w["ptrs"][1].data_ptr(), w["experts"], w["hidden"], mismatch.data_ptr(),
        torch.cuda.current_stream(device).cuda_stream), "suh_all_equal")
    return int(mismatch.item()) == 0


def bench_rows(torch, args, v3_lib, v4_lib, fp4_lib, w, shared: bool, rows: int) -> bool:
    device, top_k, h, inter, passed = w["up_tr"].device, args.top_k, w["hidden"], w["inter"], True
    x = (torch.randn((rows, h), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    ids = v2b.zipf_topk_ids(torch, rows, top_k, w["experts"], args.zipf, args.seed + rows, device)
    counts = torch.bincount(ids.view(-1).long(), minlength=w["experts"]).tolist()
    routes = rows * top_k
    segs = {(m, b): len(v2b.segment_plan(counts, m, b)) for m in (96, 128) for b in (False, True)}
    v2b.emit({"rows": rows, "routes": routes, "zipf": args.zipf, "max_count": max(counts),
              "active_experts": sum(1 for c in counts if c), "segments": {f"{m}{'_bal' if b else ''}": n
                                                                            for (m, b), n in segs.items()}})
    sh = SHARED_UP_SUH if shared else 0
    ol = tuple(args.outliers)
    ol_dev = torch.tensor(ol, dtype=torch.int32, device=device) if ol else None
    new_pack = lambda fmt, n_ol=0: torch.zeros((rows, top_k + 1, row_bytes(fmt, h, n_ol)),  # noqa: E731
                                               dtype=torch.uint8, device=device)
    v3_paths = {name: v3b.V3Path(torch, v3_lib, w, rows, top_k, flags | sh, mr) for name, flags, mr in (V3_REF, V3_BAL96)}
    v3 = v3_paths[V3_REF[0]]
    ref8, ref_nv, ref32 = new_pack(OUT_FP8B128), new_pack(OUT_NVFP4B16E8, len(ol)), new_pack(OUT_F32)
    v3(x, ids, ref32, out_fmt=OUT_F32)
    v3(x, ids, ref_nv, out_fmt=OUT_NVFP4B16E8, outliers=ol_dev)
    v3(x, ids, ref8)

    # 1. Every FP8-MMA v4 variant byte-identical to v3 (FP8B128 and NVFP4B16E8 with the outlier side band).
    paths = {name: V4Path(torch, v4_lib, w, rows, top_k, flags | sh, mr) for name, (flags, mr) in VARIANTS.items()}
    for name, path in paths.items():
        nv = new_pack(OUT_NVFP4B16E8, len(ol))
        path(x, ids, nv, out_fmt=OUT_NVFP4B16E8, outliers=ol_dev)
        got = new_pack(OUT_FP8B128)
        path(x, ids, got)
        res = {"rows": rows, "variant": name, "flags": path.flags, "max_rows": path.max_rows,
               "route_prep": v2b.route_prep_parity(torch, path, ids, w["experts"]),
               "fp8b128_bit_exact": bool(torch.equal(got[:, 1:], ref8[:, 1:])),
               "nvfp4b16e8_bit_exact": bool(torch.equal(nv[:, 1:], ref_nv[:, 1:]))}
        res["pass"] = (res["fp8b128_bit_exact"] and res["nvfp4b16e8_bit_exact"]
                       and all(v for v in res["route_prep"].values() if isinstance(v, bool)))
        passed &= res["pass"]
        v2b.emit({"parity": res})

    # 2. FP4-MMA accuracy against v3's FP32 epilogue output (FP8-MMA); v3's own FP8B128 pack as the yardstick.
    ref_v = ref32[:, 1:].contiguous().view(torch.float32).view(-1, h)
    rows8 = lambda p: p[:, 1:].reshape(-1, p.shape[-1])  # noqa: E731
    fp8_acc = v3b.accuracy(ref_v, lambda lo, hi: v2b.dequant_pack(torch, rows8(ref8)[lo:hi], h))
    v2b.emit({"accuracy": {"rows": rows, "variant": "v3_fp8b128_pack", **fp8_acc}})
    fp4_paths = {}
    if fp4_lib is not None:
        for name, (flags, mr) in FP4_VARIANTS.items():
            if flags & FP4_UP and not shared:
                continue
            path = fp4_paths[name] = V4Path(torch, fp4_lib, w, rows, top_k, flags | sh, mr)
            f32 = new_pack(OUT_F32)
            path(x, ids, f32, out_fmt=OUT_F32)
            got = new_pack(OUT_FP8B128)
            path(x, ids, got)
            got_v = f32[:, 1:].contiguous().view(torch.float32).view(-1, h)
            acc = {"f32": v3b.accuracy(ref_v, lambda lo, hi: got_v[lo:hi]),
                   "fp8b128_pack": v3b.accuracy(ref_v, lambda lo, hi: v2b.dequant_pack(torch, rows8(got)[lo:hi], h)),
                   "finite": bool(torch.isfinite(got_v).all())}
            acc["pass"] = acc["finite"] and acc["f32"]["snr_db"] >= args.fp4_min_snr
            v2b.emit({"accuracy": {"rows": rows, "variant": name, "flags": path.flags, **acc}})
            del f32, got_v
    del ref32, ref_v
    if not passed and not args.time_on_failure:
        return passed

    # 3. Timing, 0/1/0/1. Stage-only calls reuse the workspace each path's last full FP8B128 call filled.
    it, rep = args.iterations, args.repeats
    pack8 = new_pack(OUT_FP8B128)
    for p in list(v3_paths.values()) + list(paths.values()) + list(fp4_paths.values()):
        p(x, ids, pack8)
    flop = 2.0 * routes * h * inter
    seg_of = lambda p: segs[(p.max_rows, bool(p.flags & BALANCED))]  # noqa: E731
    w_bytes = {STAGE_UP: h * inter * w["k_up"] // 8, STAGE_DOWN: inter * h * w["k_dn"] // 8}
    every = {**v3_paths, **paths, **fp4_paths}
    for stage, label in ((STAGE_UP, "moe.up"), (STAGE_DOWN, "moe.down"), (STAGE_ALL, "total_moe")):
        ops = {name: (lambda p=p, s=stage: p(x, ids, pack8, s)) for name, p in every.items()}
        ms = v2b.interleaved(torch, ops, it, rep)
        f = flop * (2 if stage == STAGE_ALL else 1)
        row = {"rows": rows, "timing_ms": label, **ms,
               "tflops": {n: round(f / (t * 1e-3) / 1e12, 1) for n, t in ms.items()},
               "speedup_vs_v3": {n: round(ms[V3_REF[0]] / t, 3) for n, t in ms.items()}}
        if stage != STAGE_ALL:
            # Weight bytes every segment CTA set streams (L2 + DRAM) and the unique bytes (DRAM floor at 273 GB/s).
            active = sum(1 for c in counts if c)
            row["weight_gbps_streamed"] = {n: round(seg_of(every[n]) * w_bytes[stage] / (t * 1e-3) / 1e9, 1)
                                           for n, t in ms.items()}
            row["weight_gbps_unique"] = {n: round(active * w_bytes[stage] / (t * 1e-3) / 1e9, 1) for n, t in ms.items()}
            row["dram_floor_ms"] = round(active * w_bytes[stage] / 273e9 * 1e3, 3)
        v2b.emit(row)
    return passed


def run(args) -> int:
    import torch

    if torch.cuda.get_device_capability() != (12, 1):
        raise SystemExit("requires an SM121 GPU")
    device = torch.device("cuda")
    v3_lib = v2b.load_lib(args.v3_lib, v3b.V3_SIGNATURES)
    v4_lib = v2b.load_lib(args.v4_lib, V4_SIGNATURES)
    fp4_lib = None
    if args.fp4 and args.v4_fp4_lib.exists():
        fp4_lib = v2b.load_lib(args.v4_fp4_lib, V4_SIGNATURES)
        if fp4_lib.spark_ergo_grouped_prefill_fp8_v4_fp4_enabled() != 1:
            raise SystemExit(f"{args.v4_fp4_lib} was built without {FP4_DEFINE}")
    passed = v4_lib.spark_ergo_grouped_prefill_fp8_v4_fp4_enabled() == 0
    for shared_weights in ((True,) if args.layer_file else (True, False)):
        w = v2b.make_weights(torch, args, device, shared_weights)
        shared = suh_shared(torch, v4_lib, w, device)
        v2b.emit({"weights": str(args.layer_file or "random"), "shared_up_suh": shared, "experts": w["experts"],
                  "hidden": w["hidden"], "inter": w["inter"], "k_up": w["k_up"], "k_dn": w["k_dn"]})
        if any(o >= w["hidden"] for o in args.outliers):
            raise SystemExit("--outliers channel >= hidden")
        for lib, fp4 in ((v4_lib, False),) + (((fp4_lib, True),) if fp4_lib is not None else ()):
            for info in kernel_report(lib, w["inter"], fp4, args.stages):
                v2b.emit({"kernel_info": {"build": "fp4" if fp4 else "fp8", **info}})
                passed &= info["ok"]
        for rows in args.rows:
            passed &= bench_rows(torch, args, v3_lib, v4_lib, fp4_lib, w, shared, rows)
            torch.cuda.empty_cache()
        del w
    v2b.emit({"pass": bool(passed)})
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-only", action="store_true", help="compile v3 + v4 (+ FP4) with the spill check")
    parser.add_argument("--no-build", action="store_true", help="reuse existing --v3-lib / --v4-lib / --v4-fp4-lib")
    parser.add_argument("--no-fp4", dest="fp4", action="store_false", help="skip the FP4-MMA build and variants")
    parser.add_argument("--no-hw-e2m1", dest="hw_e2m1", action="store_false",
                        help="build v4 with the software E2M1 encoder (default: -D" + HW_E2M1_DEFINE + ")")
    parser.add_argument("--sass", action="store_true", help="emit the SASS opcode mix of the BLOCK_M 128 tiles")
    parser.add_argument("--v3-lib", type=Path, default=v3b.DEFAULT_V3_LIB)
    parser.add_argument("--v4-lib", type=Path, default=DEFAULT_V4_LIB)
    parser.add_argument("--v4-fp4-lib", type=Path, default=DEFAULT_V4_FP4_LIB)
    parser.add_argument("--exl3-ext", type=Path, default=v2b.EXL3_EXT)
    parser.add_argument("--stages", type=int, choices=(3, 4), default=STAGES, help="cp.async ring depth (build)")
    parser.add_argument("--layer-file", type=Path, help="TP4 rank-local layer safetensors (default: random weights)")
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--rows", type=int, nargs="+", default=(2048, 2736, 4096), help="tokens per micro-chunk")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--inter", type=int, default=1024, help="TP4 rank-local intermediate size")
    parser.add_argument("--outliers", type=int, nargs="*", default=(2094,), help="NVFP4B16E8 side-band channels")
    parser.add_argument("--zipf", type=float, default=0.5, help="expert popularity skew exponent")
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--fp4-min-snr", type=float, default=18.0, help="FP4 variant pass bar, dB vs v3 FP32")
    parser.add_argument("--time-on-failure", action="store_true")
    args = parser.parse_args(argv)
    built = True
    if not args.no_build:
        v3b.build(v3b.V3_SRC, args.v3_lib, args.exl3_ext, (f"SPARK_ERGO_V3_STAGES={args.stages}",))
        stages = f"SPARK_ERGO_V4_STAGES={args.stages}"
        hw = (HW_E2M1_DEFINE,) if args.hw_e2m1 else ()
        built = build_checked(V4_SRC, args.v4_lib, args.exl3_ext, (stages,) + hw)
        if args.fp4:
            try:
                built &= build_checked(V4_SRC, args.v4_fp4_lib, args.exl3_ext, (stages, FP4_DEFINE) + hw)
            except SystemExit as err:  # the FP8 build stands alone; report and continue without FP4
                v2b.emit({"fp4_build": "failed", "error": str(err)})
                args.v4_fp4_lib.unlink(missing_ok=True)
    if args.sass:
        for lib in (args.v4_lib, args.v4_fp4_lib):
            if lib.exists():
                for info in sass_mix(lib):
                    v2b.emit(info)
    if args.build_only:
        return 0 if built else 1
    return run(args) if built else 1


if __name__ == "__main__":
    raise SystemExit(main())
