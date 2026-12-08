#!/usr/bin/env python3
"""Build, verify and time grouped_prefill_fp8_v3 against v2 on one SM121 GPU (run inside the spark-ergo image).

    python3 scripts/bench_grouped_prefill_v3.py --format-study            # pure Python FP4 layout study, any machine
    python3 scripts/bench_grouped_prefill_v3.py --build-only               # nvcc v2 + v3, ptxas -v spill table
    python3 scripts/bench_grouped_prefill_v3.py --rows 2048 2736 4096      # build, parity, accuracy, 0/1/0/1 timing
    python3 scripts/bench_grouped_prefill_v3.py --layer-file <tp4 rank-local layer-005.safetensors> --rows 2736
    python3 scripts/bench_grouped_prefill_v3.py --stages 4 --v3-lib /tmp/libgrouped_prefill_fp8_v3_s4.so   # 4-stage A/B

Checks, in order: every v3 kernel has 0 local bytes and >= 2 CTAs/SM; every FP8B128 v3 variant (fine BLOCK_M, LEAD2,
balanced / smaller segments, pre-rotated A) is byte-identical to v2's pack; the direct NVFP4B16E8 epilogue is
byte-identical to an exact torch encoding of v3's own FP32 epilogue output; accuracy (SNR dB, cosine, rel L2 vs that
FP32) of FP8B128, NVFP4B16E8 and today's FP8B128 -> NVFP4B16 transcode; interleaved 0/1/0/1 CUDA-event timing of v2
(production flags) vs the v3 variants for moe.up, moe.down and the whole call. Everything above `# ---- GPU ----` is
pure Python (tests/test_grouped_prefill_v3.py imports it without torch).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import bench_grouped_prefill_v2 as v2b  # noqa: E402
from spark_ergo.vllm_plugin import prefill_comm_v2 as pc  # noqa: E402

CSRC = REPO / "spark_ergo" / "csrc"
V3_SRC = CSRC / "grouped_prefill_fp8_v3.cu"
DEFAULT_V3_LIB = Path("/tmp/libgrouped_prefill_fp8_v3.so")

# grouped_prefill_fp8_v3.cu V3Flags / V3Stages / OutFmt.
SHARED_UP_SUH, EVICT_FIRST, BLOCK_K64, BALANCED, FINE_M, LEAD2 = 1, 2, 4, 8, 16, 32
STAGE_PREP, STAGE_ROT, STAGE_UP, STAGE_DOWN, STAGE_ALL = 1, 2, 4, 8, 15
OUT_FP8B128, OUT_NVFP4B16E8, OUT_F32 = 0, 4, 9
OUT_NAMES = {OUT_FP8B128: "fp8b128", OUT_NVFP4B16E8: "nvfp4b16e8", OUT_F32: "f32"}
V2_PROD_FLAGS = SHARED_UP_SUH | EVICT_FIRST | BLOCK_K64  # SPARK_ERGO_MOE_V2_FLAGS default (7), max_rows 128
MAX_OUTLIERS = 8
SIDEBAND_BYTES = 4 * MAX_OUTLIERS
NVFP4_GROUP_DIV = 2688.0
THREADS, BLOCK_N, BK, STAGES, MAXM = 256, 128, 64, 3, 128
FINE_TILES = (32, 48, 64, 80, 96, 128)
COARSE_TILES = (32, 64, 128)

# name -> (flags without SHARED_UP_SUH, max_rows). Parity: each must equal v2's FP8 pack byte for byte.
VARIANTS = {
    "v3_base": (EVICT_FIRST, 128),
    "v3_fine": (EVICT_FIRST | FINE_M, 128),
    "v3_lead2": (EVICT_FIRST | LEAD2, 128),
    "v3_fine_lead2": (EVICT_FIRST | FINE_M | LEAD2, 128),
    "v3_fine_lead2_bal": (EVICT_FIRST | FINE_M | LEAD2 | BALANCED, 128),
    "v3_fine_lead2_bal96": (EVICT_FIRST | FINE_M | LEAD2 | BALANCED, 96),
    "v3_fine_lead2_bal64": (EVICT_FIRST | FINE_M | LEAD2 | BALANCED, 64),
}

_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
V3_SIGNATURES = {
    "spark_ergo_grouped_prefill_fp8_v3_row_bytes": ([_I32] * 3, ctypes.c_int64),
    "spark_ergo_grouped_prefill_fp8_v3_suh_all_equal": ([_P, _I32, _I32, _P, _P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v3_workspace_bytes": ([_I32] * 7, ctypes.c_int64),
    "spark_ergo_grouped_prefill_fp8_v3_workspace_offsets": ([_I32] * 7 + [_P], None),
    "spark_ergo_grouped_prefill_fp8_tp4_v3": (
        [_P] * 2 + [_I32] * 6 + [_P] * 3 + [_I32] + [_P] * 3 + [_I32] + [_P] * 3 + [_P, _I64]
        + [_P, _I32, _P, _I32] + [_I32] * 3 + [_P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v3_kernel_info": ([_I32] * 5 + [_P], ctypes.c_char_p),
}


# ---------------------------------------------------------------------------------------------- layout mirrors

def nvfp4b16e8_base_bytes(hidden: int) -> int:
    return (hidden // 2 + hidden // 16 + hidden // 128 + 15) // 16 * 16


def row_bytes(fmt: int, hidden: int, n_outliers: int = 0) -> int:
    """Mirror of out_row_bytes in the .cu."""
    if fmt == OUT_FP8B128:
        return hidden + (hidden // 128) * 4
    if fmt == OUT_NVFP4B16E8:
        return nvfp4b16e8_base_bytes(hidden) + (SIDEBAND_BYTES if n_outliers > 0 else 0)
    if fmt == OUT_F32:
        return 4 * hidden
    raise ValueError(f"unknown v3 out format {fmt}")


def pipe_smem_bytes(bits: int, stages: int = STAGES) -> int:
    return stages * (MAXM * BK + (BK // 16) * (BLOCK_N // 16) * 32 * bits)


def proj_smem_bytes(bits: int, kb_count: int, stages: int = STAGES) -> int:
    return pipe_smem_bytes(bits, stages) + MAXM * (kb_count + 1) * 4


def tile_for(count: int, fine: bool) -> int:
    """BLOCK_M the kernel dispatches for a segment of `count` rows (mirror of grouped_fp8_projection_v3)."""
    return next(t for t in (FINE_TILES if fine else COARSE_TILES) if count <= t)


def min_valid(block_m: int) -> int:
    return {128: 65, 96: 81, 80: 65, 64: 33, 48: 33, 32: 1}[block_m]


def issued_m_tiles(block_m: int, count: int) -> int:
    """m-tiles whose MMAs run: `m * 16 < MIN_VALID || m * 16 < valid_m` (the K-loop guard in v2 and v3)."""
    return sum(1 for m in range(block_m // 16) if m * 16 < min_valid(block_m) or m * 16 < count)


# ---------------------------------------------------------------------------- NVFP4B16E8 reference codec (exact)

_PACK_F = struct.Struct("<f")
_PACK_I = struct.Struct("<I")


def group_exponent(gmax: float) -> int:
    """UE8M0 group exponent E: r = f32(gmax / 2688), E = max(exponent_bits(r) + (mantissa_bits(r) != 0), 1)."""
    r = pc.f32(gmax / NVFP4_GROUP_DIV)
    bits = _PACK_I.unpack(_PACK_F.pack(r))[0]
    return max((bits >> 23) + (1 if bits & 0x7FFFFF else 0), 1)


def ref_encode_nvfp4b16e8(values, outliers=()) -> bytes:
    """One FP32-representable row -> NVFP4B16E8 bytes, bit-identical to store_nvfp4b16e8_warp."""
    h = len(values)
    v = [float(x) for x in values]
    out = bytearray(row_bytes(OUT_NVFP4B16E8, h, len(outliers)))
    base = nvfp4b16e8_base_bytes(h)
    for k, ch in enumerate(outliers):
        _PACK_F.pack_into(out, base + 4 * k, v[ch])
        v[ch] = 0.0
    for gi in range(h // 128):
        e = group_exponent(max(abs(x) for x in v[128 * gi:128 * gi + 128]))
        out[h // 2 + h // 16 + gi] = e
        g = 2.0 ** (e - 127)
        g6 = pc.f32(g * 6.0)
        for b in range(8 * gi, 8 * gi + 8):
            blk = v[16 * b:16 * b + 16]
            sb = pc.e4m3_encode(pc.f32(max(abs(x) for x in blk) / g6))
            out[h // 2 + b] = sb
            eff = pc.f32(pc.E4M3[sb] * g)
            inv = pc.f32(1.0 / eff) if eff > 0 else 0.0
            for i, x in enumerate(blk):
                el = 16 * b + i
                out[el >> 1] |= pc.e2m1_encode(pc.f32(x * inv)) << (4 * (el & 1))
    return bytes(out)


def ref_decode_nvfp4b16e8(data: bytes, hidden: int, outliers=()) -> list[float]:
    h = hidden
    out = [0.0] * h
    for b in range(h // 16):
        eff = pc.f32(pc.E4M3[data[h // 2 + b]] * 2.0 ** (data[h // 2 + h // 16 + b // 8] - 127))
        for i in range(16):
            el = 16 * b + i
            out[el] = pc.f32(pc.e2m1_decode((data[el >> 1] >> (4 * (el & 1))) & 0xF) * eff)
    base = nvfp4b16e8_base_bytes(h)
    for k, ch in enumerate(outliers):
        out[ch] = _PACK_F.unpack_from(data, base + 4 * k)[0]
    return out


def nvfp4b32h_roundtrip(values, outliers=()) -> list[float]:
    """The brief's NVFP4-b32-f16 candidate (E2M1, one FP16 amax / 6 scale per 32): study only, not in the kernel."""
    v = [float(x) for x in values]
    side = {ch: v[ch] for ch in outliers}
    for ch in outliers:
        v[ch] = 0.0
    out = [0.0] * len(v)
    for b in range(0, len(v), 32):
        blk = v[b:b + 32]
        amax = max(abs(x) for x in blk)
        s = pc.f16(min(pc.f32(amax / 6.0) if amax > 1e-12 else 1.0, 65504.0)) or 1.0
        inv = pc.f32(1.0 / s)
        for i, x in enumerate(blk):
            out[b + i] = pc.f32(pc.e2m1_decode(pc.e2m1_encode(pc.f32(x * inv))) * s)
    for ch, s in side.items():
        out[ch] = s
    return out


def snr_db(ref, got) -> float:
    num = sum((a - b) ** 2 for a, b in zip(ref, got))
    den = sum(a * a for a in ref)
    return 10.0 * math.log10(den / num) if num else float("inf")


def format_study(n_rows: int = 6, hidden: int = 8192, seed: int = 1, outliers=(2094,)) -> dict:
    """Single-encode and 3-hop-ring SNR (dB) on prefill_comm_v2.ergo_like_rows heavy-tailed TP partials.

    Ring: each rank's local pack is decoded, hop 0 sends wire(local_0), hops 1..2 send wire(local_k + received), the
    owner adds its local pack (prefill_comm_v2.ref_ring_shard). local == wire means no transcode at hop 0.
    """
    rows = pc.ergo_like_rows(n_rows, hidden, seed=seed, sink=outliers[0] if outliers else None)
    ol = tuple(outliers)
    codecs = {
        "fp8b128": lambda p: pc.ref_decode_row(pc.FP8B128, pc.ref_encode_row(pc.FP8B128, p), hidden),
        "nvfp4b16": lambda p: pc.ref_decode_row(pc.NVFP4B16, pc.ref_encode_row(pc.NVFP4B16, p, ol), hidden, ol),
        "nvfp4b16e8": lambda p: ref_decode_nvfp4b16e8(ref_encode_nvfp4b16e8(p, ol), hidden, ol),
        "nvfp4b32h": lambda p: nvfp4b32h_roundtrip(p, ol),
    }
    single = {name: [snr_db(p, fn(p)) for r in rows for p in r] for name, fn in codecs.items()}
    rings = {"fp8b128 local, nvfp4b16 wire (today)": ("fp8b128", "nvfp4b16"),
             "nvfp4b16e8 local + wire (v3 direct)": ("nvfp4b16e8", "nvfp4b16e8"),
             "nvfp4b32h local + wire": ("nvfp4b32h", "nvfp4b32h"),
             "fp8b128 local, nvfp4b16e8 wire": ("fp8b128", "nvfp4b16e8")}
    ring = {}
    for name, (local, wire) in rings.items():
        vals = []
        for r in rows:
            exact = [pc.f32(sum(p[i] for p in r)) for i in range(hidden)]
            locs = [codecs[local](p) for p in r]
            send = codecs[wire](locs[0])
            for k in (1, 2):
                send = codecs[wire](pc.ref_add(locs[k], send))
            vals.append(snr_db(exact, pc.ref_add(locs[3], send)))
        ring[name] = vals
    mean = lambda xs: round(sum(xs) / len(xs), 2)  # noqa: E731
    return {"rows": n_rows, "hidden": hidden, "outliers": list(ol),
            "row_bytes": {"fp8b128": pc.row_bytes(pc.FP8B128, hidden), "nvfp4b16": pc.row_bytes(pc.NVFP4B16, hidden, len(ol)),
                          "nvfp4b16e8": row_bytes(OUT_NVFP4B16E8, hidden, len(ol)),
                          "nvfp4b32h": hidden // 2 + hidden // 16 + (SIDEBAND_BYTES if ol else 0)},
            "single_snr_db": {k: mean(v) for k, v in single.items()},
            "ring_snr_db": {k: mean(v) for k, v in ring.items()}}


def build(src: Path, out: Path, exl3_ext: Path, defines=()) -> dict[str, dict[str, int]]:
    """nvcc `src` exactly as the Dockerfile builds the grouped prefill libraries, plus the ptxas -v report."""
    torch_include = subprocess.run(
        [sys.executable, "-c", "from pathlib import Path; import torch; print(Path(torch.__file__).parent / 'include')"],
        check=True, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        headers = Path(tmp) / "ext"
        shutil.copytree(exl3_ext, headers)
        subprocess.run(["git", "-C", str(headers), "apply", str(CSRC / "exl3-tile-output.patch")], check=True)
        cmd = v2b.nvcc_command(src, out, headers, Path(torch_include))
        cmd[1:1] = [f"-D{d}" for d in defines]
        proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"nvcc {src.name} failed ({proc.returncode})")
    report = v2b.parse_ptxas(proc.stdout + proc.stderr)
    demangle = shutil.which("c++filt")
    for name, info in sorted(report.items()):
        if "regs" in info or info.get("spill_stores") or info.get("spill_loads"):
            pretty = subprocess.run([demangle, name], capture_output=True, text=True).stdout.strip() if demangle else name
            v2b.emit({"ptxas": pretty[:200], **info})
    spills = sorted(n for n, i in report.items() if i.get("spill_stores") or i.get("spill_loads"))
    v2b.emit({"build": str(out), "functions": len(report), "functions_with_spills": len(spills)})
    return report


# ---- GPU ----

def _ptr(t):
    return t.data_ptr() if t is not None else None


class V3Path:
    """spark_ergo_grouped_prefill_fp8_tp4_v3 with one workspace per (flags, max_rows); duck-types v2b.V2Path."""

    def __init__(self, torch, lib, w, rows: int, top_k: int, flags: int, max_rows: int):
        self.torch, self.lib, self.w, self.flags, self.max_rows = torch, lib, w, flags, max_rows
        dims = (rows, top_k, w["experts"], w["hidden"], w["inter"], max_rows, flags)
        need = lib.spark_ergo_grouped_prefill_fp8_v3_workspace_bytes(*dims)
        offsets = (ctypes.c_int64 * len(v2b.WORKSPACE_REGIONS))()
        lib.spark_ergo_grouped_prefill_fp8_v3_workspace_offsets(*dims, offsets)
        mirror = v2b.workspace_layout(*dims[:6], bool(flags & SHARED_UP_SUH))
        if (list(offsets), need) != mirror:
            raise RuntimeError(f"workspace layout mismatch: C {list(offsets)}, {need} vs Python {mirror}")
        self.ws = torch.empty(need, dtype=torch.uint8, device=w["up_tr"].device)
        self.offsets = dict(zip(v2b.WORKSPACE_REGIONS, offsets))

    def region(self, name: str, count: int):
        start = self.offsets[name]
        return self.ws[start:start + 4 * count].view(self.torch.int32)

    def rotated(self, rows: int):
        """(rot_fp8 [rows, hidden], rot_scales [rows]) the shared-suh rotation left in the workspace."""
        h = self.w["hidden"]
        rot = self.ws[self.offsets["rot_fp8"]:self.offsets["rot_fp8"] + rows * h].view(rows, h)
        sc = self.ws[self.offsets["rot_scales"]:self.offsets["rot_scales"] + 4 * rows].view(self.torch.float32)
        return rot, sc

    def __call__(self, x_bf16, ids, out_pack, stage_mask: int = STAGE_ALL, out_fmt: int = OUT_FP8B128,
                 outliers=None, pre_rotated=None):
        torch, w = self.torch, self.w
        rows, top_k = ids.shape
        n_ol = 0 if outliers is None else int(outliers.numel())
        rot, rot_sc = pre_rotated if pre_rotated is not None else (None, None)
        v2b.check_error(self.lib.spark_ergo_grouped_prefill_fp8_tp4_v3(
            x_bf16.data_ptr(), ids.data_ptr(), rows, top_k, w["experts"], w["hidden"], w["inter"],
            int(out_pack.shape[1]), *(t.data_ptr() for t in w["ptrs"][:3]), w["k_up"],
            *(t.data_ptr() for t in w["ptrs"][4:7]), w["k_dn"], _ptr(w["inv_s2"]), _ptr(rot), _ptr(rot_sc),
            self.ws.data_ptr(), self.ws.numel(), out_pack.data_ptr(), out_fmt, _ptr(outliers), n_ol,
            self.flags, self.max_rows, stage_mask, torch.cuda.current_stream().cuda_stream), "tp4_v3")


def e4m3_rne(torch, x):
    """Exact float -> E4M3FN byte for finite x >= 0 (pc.e4m3_encode, vectorized): RNE, saturating at 448."""
    x = x.double().clamp(min=0.0, max=448.0)
    sub = torch.round(x * 512.0)                              # x < 2^-6: subnormal code (8 == min normal bits)
    m, e = torch.frexp(x)                                     # x = m * 2^e, m in [0.5, 1)
    q = torch.round((m * 2.0 - 1.0) * 8.0)
    e = e - 1 + (q == 8).long()
    q = torch.where(q == 8, torch.zeros_like(q), q)
    normal = ((e + 7) * 8 + q.long()).clamp(min=0)
    return torch.where(x < 2.0 ** -6, sub.long(), normal).to(torch.uint8)


def e4m3_table(torch, device):
    return torch.tensor([0.0 if v != v else v for v in pc.E4M3], dtype=torch.float64, device=device)


def e2m1_codes(torch, x):
    a = x.abs()
    idx = sum(((a > 0.25), (a >= 0.75), (a > 1.25), (a >= 1.75), (a > 2.5), (a >= 3.5), (a > 5.0))).to(torch.uint8)
    neg = (x < 0) & (idx > 0)
    return idx | (neg.to(torch.uint8) << 3)


E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _f32(t):
    return t.float()  # float64 -> float32 is one IEEE RN step


def encode_nvfp4b16e8(torch, v, outliers=()):
    """Exact torch twin of store_nvfp4b16e8_warp: FP32 rows [R, h] -> NVFP4B16E8 [R, row_bytes] (pad bytes 0)."""
    rows, h = v.shape
    v = v.float().clone()
    out = torch.zeros((rows, row_bytes(OUT_NVFP4B16E8, h, len(outliers))), dtype=torch.uint8, device=v.device)
    if outliers:
        idx = torch.tensor(outliers, device=v.device)
        side = torch.zeros((rows, MAX_OUTLIERS), dtype=torch.float32, device=v.device)
        side[:, :len(outliers)] = v[:, idx]
        v[:, idx] = 0.0
        base = nvfp4b16e8_base_bytes(h)
        out[:, base:base + SIDEBAND_BYTES] = side.view(torch.uint8)
    a = v.abs()
    r = _f32(a.view(rows, h // 128, 128).amax(-1).double() / NVFP4_GROUP_DIV)
    bits = r.view(torch.int32)
    e = ((bits >> 23) + ((bits & 0x7FFFFF) != 0).int()).clamp(min=1)
    g = (e << 23).view(torch.float32).repeat_interleave(8, dim=1)          # [R, h/16]
    sb = e4m3_rne(torch, _f32(a.view(rows, h // 16, 16).amax(-1).double() / (g * 6.0).double()))
    eff = _f32(e4m3_table(torch, v.device)[sb.long()] * g.double())
    inv = torch.where(eff > 0, _f32(1.0 / eff.double().clamp(min=1e-300)), torch.zeros_like(eff))
    codes = e2m1_codes(torch, _f32(v.view(rows, h // 16, 16).double() * inv.double().unsqueeze(-1))).view(rows, h // 2, 2)
    out[:, :h // 2] = codes[..., 0] | (codes[..., 1] << 4)
    out[:, h // 2:h // 2 + h // 16] = sb
    out[:, h // 2 + h // 16:h // 2 + h // 16 + h // 128] = e.to(torch.uint8)
    return out


def decode_nvfp4b16e8(torch, pack, h: int, outliers=()):
    rows = pack.shape[0]
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=pack.device)
    b = pack[:, :h // 2].long()
    q = lut[torch.stack((b & 15, b >> 4), dim=-1).view(rows, h)].view(rows, h // 16, 16)
    sb = e4m3_table(torch, pack.device)[pack[:, h // 2:h // 2 + h // 16].long()].float()
    g = (pack[:, h // 2 + h // 16:h // 2 + h // 16 + h // 128].int() << 23).view(torch.float32).repeat_interleave(8, dim=1)
    out = (q * (sb * g).unsqueeze(-1)).view(rows, h)
    if outliers:
        base = nvfp4b16e8_base_bytes(h)
        side = pack[:, base:base + SIDEBAND_BYTES].contiguous().view(torch.float32)
        out[:, list(outliers)] = side[:, :len(outliers)]
    return out


def nvfp4b16_roundtrip(torch, v, outliers=()):
    """prefill_comm NVFP4B16 (row FP32 scale) encode + decode of FP32 rows, as the ring's transcode runs it."""
    rows, h = v.shape
    v = v.float().clone()
    side = v[:, list(outliers)].clone() if outliers else None
    if outliers:
        v[:, list(outliers)] = 0.0
    amax = v.abs().amax(-1, keepdim=True)
    rs = torch.where(amax > 1e-30, _f32(amax.double() / NVFP4_GROUP_DIV), torch.ones_like(amax))   # [R, 1]
    sb = e4m3_rne(torch, _f32(v.abs().view(rows, h // 16, 16).amax(-1).double() / (rs * 6.0).double()))
    eff = _f32(e4m3_table(torch, v.device)[sb.long()] * rs.double())
    inv = torch.where(eff > 0, _f32(1.0 / eff.double().clamp(min=1e-300)), torch.zeros_like(eff))
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=v.device)
    q = lut[e2m1_codes(torch, _f32(v.view(rows, h // 16, 16).double() * inv.double().unsqueeze(-1))).long()]
    out = (q * eff.unsqueeze(-1)).view(rows, h)
    if outliers:
        out[:, list(outliers)] = side
    return out


def accuracy(ref, got_rows, chunk: int = 4096) -> dict:
    """SNR dB / rel L2 / cosine of got_rows(lo, hi) against ref [R, h] FP32, accumulated in float64 row chunks."""
    err = den = dot = gg = 0.0
    for lo in range(0, ref.shape[0], chunk):
        r, g = ref[lo:lo + chunk].double(), got_rows(lo, lo + chunk).double()
        err += float(((r - g) ** 2).sum())
        den += float((r * r).sum())
        dot += float((r * g).sum())
        gg += float((g * g).sum())
    return {"snr_db": round(10 * math.log10(den / err), 3) if err else float("inf"),
            "rel_l2": math.sqrt(err / max(den, 1e-300)), "cos": dot / max(math.sqrt(den * gg), 1e-300)}


def kernel_report(lib, inter: int, stages: int = STAGES) -> list[dict]:
    rows, out = [], (ctypes.c_int * 6)()
    combos = [(1, OUT_FP8B128, lead) for lead in (0, 1)]
    combos += [(0, fmt, lead) for fmt in (OUT_FP8B128, OUT_NVFP4B16E8) for lead in (0, 1)] + [(0, OUT_F32, 0)]
    for bits in (2, 3, 4):
        for is_up, fmt, lead in combos:
            v2b.check_error(lib.spark_ergo_grouped_prefill_fp8_v3_kernel_info(bits, is_up, fmt, lead, inter, out),
                            "kernel_info")
            regs, local, _static, _threads, ctas, smem = list(out)
            rows.append({"kernel": "up" if is_up else f"down_{OUT_NAMES[fmt]}", "bits": bits, "lead2": lead,
                         "regs": regs, "local_bytes": local, "ctas_per_sm": ctas, "dyn_smem": smem,
                         # 4 stages x 4-bit needs 53.8 KB: 1 CTA/SM, accepted only in the A/B build (4-bit unused)
                         "ok": local == 0 and (ctas >= 2 or (stages == 4 and bits == 4))})
    return rows


def bench_rows(torch, args, v2_lib, v3_lib, w, shared: bool, rows: int) -> bool:
    device, top_k, h, passed = w["up_tr"].device, args.top_k, w["hidden"], True
    x = (torch.randn((rows, h), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    ids = v2b.zipf_topk_ids(torch, rows, top_k, w["experts"], args.zipf, args.seed + rows, device)
    counts = torch.bincount(ids.view(-1).long(), minlength=w["experts"]).tolist()
    tiles = {fine: sum(issued_m_tiles(tile_for(min(c - s, 128), fine), min(c - s, 128))
                       for c in counts for s in range(0, c, 128)) for fine in (False, True)}
    v2b.emit({"rows": rows, "routes": rows * top_k, "zipf": args.zipf, "max_count": max(counts),
              "mean_count": round(sum(counts) / len(counts), 2),
              "issued_m_tiles": {"coarse": tiles[False], "fine": tiles[True]},
              "segments": {f"{m}{'_bal' if b else ''}": len(v2b.segment_plan(counts, m, b))
                           for m in (64, 96, 128) for b in (0, 1)}})
    sh = SHARED_UP_SUH if shared else 0
    new_pack = lambda fmt, n_ol=0: torch.zeros((rows, top_k + 1, row_bytes(fmt, h, n_ol)),  # noqa: E731
                                               dtype=torch.uint8, device=device)
    v2_prod = v2b.V2Path(torch, v2_lib, w, rows, top_k, V2_PROD_FLAGS & ~SHARED_UP_SUH | sh, 128)
    ref = new_pack(OUT_FP8B128)
    v2_prod(x, ids, ref)
    paths = {name: V3Path(torch, v3_lib, w, rows, top_k, flags | sh, max_rows)
             for name, (flags, max_rows) in VARIANTS.items()}

    # 1. FP8B128: every v3 variant byte-identical to v2's production pack (+ device route prep exact).
    for name, path in paths.items():
        got = new_pack(OUT_FP8B128)
        path(x, ids, got)
        res = {"rows": rows, "variant": name, "flags": path.flags, "max_rows": path.max_rows,
               "route_prep": v2b.route_prep_parity(torch, path, ids, w["experts"]),
               "pack": v2b.pack_parity(torch, ref, got, h)}
        res["pass"] = res["pack"]["bit_exact"] and all(v for v in res["route_prep"].values() if isinstance(v, bool))
        passed &= res["pass"]
        v2b.emit({"parity": res})
    best = paths["v3_fine_lead2"]
    if shared:
        rot, rot_sc = (t.clone() for t in best.rotated(rows))
        got = new_pack(OUT_FP8B128)
        best(x, ids, got, pre_rotated=(rot, rot_sc))
        ok = bool(torch.equal(got[:, 1:], ref[:, 1:]))
        passed &= ok
        v2b.emit({"parity": {"rows": rows, "variant": "v3_fine_lead2_prerotated", "pass": ok}})

    # 2. NVFP4B16E8: kernel bytes == exact torch encoding of v3's own FP32 epilogue output; accuracy vs that FP32.
    ol = tuple(args.outliers)
    ol_dev = torch.tensor(ol, dtype=torch.int32, device=device) if ol else None
    f32 = new_pack(OUT_F32)
    best(x, ids, f32, out_fmt=OUT_F32)
    nv = new_pack(OUT_NVFP4B16E8, len(ol))
    best(x, ids, nv, out_fmt=OUT_NVFP4B16E8, outliers=ol_dev)
    ref_v = f32[:, 1:].contiguous().view(torch.float32).view(-1, h)
    fp8_rows = ref[:, 1:].reshape(-1, ref.shape[-1])
    nv_rows = nv[:, 1:].reshape(-1, nv.shape[-1])
    mismatch = 0
    for lo in range(0, ref_v.shape[0], 4096):
        mismatch += int((encode_nvfp4b16e8(torch, ref_v[lo:lo + 4096], ol) != nv_rows[lo:lo + 4096]).sum())
    passed &= mismatch == 0
    fp8 = lambda lo, hi: v2b.dequant_pack(torch, fp8_rows[lo:hi], h)  # noqa: E731
    acc = {"fp8b128": accuracy(ref_v, fp8),
           "nvfp4b16e8_direct": accuracy(ref_v, lambda lo, hi: decode_nvfp4b16e8(torch, nv_rows[lo:hi], h, ol)),
           "nvfp4b16_from_fp8_today": accuracy(ref_v, lambda lo, hi: nvfp4b16_roundtrip(torch, fp8(lo, hi), ol)),
           "nvfp4b16_from_f32": accuracy(ref_v, lambda lo, hi: nvfp4b16_roundtrip(torch, ref_v[lo:hi], ol))}
    v2b.emit({"nvfp4b16e8": {"rows": rows, "outliers": list(ol), "row_bytes": nv.shape[-1],
                             "fp8b128_row_bytes": ref.shape[-1], "bit_exact_vs_torch": mismatch == 0,
                             "mismatch_bytes": mismatch, "accuracy": acc}})
    del f32, ref_v, fp8_rows, nv_rows
    if not passed and not args.time_on_failure:
        return passed

    # 3. Timing, 0/1/0/1 (stage-only calls reuse the workspace each path's last full call filled).
    it, rep = args.iterations, args.repeats
    pack8, packnv = new_pack(OUT_FP8B128), new_pack(OUT_NVFP4B16E8, len(ol))
    for stage, label in ((STAGE_UP, "moe.up"), (STAGE_DOWN, "moe.down"), (STAGE_ALL, "total_moe")):
        ops = {"v2_prod": lambda s=stage: v2_prod(x, ids, pack8, s)}
        ops.update({name: (lambda p=p, s=stage: p(x, ids, pack8, s)) for name, p in paths.items()})
        if stage != STAGE_UP:
            ops["v3_fine_lead2_nvfp4"] = lambda s=stage: best(x, ids, packnv, s, OUT_NVFP4B16E8, ol_dev)
        v2b.emit({"rows": rows, "timing_ms": label, **v2b.interleaved(torch, ops, it, rep)})
    try:
        pc._lib()
    except RuntimeError:
        return passed
    rb8, rb4 = ref.shape[-1], pc.row_bytes(pc.NVFP4B16, h, len(ol))
    wire = torch.empty((rows * (top_k + 1), rb4), dtype=torch.uint8, device=device)

    def v2_down_then_transcode():
        v2_prod(x, ids, pack8, STAGE_DOWN)
        pc.ring_add(wire, pack8.view(-1, rb8), None, h, pc.NVFP4B16, pc.FP8B128, outliers=ol)

    v2b.emit({"rows": rows, "timing_ms": "down_to_fp4_wire", **v2b.interleaved(torch, {
        "v2_down_fp8_plus_transcode": v2_down_then_transcode,
        "v3_down_nvfp4b16e8_direct": lambda: best(x, ids, packnv, STAGE_DOWN, OUT_NVFP4B16E8, ol_dev)}, it, rep)})
    return passed


def run(args) -> int:
    import torch

    if torch.cuda.get_device_capability() != (12, 1):
        raise SystemExit("requires an SM121 GPU")
    device = torch.device("cuda")
    v2_lib = v2b.load_lib(args.v2_lib, v2b.V2_SIGNATURES)
    v3_lib = v2b.load_lib(args.v3_lib, V3_SIGNATURES)
    passed = True
    for shared_weights in ((True,) if args.layer_file else (True, False)):
        w = v2b.make_weights(torch, args, device, shared_weights)
        shared = v2b.suh_shared(torch, v2_lib, w, device)
        v2b.emit({"weights": str(args.layer_file or "random"), "shared_up_suh": shared, "experts": w["experts"],
                  "hidden": w["hidden"], "inter": w["inter"], "k_up": w["k_up"], "k_dn": w["k_dn"]})
        if any(o >= w["hidden"] for o in args.outliers):
            raise SystemExit("--outliers channel >= hidden")
        for info in kernel_report(v3_lib, w["inter"], args.stages):
            v2b.emit({"kernel_info": info})
            passed &= info["ok"]
        for rows in args.rows:
            passed &= bench_rows(torch, args, v2_lib, v3_lib, w, shared, rows)
            torch.cuda.empty_cache()
        del w
    v2b.emit({"pass": bool(passed)})
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format-study", action="store_true", help="pure Python FP4 layout study, then exit")
    parser.add_argument("--study-rows", type=int, default=6)
    parser.add_argument("--build-only", action="store_true", help="compile v2 + v3 with the ptxas report, no GPU run")
    parser.add_argument("--no-build", action="store_true", help="reuse existing --v2-lib / --v3-lib")
    parser.add_argument("--v2-lib", type=Path, default=v2b.DEFAULT_V2_LIB)
    parser.add_argument("--v3-lib", type=Path, default=DEFAULT_V3_LIB)
    parser.add_argument("--exl3-ext", type=Path, default=v2b.EXL3_EXT)
    parser.add_argument("--stages", type=int, choices=(3, 4), default=STAGES, help="v3 cp.async ring depth (build)")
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
    parser.add_argument("--time-on-failure", action="store_true")
    args = parser.parse_args(argv)
    if args.format_study:
        v2b.emit({"format_study": format_study(args.study_rows)})
        return 0
    if not args.no_build:
        build(v2b.V2_SRC, args.v2_lib, args.exl3_ext)
        build(V3_SRC, args.v3_lib, args.exl3_ext, (f"SPARK_ERGO_V3_STAGES={args.stages}",))
    if args.build_only:
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
