"""Prefill comm v2: vectorized ring kernels, compressed TP4 wire formats, FP8 `wo` AllReduce and MoE AllGather.

Everything here is opt-in. With no env var set, nothing in the serving path changes.

Wire formats (one row = `hidden` values, rows are 16-byte multiples for `hidden % 128 == 0`):

  fp8b128   E4M3, one FP32 scale per 128 (amax / 240). The v1 layout the MoE GEMM epilogue writes.  8448 B @ 8192
  fp8b128h  E4M3, one FP16 scale per 128.                                                            8320 B
  int6b64   symmetric INT6 (-31..31), one FP16 scale per 64; nibble plane + 2-bit plane.           6400 B
  nvfp4b16  E2M1, one UE4M3 scale per 16, one FP32 row scale (+12 pad bytes).                       4624 B

Every non-v1 format can carry a static FP32 side band for up to 8 outlier channels (+32 B/row,
`SPARK_ERGO_RING_OUTLIERS="2094,..."`). Side-band channels are zeroed before the block amax and
are summed exactly in FP32 at every ring hop.

The pure-Python reference codec (`ref_encode_row` / `ref_decode_row`) reproduces the CUDA bit layout
and rounding exactly (FP32 ops emulated with IEEE double + single rounding, which is exact for one
+, *, / by Figueroa's p' >= 2p + 2 bound). It runs without torch, so the unit tests and the 3-hop
accuracy study run on any machine.

Env switches (each one causal variable):
  SPARK_ERGO_RING_V2=1              v2 vectorized add/combine kernels on the MoE Ring-FP8-RS (v1 wire)
  SPARK_ERGO_MOE_RING_WIRE=fmt      MoE ring wire format (fp8b128 default; fp8b128h, int6b64, nvfp4b16)
  SPARK_ERGO_MOE_AG_WIRE=fmt        MoE final AllGather wire (bf16 default; fp8b128, fp8b128h)
  SPARK_ERGO_WO_AR_WIRE=fmt         attention `wo` AllReduce wire (bf16 default; fp8b128, fp8b128h, int6b64)
  SPARK_ERGO_RING_OUTLIERS=a,b      static side-band channels (non-v1 formats only)
  SPARK_ERGO_RING_SCALE_BF16=1      read norm scales as BF16 when that copy is bit-exact (else FP32)
  SPARK_ERGO_RING_V2_ADD_PRIORITY   add-stream priority (-1 default, as v1; 0 = yield to GEMMs)
  SPARK_ERGO_RING_V2_MAX_CTAS       grid cap for ring kernels (0 = one CTA per row)
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

FP8B128, FP8B128H, INT6B64, NVFP4B16 = 0, 1, 2, 3
BF16 = 8  # raw bf16 rows (pack input / unpack output)
NONE = -1
FORMATS = {"fp8b128": FP8B128, "fp8b128h": FP8B128H, "int6b64": INT6B64, "nvfp4b16": NVFP4B16}
FORMAT_NAMES = {v: k for k, v in FORMATS.items()}
BLOCK = {FP8B128: 128, FP8B128H: 128, INT6B64: 64, NVFP4B16: 16}
MAX_OUTLIERS = 8
SIDEBAND_BYTES = 4 * MAX_OUTLIERS
FP8_AMAX_DIV = 240.0  # v1 headroom: amax maps to 240, not 448
INT6_QMAX = 31
NVFP4_ROW_DIV = 6.0 * 448.0
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


# ----------------------------------------------------------------------------------------------- layout

def base_row_bytes(fmt: int, hidden: int) -> int:
    if hidden % 128:
        raise ValueError("hidden must be a multiple of 128")
    if fmt == FP8B128:
        return hidden + (hidden // 128) * 4
    if fmt == FP8B128H:
        return hidden + (hidden // 128) * 2
    if fmt == INT6B64:
        return hidden // 2 + hidden // 4 + (hidden // 64) * 2
    if fmt == NVFP4B16:
        return hidden // 2 + hidden // 16 + 16
    if fmt == BF16:
        return 2 * hidden
    raise ValueError(f"unknown wire format {fmt}")


def has_sideband(fmt: int, n_outliers: int) -> bool:
    return n_outliers > 0 and fmt in (FP8B128H, INT6B64, NVFP4B16)


def row_bytes(fmt: int, hidden: int, n_outliers: int = 0) -> int:
    return base_row_bytes(fmt, hidden) + (SIDEBAND_BYTES if has_sideband(fmt, n_outliers) else 0)


def parse_format(name: str | None) -> int | None:
    """`None` / "" / "bf16" -> None (uncompressed), else the format code."""
    key = (name or "").strip().lower()
    if key in ("", "0", "bf16", "off", "none"):
        return None
    if key not in FORMATS:
        raise ValueError(f"unknown wire format {name!r}; expected one of {sorted(FORMATS)} or bf16")
    return FORMATS[key]


def wire_from_env(var: str, env: dict[str, str] | None = None) -> int | None:
    return parse_format((os.environ if env is None else env).get(var))


def outliers_from_env(hidden: int, env: dict[str, str] | None = None) -> tuple[int, ...]:
    raw = (os.environ if env is None else env).get("SPARK_ERGO_RING_OUTLIERS", "")
    return validate_outliers(tuple(int(x) for x in raw.replace(" ", "").split(",") if x), hidden)


def validate_outliers(channels: Sequence[int], hidden: int) -> tuple[int, ...]:
    channels = tuple(int(c) for c in channels)
    if len(channels) > MAX_OUTLIERS or len(set(channels)) != len(channels):
        raise ValueError(f"at most {MAX_OUTLIERS} distinct outlier channels, got {channels}")
    if any(not 0 <= c < hidden for c in channels):
        raise ValueError(f"outlier channels must lie in [0, {hidden})")
    return channels


# --------------------------------------------------------------------------- scalar IEEE emulation

_PACK_F = struct.Struct("<f")
_PACK_E = struct.Struct("<e")


def f32(x: float) -> float:
    return _PACK_F.unpack(_PACK_F.pack(x))[0]


def f16(x: float) -> float:
    """FP32 -> FP16 round-to-nearest-even after clamping to +-65504 (the kernels clamp the same way)."""
    return _PACK_E.unpack(_PACK_E.pack(max(-65504.0, min(65504.0, x))))[0]


def bf16(x: float) -> float:
    bits = struct.unpack("<I", _PACK_F.pack(x))[0]
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000) & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", bits))[0]


_F32_1E12 = f32(1e-12)
_F32_1E30 = f32(1e-30)


def e4m3_encode(x: float) -> int:
    """Exact float -> E4M3FN byte, round-to-nearest-even, satfinite (PTX cvt.rn.satfinite.e4m3x2)."""
    neg = x < 0 or (x == 0 and math.copysign(1.0, x) < 0)
    sign = 0x80 if neg else 0
    a = abs(x)
    if a != a:
        return sign | 0x7F
    if a >= 448.0:
        return sign | 0x7E
    if a < 2.0 ** -6:
        return sign | round(a * 512.0)  # 8 -> 0x08 == min normal, same bits
    m, e = math.frexp(a)
    q = round((m * 2.0 - 1.0) * 8.0)
    e -= 1
    if q == 8:
        q, e = 0, e + 1
    return sign | ((e + 7) << 3) | q


def _e4m3_table() -> tuple[float, ...]:
    out = []
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 15 and m == 7:
            out.append(float("nan"))
        elif e == 0:
            out.append(s * m * 2.0 ** -9)
        else:
            out.append(s * (1.0 + m / 8.0) * 2.0 ** (e - 7))
    return tuple(out)


E4M3 = _e4m3_table()


def e2m1_encode(x: float) -> int:
    a = abs(x)
    idx = (0 if a <= 0.25 else 1 if a < 0.75 else 2 if a <= 1.25 else 3 if a < 1.75 else
           4 if a <= 2.5 else 5 if a < 3.5 else 6 if a <= 5.0 else 7)
    return idx | (8 if (x < 0 and idx) else 0)


def e2m1_decode(code: int) -> float:
    v = E2M1[code & 7]
    return -v if code & 8 else v


# ------------------------------------------------------------------------- reference codec (exact)

def _scale16(amax: float, div: float) -> float:
    s = f32(amax / div) if amax > _F32_1E12 else 1.0
    s = f16(min(s, 65504.0))
    return s if s != 0.0 else 1.0


def ref_encode_row(fmt: int, values: Sequence[float], outliers: Sequence[int] = ()) -> bytes:
    """One row -> wire bytes, bit-identical to the CUDA encoder. `values` must be FP32-representable."""
    h = len(values)
    v = [float(x) for x in values]
    out = bytearray(row_bytes(fmt, h, len(outliers)))
    if has_sideband(fmt, len(outliers)):
        base = base_row_bytes(fmt, h)
        for k, ch in enumerate(outliers):
            _PACK_F.pack_into(out, base + 4 * k, v[ch])
            v[ch] = 0.0
    if fmt in (FP8B128, FP8B128H):
        for b in range(h // 128):
            blk = v[128 * b:128 * b + 128]
            amax = max(map(abs, blk))
            if fmt == FP8B128:
                s = f32(amax / FP8_AMAX_DIV) if amax > _F32_1E12 else 1.0
                _PACK_F.pack_into(out, h + 4 * b, s)
            else:
                s = _scale16(amax, FP8_AMAX_DIV)
                _PACK_E.pack_into(out, h + 2 * b, s)
            inv = f32(1.0 / s)
            for i, x in enumerate(blk):
                out[128 * b + i] = e4m3_encode(f16(f32(x * inv)))
    elif fmt == INT6B64:
        lo_off, sc_off = h // 2, h // 2 + h // 4
        for b in range(h // 64):
            blk = v[64 * b:64 * b + 64]
            s = _scale16(max(map(abs, blk)), float(INT6_QMAX))
            _PACK_E.pack_into(out, sc_off + 2 * b, s)
            inv = f32(1.0 / s)
            for i, x in enumerate(blk):
                e = 64 * b + i
                u = max(-INT6_QMAX, min(INT6_QMAX, round(f32(x * inv)))) + 32
                out[e >> 1] |= (u & 0xF) << (4 * (e & 1))
                out[lo_off + (e >> 2)] |= (u >> 4) << (2 * (e & 3))
    elif fmt == NVFP4B16:
        amax_row = max(map(abs, v))
        g = f32(amax_row / NVFP4_ROW_DIV) if amax_row > _F32_1E30 else 1.0
        g6 = f32(g * 6.0)
        sc_off = h // 2
        _PACK_F.pack_into(out, h // 2 + h // 16, g)
        for b in range(h // 16):
            blk = v[16 * b:16 * b + 16]
            sb = e4m3_encode(f32(max(map(abs, blk)) / g6))
            out[sc_off + b] = sb
            eff = f32(E4M3[sb] * g)
            inv = f32(1.0 / eff) if eff > 0 else 0.0
            for i, x in enumerate(blk):
                e = 16 * b + i
                out[e >> 1] |= e2m1_encode(f32(x * inv)) << (4 * (e & 1))
    else:
        raise ValueError(f"unknown wire format {fmt}")
    return bytes(out)


def ref_decode_row(fmt: int, data: bytes, hidden: int, outliers: Sequence[int] = ()) -> list[float]:
    h = hidden
    out = [0.0] * h
    if fmt in (FP8B128, FP8B128H):
        for b in range(h // 128):
            s = (_PACK_F.unpack_from(data, h + 4 * b)[0] if fmt == FP8B128
                 else _PACK_E.unpack_from(data, h + 2 * b)[0])
            for i in range(128):
                out[128 * b + i] = f32(E4M3[data[128 * b + i]] * s)
    elif fmt == INT6B64:
        lo_off, sc_off = h // 2, h // 2 + h // 4
        for e in range(h):
            if e % 64 == 0:
                s = _PACK_E.unpack_from(data, sc_off + 2 * (e // 64))[0]
            u = ((data[e >> 1] >> (4 * (e & 1))) & 0xF) | (((data[lo_off + (e >> 2)] >> (2 * (e & 3))) & 3) << 4)
            out[e] = f32((u - 32) * s)
    elif fmt == NVFP4B16:
        g = _PACK_F.unpack_from(data, h // 2 + h // 16)[0]
        for e in range(h):
            if e % 16 == 0:
                eff = f32(E4M3[data[h // 2 + e // 16]] * g)
            out[e] = f32(e2m1_decode((data[e >> 1] >> (4 * (e & 1))) & 0xF) * eff)
    else:
        raise ValueError(f"unknown wire format {fmt}")
    if has_sideband(fmt, len(outliers)):
        base = base_row_bytes(fmt, h)
        for k, ch in enumerate(outliers):
            out[ch] = _PACK_F.unpack_from(data, base + 4 * k)[0]
    return out


def ref_add(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [f32(x + y) for x, y in zip(a, b)]


def ref_ring_shard(partials: Sequence[Sequence[float]], wire: int, local: int = FP8B128,
                   outliers: Sequence[int] = (), final_wire: bool = False) -> list[float]:
    """One shard's 3-hop ring reduction exactly as the v2 kernels run it.

    `partials[0..2]` are the hop-order contributions of the three upstream ranks, `partials[3]` the owner's.
    Each rank's local pack is `local` (v1 FP8 for the MoE GEMM epilogue; = `wire` for the wo AllReduce).
    Hop 0 transcodes local -> wire when they differ. `final_wire=True` re-encodes the owner's sum in `wire`
    (the wo AllReduce's AllGather) instead of returning it in FP32 (the MoE fused final combine).
    """
    h = len(partials[0])
    lo_ol = outliers if local != FP8B128 else ()
    locs = [ref_decode_row(local, ref_encode_row(local, p, lo_ol), h, lo_ol) for p in partials]
    send = ref_encode_row(wire, locs[0], outliers)
    for k in (1, 2):
        send = ref_encode_row(wire, ref_add(locs[k], ref_decode_row(wire, send, h, outliers)), outliers)
    total = ref_add(locs[3], ref_decode_row(wire, send, h, outliers))
    if final_wire:
        total = ref_decode_row(wire, ref_encode_row(wire, total, outliers), h, outliers)
    return total


def error_stats(ref: Sequence[float], got: Sequence[float], skip: Sequence[int] = ()) -> dict[str, float]:
    """rel_l2 = ||got - ref|| / ||ref||, cosine, max |err| / max |ref|; `skip` channels excluded (rel_l2_ex)."""
    num = sum((g - r) ** 2 for r, g in zip(ref, got))
    den = sum(r * r for r in ref) or 1.0
    dot = sum(r * g for r, g in zip(ref, got))
    gg = sum(g * g for g in got) or 1.0
    skip_set = set(skip)
    num_ex = sum((g - r) ** 2 for i, (r, g) in enumerate(zip(ref, got)) if i not in skip_set)
    den_ex = sum(r * r for i, r in enumerate(ref) if i not in skip_set) or 1.0
    peak = max(map(abs, ref)) or 1.0
    return {
        "rel_l2": math.sqrt(num / den),
        "rel_l2_ex": math.sqrt(num_ex / den_ex),
        "cosine": dot / math.sqrt(den * gg),
        "max_err_over_peak": max(abs(g - r) for r, g in zip(ref, got)) / peak,
    }


def ergo_like_rows(n_rows: int, hidden: int, ranks: int = 4, seed: int = 0, sink: int | None = 2094,
                   sink_gain: float = 180.0, n_outliers: int = 8, outlier_gain: float = 12.0) -> list:
    """Heavy-tailed TP partials: Student-t(3) per channel, `n_outliers` channels at ~`outlier_gain`x and one
    same-sign sink channel at `sink_gain`x the median magnitude, split over `ranks` partial sums.
    Returns `[row][rank] -> list[float]` (FP32-representable)."""
    import random

    rng = random.Random(seed)
    gains = [1.0] * hidden
    for ch in rng.sample([c for c in range(hidden) if c != sink], n_outliers):
        gains[ch] = outlier_gain * rng.uniform(0.8, 1.6)
    rows = []
    for _ in range(n_rows):
        parts = []
        for _ in range(ranks):
            vals = []
            for ch in range(hidden):
                t = rng.gauss(0.0, 1.0) / math.sqrt(max(1e-12, rng.gammavariate(1.5, 2.0) / 3.0))
                vals.append(f32(0.5 * gains[ch] * t / ranks ** 0.5))
            if sink is not None:
                vals[sink] = f32(sink_gain * 0.5 * 0.6745 / ranks * (1.0 + 0.05 * rng.gauss(0.0, 1.0)))
            parts.append(vals)
        rows.append(parts)
    return rows


# --------------------------------------------------------------------------------- CUDA library

class _Outliers(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int), ("ch", ctypes.c_int * MAX_OUTLIERS)]


@lru_cache(maxsize=None)
def _outliers_struct(channels: tuple[int, ...]) -> _Outliers:
    s = _Outliers()
    s.n = len(channels)
    for i, c in enumerate(channels):
        s.ch[i] = c
    return s


def library_path() -> Path:
    env = os.environ.get("SPARK_ERGO_PREFILL_COMM_V2_LIB")
    if env:
        return Path(env)
    local = Path(__file__).resolve().parents[1] / "csrc" / "libprefill_comm_v2.so"
    return local if local.exists() else Path("/tmp/libprefill_comm_v2.so")


@lru_cache(maxsize=1)
def _lib():
    path = library_path()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"prefill comm v2 needs the SM121 build: {path}") from exc
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.pcv2_row_bytes.argtypes = [i32, i32, i32]
    lib.pcv2_row_bytes.restype = i64
    lib.pcv2_rowop.argtypes = [i32, i32, i32, p, i64, p, i64, p, i64, i32, i32, _Outliers, i32, p]
    lib.pcv2_rowop.restype = ctypes.c_char_p
    lib.pcv2_final_combine.argtypes = (
        [i32, i32, i32, i32] + [p] * 8 + [i64, i32, i32, i32, i32, ctypes.c_float, _Outliers, i32, p]
    )
    lib.pcv2_final_combine.restype = ctypes.c_char_p
    return lib


def _max_ctas() -> int:
    return int(os.environ.get("SPARK_ERGO_RING_V2_MAX_CTAS", "0") or 0)


def _check(error, what: str) -> None:
    if error is not None:
        raise RuntimeError(f"{what} failed: {error.decode()}")


def _stream_ptr(t) -> int:
    import torch

    return torch.cuda.current_stream(t.device).cuda_stream


def rowop(fa: int, fb: int, fo: int, a, a_stride: int, b, b_stride: int, out, out_stride: int,
          rows: int, hidden: int, outliers: tuple[int, ...] = ()) -> None:
    """out[r] = encode_fo(decode_fa(a[r]) (+ decode_fb(b[r]))) for r < rows; strides in bytes.

    fa == BF16 packs bf16 rows; fo == BF16 unpacks to bf16; fb == NONE drops the second operand.
    """
    if rows <= 0:
        return
    import torch

    with torch.cuda.device(out.device):
        _check(_lib().pcv2_rowop(
            fa, fb, fo, a.data_ptr(), a_stride, b.data_ptr() if b is not None else None, b_stride,
            out.data_ptr(), out_stride, rows, hidden, _outliers_struct(tuple(outliers)), _max_ctas(),
            _stream_ptr(out),
        ), "pcv2_rowop")


def _rows_of(pack, rb: int) -> int:
    if not pack.is_contiguous() or pack.numel() % rb:
        raise ValueError(f"packed buffer must be contiguous with {rb}-byte rows")
    return pack.numel() // rb


def pack_bf16(x, out, fmt: int, slot_idx: int = 0, outliers: tuple[int, ...] = ()) -> None:
    """BF16 `[rows, hidden]` -> slot `slot_idx` of `out` `[rows, slots, rb]` (or `[rows, rb]`)."""
    import torch

    rows, hidden = x.shape
    rb = row_bytes(fmt, hidden, len(outliers))
    slots = int(out.shape[1]) if out.dim() == 3 else 1
    if int(out.shape[-1]) != rb or out.dtype != torch.uint8:
        raise ValueError(f"out rows must be {rb} uint8 bytes")
    src = x.to(torch.bfloat16).contiguous()
    rowop(BF16, NONE, fmt, src, 2 * hidden, None, 0, out[:, slot_idx] if out.dim() == 3 else out,
          slots * rb, rows, hidden, outliers)


def ring_add(out, a, b, hidden: int, fmt_out: int, fmt_a: int | None = None, fmt_b: int | None = None,
             outliers: tuple[int, ...] = ()) -> None:
    """out = fmt_out(dec(a) + dec(b)) row by row (b None: transcode). `out is a` adds in place (same format)."""
    fmt_a = fmt_out if fmt_a is None else fmt_a
    fmt_b = fmt_out if fmt_b is None else fmt_b
    rb_a = row_bytes(fmt_a, hidden, len(outliers))
    rb_o = row_bytes(fmt_out, hidden, len(outliers))
    rows = _rows_of(a, rb_a)
    if _rows_of(out, rb_o) != rows:
        raise ValueError("out and a must hold the same number of rows")
    if b is not None and _rows_of(b, row_bytes(fmt_b, hidden, len(outliers))) != rows:
        raise ValueError("b and a must hold the same number of rows")
    if out.data_ptr() == a.data_ptr() and fmt_a != fmt_out:
        raise ValueError("in-place add needs fmt_a == fmt_out")
    rb_b = row_bytes(fmt_b, hidden, len(outliers))
    rowop(fmt_a, fmt_b if b is not None else NONE, fmt_out, a, rb_a, b, rb_b, out, rb_o, rows, hidden, outliers)


def unpack_bf16(out, a, hidden: int, fmt_a: int, b=None, fmt_b: int | None = None,
                outliers: tuple[int, ...] = ()) -> None:
    """out `[rows, hidden]` bf16 = bf16(dec(a) (+ dec(b)))."""
    rb_a = row_bytes(fmt_a, hidden, len(outliers))
    rows = _rows_of(a, rb_a)
    if not out.is_contiguous() or out.numel() != rows * hidden:
        raise ValueError("out must be a contiguous [rows, hidden] bf16 tensor")
    fb = NONE if b is None else (fmt_a if fmt_b is None else fmt_b)
    rb_b = row_bytes(fb, hidden, len(outliers)) if b is not None else 0
    rowop(fmt_a, fb, BF16, a, rb_a, b, rb_b, out, 2 * hidden, rows, hidden, outliers)


_BF16_SCALES: dict[tuple[int, int], Any] = {}


def norm_scale_operand(scale):
    """(tensor, is_bf16): a BF16 copy when `SPARK_ERGO_RING_SCALE_BF16=1` and it is bit-exact, else FP32."""
    import torch

    fp32 = scale.to(torch.float32).contiguous()
    if os.environ.get("SPARK_ERGO_RING_SCALE_BF16", "0") != "1":
        return fp32, False
    key = (fp32.data_ptr(), fp32.numel())
    hit = _BF16_SCALES.get(key)
    if hit is None:
        cand = fp32.to(torch.bfloat16)
        hit = _BF16_SCALES[key] = (cand, True) if torch.equal(cand.float(), fp32) else (fp32, False)
    return hit


def final_rmsnorm_combine_v2(
    out_bf16, a_pack, b_pack, expert_scale, shared_scale, topk_ids, topk_weights, valid_rows: int, eps: float,
    hidden: int, fmt_a: int = FP8B128, fmt_b: int = FP8B128, out_pack=None, fmt_out: int = NONE,
    outliers: tuple[int, ...] = (), scale_bf16: bool = False,
) -> None:
    """v2 of `fp8_b128_final_rmsnorm_combine` (same math, any wire format for b, optional packed output).

    a_pack `[rows, top_k + 1, rb_a]`, b_pack `[rows, top_k + 1, rb_b]`. `out_bf16` `[rows, hidden]` or None.
    `out_pack` `[rows, rb_out]` gets the bf16 result re-encoded in `fmt_out` (the AllGather payload) or None.
    Scales are FP32 (or BF16 with `scale_bf16=True`), ids int32, weights FP32, all contiguous.
    """
    import torch

    if out_bf16 is None and out_pack is None:
        raise ValueError("need out_bf16 and/or out_pack")
    rows = int(a_pack.shape[0])
    top_k = int(a_pack.shape[1]) - 1
    n_ol = len(outliers)
    if int(a_pack.shape[2]) != row_bytes(fmt_a, hidden, n_ol) or int(b_pack.shape[2]) != row_bytes(fmt_b, hidden, n_ol):
        raise ValueError("a_pack / b_pack row bytes do not match their formats")
    if int(b_pack.shape[0]) != rows or not (a_pack.is_contiguous() and b_pack.is_contiguous()):
        raise ValueError("a_pack and b_pack must be contiguous and hold the same rows")
    if out_pack is not None and (fmt_out == NONE or tuple(out_pack.shape) != (rows, row_bytes(fmt_out, hidden, n_ol))):
        raise ValueError("out_pack must be [rows, row_bytes(fmt_out)]")
    if out_bf16 is not None and (tuple(out_bf16.shape) != (rows, hidden) or out_bf16.dtype != torch.bfloat16
                                 or not out_bf16.is_contiguous()):
        raise ValueError("out_bf16 must be a contiguous bfloat16 [rows, hidden] tensor")
    for t in (topk_ids, topk_weights, expert_scale, shared_scale):
        if not t.is_contiguous():
            raise ValueError("ids, weights and scales must be contiguous")
    valid_rows = max(0, min(int(valid_rows), rows, int(topk_ids.shape[0]), int(topk_weights.shape[0])))
    dev = (out_bf16 if out_bf16 is not None else out_pack)
    with torch.cuda.device(dev.device):
        _check(_lib().pcv2_final_combine(
            fmt_a, fmt_b, fmt_out if out_pack is not None else NONE, int(bool(scale_bf16)),
            a_pack.data_ptr(), b_pack.data_ptr(), expert_scale.data_ptr(), shared_scale.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(),
            out_bf16.data_ptr() if out_bf16 is not None else None,
            out_pack.data_ptr() if out_pack is not None else None,
            int(out_pack.shape[1]) if out_pack is not None else 0,
            rows, valid_rows, top_k, hidden, float(eps), _outliers_struct(tuple(outliers)), _max_ctas(),
            _stream_ptr(dev),
        ), "pcv2_final_combine")


# ------------------------------------------------------------------------------------- ring paths

def _gp():
    from spark_ergo.vllm_plugin import grouped_prefill

    return grouped_prefill


def _add_stream(device):
    return _gp()._stream("ring_add_v2", device, priority=int(os.environ.get("SPARK_ERGO_RING_V2_ADD_PRIORITY", "-1")))


def _ring_fused_hops_v2(
    pack_buf, hidden: int, expert_scale, shared_scale, scale_bf16: bool, ids, weights, valid_n: int, eps: float,
    out_bf16, out_pack, fmt_ag: int, recv_cw, recv_ccw, stage_cw, stage_ccw, group, rank: int,
    n_sub: int | None, comm_stream, add_stream, wire: int, outliers: tuple[int, ...],
) -> None:
    """`grouped_prefill._ring_fused_hops` with v2 kernels and any ring wire format.

    `pack_buf` `[4, C, slots, 8448]` stays the v1 FP8 layout the GEMM epilogue writes. wire == fp8b128: identical
    wire/event pattern to v1, in-place v2 adds. Other wires: hop 0 transcodes the outgoing local rows into
    `stage_*` (`[C/2, slots, rb_wire]`), every add writes `stage_* = wire(v1_local + wire_recv)`, the next hop
    sends `stage_*`, and the last hop fuses v1 local + wire recv into the RMSNorm combine. A sub-chunk's add
    starts only after its batch (send + recv) completes, so rewriting the stage rows it just sent is safe.
    """
    import torch
    import torch.distributed as dist

    c_half = pack_buf.shape[1] // 2
    if n_sub is None:
        n_sub = int(os.environ.get("SPARK_ERGO_FP8_RING_SUBCHUNKS", "0")) or (
            4 if c_half >= 256 else 2 if c_half >= 128 else 1
        )
    n_sub = max(1, min(int(n_sub), c_half))
    bounds = [c_half * j // n_sub for j in range(n_sub + 1)]
    staged = wire != FP8B128
    add_done = [torch.cuda.Event() for _ in range(n_sub)]
    tx_done = [torch.cuda.Event() for _ in range(n_sub)] if staged else None

    nxt = dist.get_global_rank(group, (rank + 1) % 4)
    prv = dist.get_global_rank(group, (rank - 1) % 4)
    for k in range(3):
        cw_send, cw_recv = (rank - 1 - k) % 4, (rank - 2 - k) % 4
        ccw_send, ccw_recv = (rank + 1 + k) % 4, (rank + 2 + k) % 4
        for j in range(n_sub):
            lo, hi = bounds[j], bounds[j + 1]
            if staged and k == 0:
                with torch.cuda.stream(add_stream):
                    ring_add(stage_cw[lo:hi], pack_buf[cw_send, lo:hi], None, hidden, wire, FP8B128,
                             outliers=outliers)
                    ring_add(stage_ccw[lo:hi], pack_buf[ccw_send, c_half + lo:c_half + hi], None, hidden, wire,
                             FP8B128, outliers=outliers)
                    tx_done[j].record(add_stream)
            with torch.cuda.stream(comm_stream):
                if k:
                    comm_stream.wait_event(add_done[j])  # sends what add(k-1, j) wrote, reuses its recv rows
                elif staged:
                    comm_stream.wait_event(tx_done[j])
                send_cw = stage_cw[lo:hi] if staged else pack_buf[cw_send, lo:hi]
                send_ccw = stage_ccw[lo:hi] if staged else pack_buf[ccw_send, c_half + lo:c_half + hi]
                reqs = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, send_cw, nxt, group=group),
                    dist.P2POp(dist.irecv, recv_cw[lo:hi], prv, group=group),
                    dist.P2POp(dist.isend, send_ccw, prv, group=group),
                    dist.P2POp(dist.irecv, recv_ccw[lo:hi], nxt, group=group),
                ])
            with torch.cuda.stream(add_stream):
                for req in reqs:
                    req.wait()
                if k < 2:
                    for base, recv, stage, dst in ((0, recv_cw, stage_cw, cw_recv), (c_half, recv_ccw, stage_ccw, ccw_recv)):
                        local = pack_buf[dst, base + lo:base + hi]
                        target = stage[lo:hi] if staged else local
                        ring_add(target, local, recv[lo:hi], hidden, wire, FP8B128, outliers=outliers)
                    add_done[j].record(add_stream)
                else:
                    for base, recv in ((0, recv_cw), (c_half, recv_ccw)):
                        r0, r1 = base + lo, base + hi
                        final_rmsnorm_combine_v2(
                            out_bf16[r0:r1] if out_bf16 is not None else None,
                            pack_buf[rank, r0:r1], recv[lo:hi], expert_scale, shared_scale,
                            ids[r0:], weights[r0:], max(0, min(r1, valid_n) - r0), eps, hidden,
                            FP8B128, wire, out_pack[r0:r1] if out_pack is not None else None, fmt_ag,
                            outliers, scale_bf16,
                        )


def grouped_prefill_fp8_tp4_pipelined_v2(
    x, shared_fn, route_fn, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
    expert_norm_scale, shared_norm_scale, eps: float, micro_chunk: int | None = None,
    group=None, rank: int | None = None, world_size: int | None = None, x_chunks_fn=None,
    defer_tail_wait: bool = False, wire: int | None = None, fmt_ag: int | None = None,
    outliers: tuple[int, ...] | None = None,
):
    """Drop-in for `grouped_prefill.grouped_prefill_fp8_tp4_pipelined` (same signature, same stream/event contract).

    Differences, each from its own env var unless passed: v2 ring kernels; ring wire `SPARK_ERGO_MOE_RING_WIRE`;
    AllGather wire `SPARK_ERGO_MOE_AG_WIRE` (FP8: the fused combine writes packed rows, the gather moves them,
    and every rank, the owner included, unpacks the same bytes so all ranks keep identical hidden states).
    """
    import torch
    import torch.distributed as dist

    gp = _gp()
    group, rank = gp._tp_ring(group, rank, world_size)
    num_tokens, hidden = x.shape
    device = x.device
    wire = (wire_from_env("SPARK_ERGO_MOE_RING_WIRE") or FP8B128) if wire is None else wire
    fmt_ag = wire_from_env("SPARK_ERGO_MOE_AG_WIRE") if fmt_ag is None else (None if fmt_ag == NONE else fmt_ag)
    if fmt_ag not in (None, FP8B128, FP8B128H):
        raise ValueError("MoE AllGather wire must be bf16, fp8b128 or fp8b128h")
    outliers = outliers_from_env(hidden) if outliers is None else validate_outliers(outliers, hidden)
    out = torch.empty((gp._round_up(num_tokens, 8), hidden), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return (out, []) if defer_tail_wait else out
    plan = gp._micro_chunk_plan(num_tokens, micro_chunk, rank)
    max_slots = int(os.environ.get("SPARK_ERGO_PREFILL_PACK_SLOTS", "2") or 2)
    n_slots = min(max(2, max_slots), len(plan))
    slot_rows = max(p[2] for p in plan)
    chunk_max = slot_rows // 4
    rb_v1 = gp.fp8_b128_row_bytes(hidden)
    rb_wire = row_bytes(wire, hidden, len(outliers))
    rb_ag = row_bytes(fmt_ag, hidden, len(outliers)) if fmt_ag is not None else 0
    expert_scale, scale_bf16 = norm_scale_operand(expert_norm_scale)
    shared_scale, shared_bf16 = norm_scale_operand(shared_norm_scale)
    if shared_bf16 != scale_bf16:  # one kernel reads both with one dtype
        expert_scale = expert_norm_scale.to(torch.float32).contiguous()
        shared_scale = shared_norm_scale.to(torch.float32).contiguous()
        scale_bf16 = False

    main = torch.cuda.current_stream(device)
    comm_stream = gp.get_ring_comm_stream(device)
    add_stream = _add_stream(device)
    compute_done = [torch.cuda.Event() for _ in range(n_slots)]
    comm_done = [torch.cuda.Event() for _ in plan]
    ws = gp._workspace

    for idx, (lo, hi, t_pad, valid_n) in enumerate(plan):
        slot = idx % n_slots
        x_mc = x[lo:hi] if x_chunks_fn is None else x_chunks_fn(idx, lo, hi)
        shared_partial = shared_fn(x_mc)
        topk_weights, topk_ids = route_fn(x_mc)
        if idx == 0:
            top_k = int(topk_ids.shape[1])
            packs = ws("pack_buf", (n_slots, slot_rows, top_k + 1, rb_v1), torch.uint8, device)
            combined = (ws("ring_combined", (n_slots, chunk_max, hidden), torch.bfloat16, device)
                        if fmt_ag is None else None)
            ids_ws = [ws(f"ring_ids_{s}", (chunk_max, top_k), torch.int32, device) for s in range(n_slots)]
            weights_ws = [ws(f"ring_weights_{s}", (chunk_max, top_k), torch.float32, device) for s in range(n_slots)]
            recv_shape = (chunk_max // 2, top_k + 1, rb_wire)
            recv_cw = ws("ring_v2_recv_cw", recv_shape, torch.uint8, device)
            recv_ccw = ws("ring_v2_recv_ccw", recv_shape, torch.uint8, device)
            stage_cw = ws("ring_v2_stage_cw", recv_shape, torch.uint8, device) if wire != FP8B128 else None
            stage_ccw = ws("ring_v2_stage_ccw", recv_shape, torch.uint8, device) if wire != FP8B128 else None
            if fmt_ag is not None:
                ag_local = ws("ring_v2_ag_local", (n_slots, chunk_max, rb_ag), torch.uint8, device)
                ag_full = ws("ring_v2_ag_full", (n_slots, slot_rows, rb_ag), torch.uint8, device)
        if idx >= n_slots:
            main.wait_event(comm_done[idx - n_slots])

        rows = hi - lo
        pack = packs[slot, :t_pad]
        if t_pad != rows:
            pack[rows:].zero_()
        pack_bf16(shared_partial, pack, FP8B128, slot_idx=0)  # v1 math, no add: same bytes as v1's pack
        del shared_partial
        gp.grouped_prefill_fp8_tp4_pack(
            x_mc, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, pack,
        )
        chunk = t_pad // 4
        start = rank * chunk
        ids = ids_ws[slot][:valid_n]
        weights = weights_ws[slot][:valid_n]
        if valid_n > 0:
            ids.copy_(topk_ids[start:start + valid_n])
            weights.copy_(topk_weights[start:start + valid_n])
        compute_done[slot].record(main)

        comm_stream.wait_event(compute_done[slot])
        add_stream.wait_event(compute_done[slot])
        h = chunk // 2
        _ring_fused_hops_v2(
            pack.view(4, chunk, top_k + 1, rb_v1), hidden, expert_scale, shared_scale, scale_bf16, ids, weights,
            valid_n, eps,
            combined[slot, :chunk] if fmt_ag is None else None,
            ag_local[slot, :chunk] if fmt_ag is not None else None, fmt_ag if fmt_ag is not None else NONE,
            recv_cw[:h], recv_ccw[:h], stage_cw[:h] if stage_cw is not None else None,
            stage_ccw[:h] if stage_ccw is not None else None, group, rank, None, comm_stream, add_stream,
            wire, outliers,
        )
        comm_stream.wait_stream(add_stream)
        with torch.cuda.stream(comm_stream):
            if fmt_ag is None:
                dist.all_gather_into_tensor(out[lo:lo + t_pad], combined[slot, :chunk], group=group)
            else:
                dist.all_gather_into_tensor(ag_full[slot, :t_pad], ag_local[slot, :chunk], group=group)
                unpack_bf16(out[lo:lo + t_pad], ag_full[slot, :t_pad], hidden, fmt_ag, outliers=outliers)
        comm_done[idx].record(comm_stream)
    if defer_tail_wait:
        return out[:num_tokens], comm_done
    main.wait_stream(comm_stream)
    main.wait_stream(add_stream)
    return out[:num_tokens]


def tp4_allreduce_rows_async_v2(ws, lo: int, hi: int, group=None, rank: int | None = None,
                                world_size: int | None = None, wire: int | None = None,
                                outliers: tuple[int, ...] | None = None):
    """Drop-in for `grouped_prefill.tp4_allreduce_rows_async` (same args, same returned comm-stream event).

    `SPARK_ERGO_WO_AR_WIRE` (or `wire`) unset/bf16: calls the v1 BF16 NCCL AllReduce unchanged. Otherwise, all on
    the ring comm stream: pack `ws[lo:hi]` -> neighbor-only 3-hop Ring-RS in `wire` (v2 in-place adds) -> the
    owner's sum is re-encoded in `wire` -> AllGather of the packed shards -> unpack into `ws[lo:hi]`. Every rank
    unpacks the same gathered bytes, so all ranks end bitwise identical, like an AllReduce. Wire bytes per rank
    vs BF16 ring AllReduce: row_bytes(wire) / (2 * hidden) on both phases (0.516x for fp8b128 @ 8192).
    Workspaces are allocated while the comm stream is current, so a regrow only frees comm-ordered memory.
    """
    import torch
    import torch.distributed as dist

    gp = _gp()
    hidden = int(ws.shape[1])
    wire = wire_from_env("SPARK_ERGO_WO_AR_WIRE") if wire is None else wire
    if wire is None or ws.dtype != torch.bfloat16 or tuple(ws.stride()) != (hidden, 1) or hidden % 1024:
        return gp.tp4_allreduce_rows_async(ws, lo, hi, group, rank, world_size)
    outliers = outliers_from_env(hidden) if outliers is None else validate_outliers(outliers, hidden)
    group, rank = gp._tp_ring(group, rank, world_size)
    rows = hi - lo
    device = ws.device
    main = torch.cuda.current_stream(device)
    comm = gp.get_ring_comm_stream(device)
    ready = torch.cuda.Event()
    ready.record(main)
    comm.wait_event(ready)
    t_pad = gp._round_up(max(rows, 1), 8)
    chunk = t_pad // 4
    c_half = chunk // 2
    rb = row_bytes(wire, hidden, len(outliers))
    with torch.cuda.stream(comm):
        if rows > 0:
            pack = gp._workspace("wo_ar_v2_pack", (t_pad, rb), torch.uint8, device)
            recv_cw = gp._workspace("wo_ar_v2_recv_cw", (c_half, rb), torch.uint8, device)
            recv_ccw = gp._workspace("wo_ar_v2_recv_ccw", (c_half, rb), torch.uint8, device)
            local = gp._workspace("wo_ar_v2_local", (chunk, rb), torch.uint8, device)
            gathered = gp._workspace("wo_ar_v2_gathered", (t_pad, rb), torch.uint8, device)
            rowop(BF16, NONE, wire, ws[lo:hi], 2 * hidden, None, 0, pack, rb, rows, hidden, outliers)
            if t_pad != rows:
                pack[rows:].zero_()  # all-zero bytes decode to 0 in every format
            view = pack.view(4, chunk, rb)
            nxt = dist.get_global_rank(group, (rank + 1) % 4)
            prv = dist.get_global_rank(group, (rank - 1) % 4)
            for k in range(3):
                cw_send, cw_recv = (rank - 1 - k) % 4, (rank - 2 - k) % 4
                ccw_send, ccw_recv = (rank + 1 + k) % 4, (rank + 2 + k) % 4
                reqs = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, view[cw_send, :c_half], nxt, group=group),
                    dist.P2POp(dist.irecv, recv_cw, prv, group=group),
                    dist.P2POp(dist.isend, view[ccw_send, c_half:], prv, group=group),
                    dist.P2POp(dist.irecv, recv_ccw, nxt, group=group),
                ])
                for req in reqs:
                    req.wait()
                if k < 2:
                    ring_add(view[cw_recv, :c_half], view[cw_recv, :c_half], recv_cw, hidden, wire, outliers=outliers)
                    ring_add(view[ccw_recv, c_half:], view[ccw_recv, c_half:], recv_ccw, hidden, wire, outliers=outliers)
                else:
                    ring_add(local[:c_half], view[rank, :c_half], recv_cw, hidden, wire, outliers=outliers)
                    ring_add(local[c_half:], view[rank, c_half:], recv_ccw, hidden, wire, outliers=outliers)
            dist.all_gather_into_tensor(gathered, local, group=group)
            unpack_bf16(ws[lo:hi], gathered[:rows], hidden, wire, outliers=outliers)
    done = torch.cuda.Event()
    done.record(comm)
    return done


def tp4_allreduce_chunks_async_v2(layer, x, bounds, group=None, rank: int | None = None,
                                  world_size: int | None = None):
    """`grouped_prefill.tp4_allreduce_chunks_async` with `tp4_allreduce_rows_async_v2` (Stage B `wo` path)."""
    import torch

    gp = _gp()
    torch.cuda.current_stream(x.device).wait_stream(gp.get_ring_comm_stream(x.device))
    out, done = None, []
    for lo, hi in bounds:
        out = gp.linear_apply_into(layer, x[lo:hi], bounds[-1][1], lo, out)
        done.append(tp4_allreduce_rows_async_v2(out, lo, hi, group, rank, world_size))
    return out, done


# ----------------------------------------------------------------------------------- NCCL sweep

NCCL_SWEEP_BASE = {
    "NCCL_MAX_NCHANNELS": "4", "NCCL_MIN_NCHANNELS": "4", "NCCL_BUFFSIZE": "4194304",
    "CUDA_DEVICE_MAX_CONNECTIONS": "32", "SPARK_ERGO_FP8_RING_SUBCHUNKS": "0",
}
NCCL_SWEEP_AXES = {
    "NCCL_MAX_NCHANNELS+NCCL_MIN_NCHANNELS": ["2", "8"],
    "NCCL_NTHREADS": ["128", "256", "512"],
    "NCCL_NCHANNELS_PER_NET_PEER": ["1", "2", "4"],
    "NCCL_P2P_NET_CHUNKSIZE": ["131072", "524288", "2097152"],
    "NCCL_BUFFSIZE": ["8388608", "16777216"],
    "CUDA_DEVICE_MAX_CONNECTIONS": ["8", "16"],
    "SPARK_ERGO_FP8_RING_SUBCHUNKS": ["1", "2", "8"],
    "SPARK_ERGO_RING_V2_ADD_PRIORITY": ["0"],
    "SPARK_ERGO_RING_V2_MAX_CTAS": ["48", "96"],
}


def nccl_sweep_matrix() -> list[dict[str, str]]:
    """One-factor-at-a-time runs around the production NCCL env (run 0 is the baseline)."""
    runs = [dict(NCCL_SWEEP_BASE)]
    for axis, values in NCCL_SWEEP_AXES.items():
        for value in values:
            run = dict(NCCL_SWEEP_BASE)
            for key in axis.split("+"):
                run[key] = value
            runs.append(run)
    return runs
