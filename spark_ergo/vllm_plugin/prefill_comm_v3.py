"""Prefill comm v3: NVFP4B16E8 / NVFP4B32 wire+local formats, zero-transcode MoE ring, forced BF16 norm scales,
zero-unpack FP8 AllGathers and fused-scale packing of cuBLASLt FP8 GEMM outputs. Builds on prefill_comm_v2, which
stays unchanged.

Everything is opt-in. With no env var set, the v3 entry points move the same bytes as v2.

New formats (`spark_ergo/csrc/prefill_comm_kernels_v3.cu` has the exact epilogue contracts):
  nvfp4b16e8 (4)  E2M1, UE4M3 per 16, UE8M0 exponent per 128, no row scale. 4672 B @ 8192, 4704 B with the side band.
                  The MoE down_proj epilogue format of grouped_prefill_fp8_v3.cu (its out_fmt 4), bit for bit.
  nvfp4b32 (5)    E2M1, one FP16 scale (amax / 6) per 32, no row scale.    4608 B @ 8192, 4640 B with the side band.
                  Less accurate than nvfp4b16e8 (see scripts/bench_prefill_comm_v3.py study); kept for A/B.
Blocks are self-contained, so a GEMM epilogue can write them tile by tile and the ring adds them in place.

Env switches (each one causal variable):
  SPARK_ERGO_MOE_LOCAL_PACK=fmt     MoE pack-buffer row format: fp8b128 (default, v1 epilogue), nvfp4b16e8 or
                                    nvfp4b32 (these need wire == local: in-place adds, no transcode, no stage buffers).
  SPARK_ERGO_MOE_RING_WIRE=fmt      as v2, plus nvfp4b16e8, nvfp4b32
  SPARK_ERGO_MOE_AG_WIRE=fmt        as v2 (bf16, fp8b128, fp8b128h)
  SPARK_ERGO_WO_AR_WIRE=fmt         as v2, plus nvfp4b16e8, nvfp4b32
  SPARK_ERGO_RING_OUTLIERS=a,b      as v2 (now also on nvfp4b16e8, nvfp4b32)
  SPARK_ERGO_RING_SCALE_BF16=force  BF16 norm scales even when not BF16-exact (1 = v2's exact-only, 0 = FP32)
  SPARK_ERGO_ZERO_UNPACK_AG=1       v3 entry points return the gathered packed rows (`PackedRows`), no BF16 unpack.
                                    Set it only when the consumer decodes packed rows (fused residual norm).
  SPARK_ERGO_RING_SUBCHUNKS=n       ring sub-chunks per hop (1, 2, 4, ...); else SPARK_ERGO_FP8_RING_SUBCHUNKS; else auto
  SPARK_ERGO_PREFILL_COMM_V3_LIB    path of libprefill_comm_v3.so
  SPARK_ERGO_RING_V2_ADD_PRIORITY / SPARK_ERGO_RING_V2_MAX_CTAS apply to v3 too.

The reference codec reproduces the CUDA bytes exactly and runs without torch (unit tests, accuracy study).
"""

from __future__ import annotations

import os
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from spark_ergo.vllm_plugin import prefill_comm_v2 as v2
from spark_ergo.vllm_plugin.prefill_comm_v2 import (  # noqa: F401  (re-exported)
    _PACK_E, _PACK_F, BF16, E2M1, E4M3, FP8B128, FP8B128H, INT6B64, MAX_OUTLIERS, NONE, NVFP4B16, SIDEBAND_BYTES,
    _scale16, bf16, e2m1_decode, e2m1_encode, e4m3_encode, error_stats, ergo_like_rows, f16, f32, ref_add,
    validate_outliers,
)

NVFP4B16E8 = 4  # == grouped_prefill_fp8_v3 OUT_NVFP4B16E8
NVFP4B32 = 5
BF16S = 9  # kernel-internal: bf16 rows times x_scale[row] * w_scale[col] (pack_scaled_bf16 input)
FORMATS = {**v2.FORMATS, "nvfp4b16e8": NVFP4B16E8, "nvfp4b32": NVFP4B32}
FORMAT_NAMES = {v: k for k, v in FORMATS.items()}
WIRES = tuple(FORMATS.values())
BLOCK = {**v2.BLOCK, NVFP4B16E8: 16, NVFP4B32: 32}
LOCAL_PACKS = (FP8B128, NVFP4B16E8, NVFP4B32)  # MoE pack-buffer formats; the 4-bit ones need wire == local
E2M1_MAX = 6.0
RCP = {d: f32(1.0 / d) for d in (240, 31, 6, 2688)}  # the RCP_<d> literals of the CUDA file


# ----------------------------------------------------------------------------------------------- layout

def base_row_bytes(fmt: int, hidden: int) -> int:
    if fmt in (NVFP4B16E8, NVFP4B32) and hidden % 128:
        raise ValueError("hidden must be a multiple of 128")
    if fmt == NVFP4B16E8:
        return (hidden // 2 + hidden // 16 + hidden // 128 + 15) // 16 * 16
    if fmt == NVFP4B32:
        return hidden // 2 + (hidden // 32) * 2
    return v2.base_row_bytes(fmt, hidden)


def has_sideband(fmt: int, n_outliers: int) -> bool:
    return n_outliers > 0 and fmt in (FP8B128H, INT6B64, NVFP4B16, NVFP4B16E8, NVFP4B32)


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


def _env(env: dict[str, str] | None) -> Any:
    return os.environ if env is None else env


def wire_from_env(var: str, env: dict[str, str] | None = None) -> int | None:
    return parse_format(_env(env).get(var))


def outliers_from_env(hidden: int, env: dict[str, str] | None = None) -> tuple[int, ...]:
    return v2.outliers_from_env(hidden, env)


def scale_bf16_mode(env: dict[str, str] | None = None) -> str:
    """SPARK_ERGO_RING_SCALE_BF16: "off" (FP32), "exact" (BF16 only when bit-exact, v2's =1) or "force"."""
    raw = _env(env).get("SPARK_ERGO_RING_SCALE_BF16", "0").strip().lower()
    modes = {"": "off", "0": "off", "off": "off", "1": "exact", "exact": "exact", "force": "force"}
    if raw not in modes:
        raise ValueError(f"SPARK_ERGO_RING_SCALE_BF16 must be 0, 1 or force, got {raw!r}")
    return modes[raw]


def zero_unpack_from_env(env: dict[str, str] | None = None) -> bool:
    return _env(env).get("SPARK_ERGO_ZERO_UNPACK_AG", "0").strip() == "1"


def ring_subchunks(c_half: int, env: dict[str, str] | None = None) -> int:
    """Sub-chunks per ring hop for `c_half` rows per direction (v2's auto rule when unset)."""
    e = _env(env)
    raw = (e.get("SPARK_ERGO_RING_SUBCHUNKS") or e.get("SPARK_ERGO_FP8_RING_SUBCHUNKS") or "0").strip()
    n = int(raw)
    if n < 0:
        raise ValueError(f"ring sub-chunks must be >= 0 (0 = auto), got {n}")
    n = n or (4 if c_half >= 256 else 2 if c_half >= 128 else 1)
    return max(1, min(n, max(c_half, 1)))


# ------------------------------------------------------------------------- reference codec (exact)

def group_exponent(gmax: float) -> int:
    """NVFP4B16E8 UE8M0 exponent: r = fp32(gmax / 2688), E = max(exponent_bits(r) + (mantissa_bits(r) != 0), 1)."""
    bits = int.from_bytes(_PACK_F.pack(f32(gmax / 2688.0)), "little")
    return max((bits >> 23) + (1 if bits & 0x7FFFFF else 0), 1)


def _ref_encode_nvfp4b16e8(v: list[float], out: bytearray) -> None:
    h = len(v)
    for gi in range(h // 128):
        e = group_exponent(max(map(abs, v[128 * gi:128 * gi + 128])))
        out[h // 2 + h // 16 + gi] = e
        g = 2.0 ** (e - 127)
        for b in range(8 * gi, 8 * gi + 8):
            blk = v[16 * b:16 * b + 16]
            sb = e4m3_encode(f32(max(map(abs, blk)) / f32(6.0 * g)))
            out[h // 2 + b] = sb
            eff = f32(E4M3[sb] * g)
            inv = f32(1.0 / eff) if eff > 0 else 0.0
            for i, x in enumerate(blk):
                el = 16 * b + i
                out[el >> 1] |= e2m1_encode(f32(x * inv)) << (4 * (el & 1))


def ref_encode_row(fmt: int, values: Sequence[float], outliers: Sequence[int] = ()) -> bytes:
    """One row -> wire bytes, bit-identical to the CUDA encoder. `values` must be FP32-representable."""
    if fmt not in (NVFP4B16E8, NVFP4B32):
        return v2.ref_encode_row(fmt, values, outliers)
    h = len(values)
    v = [float(x) for x in values]
    out = bytearray(row_bytes(fmt, h, len(outliers)))
    if outliers:
        base = base_row_bytes(fmt, h)
        for k, ch in enumerate(outliers):
            _PACK_F.pack_into(out, base + 4 * k, v[ch])
            v[ch] = 0.0
    if fmt == NVFP4B16E8:
        _ref_encode_nvfp4b16e8(v, out)
        return bytes(out)
    for b in range(h // 32):
        blk = v[32 * b:32 * b + 32]
        s = _scale16(max(map(abs, blk)), E2M1_MAX)
        _PACK_E.pack_into(out, h // 2 + 2 * b, s)
        inv = f32(1.0 / s)
        for i, x in enumerate(blk):
            e = 32 * b + i
            out[e >> 1] |= e2m1_encode(f32(x * inv)) << (4 * (e & 1))
    return bytes(out)


def ref_decode_row(fmt: int, data: bytes, hidden: int, outliers: Sequence[int] = ()) -> list[float]:
    if fmt not in (NVFP4B16E8, NVFP4B32):
        return v2.ref_decode_row(fmt, data, hidden, outliers)
    h = hidden
    out = [0.0] * h
    for e in range(h):
        if fmt == NVFP4B16E8 and e % 16 == 0:
            s = f32(E4M3[data[h // 2 + e // 16]] * 2.0 ** (data[h // 2 + h // 16 + e // 128] - 127))
        elif fmt == NVFP4B32 and e % 32 == 0:
            s = _PACK_E.unpack_from(data, h // 2 + 2 * (e // 32))[0]
        out[e] = f32(e2m1_decode((data[e >> 1] >> (4 * (e & 1))) & 0xF) * s)
    if outliers:
        base = base_row_bytes(fmt, h)
        for k, ch in enumerate(outliers):
            out[ch] = _PACK_F.unpack_from(data, base + 4 * k)[0]
    return out


def ref_scaled_values(values: Sequence[float], x_scale: float, w_scale: float | Sequence[float]) -> list[float]:
    """pack_scaled_bf16's FP32 input: fp32(fp32(v * x_scale) * w_scale[c]) (v are bf16 values)."""
    ws = [w_scale] * len(values) if isinstance(w_scale, (int, float)) else list(w_scale)
    return [f32(f32(v * x_scale) * w) for v, w in zip(values, ws)]


def ref_ring_shard(partials: Sequence[Sequence[float]], wire: int, local: int = FP8B128,
                   outliers: Sequence[int] = (), final_wire: bool = False) -> list[float]:
    """One shard's 3-hop ring reduction exactly as the v3 kernels run it.

    `partials[0..2]` are the hop-order contributions of the three upstream ranks, `partials[3]` the owner's. Each
    rank's local pack is `local` (fp8b128 = v1 MoE epilogue, nvfp4b16e8 / nvfp4b32 = homogeneous epilogue, = `wire`
    for the wo AllReduce). local != wire: hop 0 transcodes. local == wire: hop 0 sends the local bytes as they are.
    `final_wire=True` re-encodes the owner's sum in `wire` (the wo AllReduce's AllGather).
    """
    h = len(partials[0])
    lo_ol = tuple(outliers) if has_sideband(local, len(outliers)) else ()
    packed = [ref_encode_row(local, p, lo_ol) for p in partials]
    locs = [ref_decode_row(local, p, h, lo_ol) for p in packed]
    send = packed[0] if local == wire else ref_encode_row(wire, locs[0], outliers)
    for k in (1, 2):
        send = ref_encode_row(wire, ref_add(locs[k], ref_decode_row(wire, send, h, outliers)), outliers)
    total = ref_add(locs[3], ref_decode_row(wire, send, h, outliers))
    if final_wire:
        total = ref_decode_row(wire, ref_encode_row(wire, total, outliers), h, outliers)
    return total


# ----------------------------------------------------- call-free CUDA arithmetic, proved by exact emulation

def _rn24(x: Fraction) -> Fraction:
    """Exact rational -> nearest FP32 value (ties to even), normal range."""
    if x == 0:
        return Fraction(0)
    sign, x = (-1, -x) if x < 0 else (1, x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    while x >= Fraction(2) ** (e + 1):
        e += 1
    while x < Fraction(2) ** e:
        e -= 1
    y = x / Fraction(2) ** (e - 23)
    q, r = divmod(y.numerator, y.denominator)
    if 2 * r > y.denominator or (2 * r == y.denominator and q & 1):
        q += 1
    return sign * q * Fraction(2) ** (e - 23)


def div_markstein_exact(a: Fraction, d: int) -> Fraction:
    """The CUDA `div_markstein(a, d, fp32(1/d))`: q0 = a*y, r = fma(-d, q0, a), q = fma(r, y, q0)."""
    y = _rn24(Fraction(1, d))
    q0 = _rn24(a * y)
    return _rn24(_rn24(a - d * q0) * y + q0)


def rcp_newton_exact(s: Fraction, y0: Fraction) -> Fraction:
    """The CUDA `rcp_f16val(s)` from a MUFU.RCP start y0: fma(fma(-s, y0, 1), y0, y0)."""
    return _rn24(_rn24(1 - s * y0) * y0 + y0)


def _fp32_within_ulp(x: Fraction) -> list[Fraction]:
    """Every FP32 value within 1 ulp(x) of x (the PTX rcp.approx.f32 error bound)."""
    r = _rn24(x)
    e = r.numerator.bit_length() - r.denominator.bit_length()
    while r >= Fraction(2) ** (e + 1):
        e += 1
    while r < Fraction(2) ** e:
        e -= 1
    up, dn = Fraction(2) ** (e - 23), Fraction(2) ** (e - 23 - (1 if r == Fraction(2) ** e else 0))
    cands = {r + k * up for k in (1, 2)} | {r - k * dn for k in (1, 2)} | {r}
    return sorted(c for c in cands if abs(c - x) <= up)


def check_div_markstein(d: int, mantissas: Sequence[int]) -> list[int]:
    """Mantissas m in [2^23, 2^24) where div_markstein(m / 2^23, d) != RN(m / 2^23 / d). Binade-invariant, so all
    2^23 mantissas cover every normal a. Returns the failures (expected: none)."""
    return [m for m in mantissas if div_markstein_exact(Fraction(m, 1 << 23), d) != _rn24(Fraction(m, d << 23))]


def check_rcp_f16() -> list[int]:
    """FP16 mantissas k (s = k / 1024) where some MUFU start within 1 ulp makes rcp_f16val(s) != RN(1 / s)."""
    bad = []
    for k in range(1024, 2048):
        s = Fraction(k, 1024)
        want = _rn24(1 / s)
        if any(rcp_newton_exact(s, y0) != want for y0 in _fp32_within_ulp(1 / s)):
            bad.append(k)
    return bad


# --------------------------------------------------------------------------------- CUDA library

def library_path() -> Path:
    env = os.environ.get("SPARK_ERGO_PREFILL_COMM_V3_LIB")
    if env:
        return Path(env)
    local = Path(__file__).resolve().parents[1] / "csrc" / "libprefill_comm_v3.so"
    return local if local.exists() else Path("/tmp/libprefill_comm_v3.so")


@lru_cache(maxsize=1)
def _lib():
    import ctypes

    path = library_path()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"prefill comm v3 needs the SM121 build: {path}") from exc
    p, i32, i64, ol = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, v2._Outliers
    lib.pcv3_row_bytes.argtypes = [i32, i32, i32]
    lib.pcv3_row_bytes.restype = i64
    lib.pcv3_rowop.argtypes = [i32, i32, i32, p, i64, p, i64, p, i64, i32, i32, ol, i32, p]
    lib.pcv3_rowop.restype = ctypes.c_char_p
    lib.pcv3_pack_scaled_bf16.argtypes = [i32, p, i64, p, i32, p, i32, p, i64, i32, i32, ol, i32, p]
    lib.pcv3_pack_scaled_bf16.restype = ctypes.c_char_p
    lib.pcv3_final_combine.argtypes = (
        [i32, i32, i32, i32] + [p] * 8 + [i64, i32, i32, i32, i32, ctypes.c_float, ol, i32, p]
    )
    lib.pcv3_final_combine.restype = ctypes.c_char_p
    return lib


def _check(error, what: str) -> None:
    if error is not None:
        raise RuntimeError(f"{what} failed: {error.decode()}")


def _ol(outliers) -> Any:
    return v2._outliers_struct(tuple(outliers))


def rowop(fa: int, fb: int, fo: int, a, a_stride: int, b, b_stride: int, out, out_stride: int,
          rows: int, hidden: int, outliers: tuple[int, ...] = ()) -> None:
    """out[r] = encode_fo(decode_fa(a[r]) (+ decode_fb(b[r]))) for r < rows; strides in bytes."""
    if rows <= 0:
        return
    import torch

    with torch.cuda.device(out.device):
        _check(_lib().pcv3_rowop(
            fa, fb, fo, a.data_ptr(), a_stride, b.data_ptr() if b is not None else None, b_stride,
            out.data_ptr(), out_stride, rows, hidden, _ol(outliers), v2._max_ctas(), v2._stream_ptr(out),
        ), "pcv3_rowop")


def _slot_view(out, fmt: int, hidden: int, slot_idx: int, outliers) -> tuple[Any, int]:
    import torch

    rb = row_bytes(fmt, hidden, len(outliers))
    if int(out.shape[-1]) != rb or out.dtype != torch.uint8:
        raise ValueError(f"out rows must be {rb} uint8 bytes")
    slots = int(out.shape[1]) if out.dim() == 3 else 1
    return (out[:, slot_idx] if out.dim() == 3 else out), slots * rb


def pack_bf16(x, out, fmt: int, slot_idx: int = 0, outliers: tuple[int, ...] = ()) -> None:
    """BF16 `[rows, hidden]` -> slot `slot_idx` of `out` `[rows, slots, rb]` (or `[rows, rb]`)."""
    import torch

    rows, hidden = x.shape
    dst, stride = _slot_view(out, fmt, hidden, slot_idx, outliers)
    rowop(BF16, NONE, fmt, x.to(torch.bfloat16).contiguous(), 2 * hidden, None, 0, dst, stride, rows, hidden, outliers)


def pack_scaled_bf16(x, x_scale, w_scale, out, fmt: int, slot_idx: int = 0, outliers: tuple[int, ...] = ()) -> None:
    """`out` slot = fmt(x[r, c] * x_scale[r] * w_scale[c]) in one pass (cuBLASLt scale-1 FP8 GEMM -> wire).

    x: BF16 `[rows, hidden]` (row stride 16-byte aligned); x_scale: FP32 `[rows]` or `[1]`; w_scale: FP32 `[hidden]`
    or `[1]`. fmt: fp8b128h (wo AllReduce); fp8b128, nvfp4b16e8 or nvfp4b32 (shared_down -> MoE pack slot 0).
    """
    import torch

    rows, hidden = x.shape
    if x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("x must be bfloat16 with unit column stride")
    xs = x_scale.reshape(-1).to(torch.float32).contiguous()
    ws = w_scale.reshape(-1).to(torch.float32).contiguous()
    if xs.numel() not in (1, rows) or ws.numel() not in (1, hidden):
        raise ValueError("x_scale must hold 1 or rows values, w_scale 1 or hidden values")
    dst, stride = _slot_view(out, fmt, hidden, slot_idx, outliers)
    if rows <= 0:
        return
    with torch.cuda.device(dst.device):
        _check(_lib().pcv3_pack_scaled_bf16(
            fmt, x.data_ptr(), 2 * int(x.stride(0)), xs.data_ptr(), int(xs.numel() > 1), ws.data_ptr(),
            int(ws.numel() > 1), dst.data_ptr(), stride, rows, hidden, _ol(outliers), v2._max_ctas(),
            v2._stream_ptr(dst),
        ), "pcv3_pack_scaled_bf16")


def ring_add(out, a, b, hidden: int, fmt_out: int, fmt_a: int | None = None, fmt_b: int | None = None,
             outliers: tuple[int, ...] = ()) -> None:
    """out = fmt_out(dec(a) + dec(b)) row by row (b None: transcode). `out is a` adds in place (same format)."""
    fmt_a = fmt_out if fmt_a is None else fmt_a
    fmt_b = fmt_out if fmt_b is None else fmt_b
    n = len(outliers)
    rb_a, rb_b, rb_o = row_bytes(fmt_a, hidden, n), row_bytes(fmt_b, hidden, n), row_bytes(fmt_out, hidden, n)
    rows = v2._rows_of(a, rb_a)
    if v2._rows_of(out, rb_o) != rows:
        raise ValueError("out and a must hold the same number of rows")
    if b is not None and v2._rows_of(b, rb_b) != rows:
        raise ValueError("b and a must hold the same number of rows")
    if out.data_ptr() == a.data_ptr() and fmt_a != fmt_out:
        raise ValueError("in-place add needs fmt_a == fmt_out")
    rowop(fmt_a, fmt_b if b is not None else NONE, fmt_out, a, rb_a, b, rb_b, out, rb_o, rows, hidden, outliers)


def unpack_bf16(out, a, hidden: int, fmt_a: int, b=None, fmt_b: int | None = None,
                outliers: tuple[int, ...] = ()) -> None:
    """out `[rows, hidden]` bf16 = bf16(dec(a) (+ dec(b)))."""
    rb_a = row_bytes(fmt_a, hidden, len(outliers))
    rows = v2._rows_of(a, rb_a)
    if not out.is_contiguous() or out.numel() != rows * hidden:
        raise ValueError("out must be a contiguous [rows, hidden] bf16 tensor")
    fb = NONE if b is None else (fmt_a if fmt_b is None else fmt_b)
    rb_b = row_bytes(fb, hidden, len(outliers)) if b is not None else 0
    rowop(fmt_a, fb, BF16, a, rb_a, b, rb_b, out, 2 * hidden, rows, hidden, outliers)


class PackedRows(NamedTuple):
    """Gathered wire rows for a consumer that decodes in registers (no BF16 unpack pass).

    `data` is a uint8 `[rows, row_bytes(fmt, hidden, len(outliers))]` view of a persistent workspace. Two buffers
    alternate per layer, so it stays valid until the same entry point runs for two more layers.
    """

    data: Any
    fmt: int
    hidden: int
    outliers: tuple[int, ...]

    def unpack(self, out=None):
        import torch

        if out is None:
            out = torch.empty((int(self.data.shape[0]), self.hidden), dtype=torch.bfloat16, device=self.data.device)
        unpack_bf16(out, self.data, self.hidden, self.fmt, outliers=self.outliers)
        return out


_SCALE_CACHE: dict[tuple, tuple[Any, tuple[Any, bool]]] = {}


def clear_scale_cache() -> None:
    _SCALE_CACHE.clear()


def norm_scale_operand(scale, mode: str | None = None):
    """(tensor, is_bf16): off -> FP32; exact -> BF16 when bit-exact (v2's =1); force -> BF16 always.

    Cached per source tensor, so a layer's [experts, hidden] and [hidden] scales are cast once, not per call. The
    entry holds the source tensor, so its address cannot be reused by another tensor while cached.
    """
    import torch

    mode = scale_bf16_mode() if mode is None else mode
    key = (scale.data_ptr(), scale.numel(), str(scale.dtype), mode)
    entry = _SCALE_CACHE.get(key)
    if entry is None:
        fp32 = scale.to(torch.float32).contiguous()
        cand = fp32.to(torch.bfloat16) if mode != "off" else None
        exact = cand is not None and torch.equal(cand.float(), fp32)
        entry = _SCALE_CACHE[key] = (scale, (cand, True) if mode == "force" or exact else (fp32, False))
    return entry[1]


def norm_scale_pair(expert_scale, shared_scale, mode: str | None = None):
    """(expert, shared, is_bf16) with one dtype for both (one kernel reads both)."""
    import torch

    es, e_bf = norm_scale_operand(expert_scale, mode)
    ss, s_bf = norm_scale_operand(shared_scale, mode)
    if e_bf != s_bf:
        return expert_scale.to(torch.float32).contiguous(), shared_scale.to(torch.float32).contiguous(), False
    return es, ss, e_bf


def final_rmsnorm_combine_v3(
    out_bf16, a_pack, b_pack, expert_scale, shared_scale, topk_ids, topk_weights, valid_rows: int, eps: float,
    hidden: int, fmt_a: int = FP8B128, fmt_b: int = FP8B128, out_pack=None, fmt_out: int = NONE,
    outliers: tuple[int, ...] = (), scale_bf16: bool = False,
) -> None:
    """v2's combine; fmt_a fp8b128 with any wire, or nvfp4b16e8 / nvfp4b32 with the same wire. Shapes as v2."""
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
    dev = out_bf16 if out_bf16 is not None else out_pack
    with torch.cuda.device(dev.device):
        _check(_lib().pcv3_final_combine(
            fmt_a, fmt_b, fmt_out if out_pack is not None else NONE, int(bool(scale_bf16)),
            a_pack.data_ptr(), b_pack.data_ptr(), expert_scale.data_ptr(), shared_scale.data_ptr(),
            topk_ids.data_ptr(), topk_weights.data_ptr(),
            out_bf16.data_ptr() if out_bf16 is not None else None,
            out_pack.data_ptr() if out_pack is not None else None,
            int(out_pack.shape[1]) if out_pack is not None else 0,
            rows, valid_rows, top_k, hidden, float(eps), _ol(outliers), v2._max_ctas(), v2._stream_ptr(dev),
        ), "pcv3_final_combine")


# ------------------------------------------------------------------------------------- ring paths

def _gp():
    from spark_ergo.vllm_plugin import grouped_prefill

    return grouped_prefill


_PARITY = {"moe": 0, "wo": 0}


def _flip(name: str) -> int:
    _PARITY[name] ^= 1
    return _PARITY[name]


def _ring_fused_hops_v3(
    pack_buf, hidden: int, expert_scale, shared_scale, scale_bf16: bool, ids, weights, valid_n: int, eps: float,
    out_bf16, out_pack, fmt_ag: int, recv_cw, recv_ccw, stage_cw, stage_ccw, group, rank: int,
    n_sub: int | None, comm_stream, add_stream, wire: int, local: int, outliers: tuple[int, ...],
) -> None:
    """v2's `_ring_fused_hops_v2` with the pack-buffer format `local` as a parameter.

    local == wire: v1's pattern (send pack rows, in-place adds, no stage buffers). local != wire: hop 0 transcodes
    the outgoing rows into `stage_*`, each add writes `stage_* = wire(local + wire_recv)`, the next hop sends
    `stage_*`. The last hop fuses local + wire recv into the RMSNorm combine. A sub-chunk's add starts only after its
    batch (send + recv) completes, so rewriting the stage rows it just sent is safe.
    """
    import torch
    import torch.distributed as dist

    c_half = pack_buf.shape[1] // 2
    n_sub = ring_subchunks(c_half) if n_sub is None else max(1, min(int(n_sub), c_half))
    bounds = [c_half * j // n_sub for j in range(n_sub + 1)]
    staged = wire != local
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
                    ring_add(stage_cw[lo:hi], pack_buf[cw_send, lo:hi], None, hidden, wire, local, outliers=outliers)
                    ring_add(stage_ccw[lo:hi], pack_buf[ccw_send, c_half + lo:c_half + hi], None, hidden, wire,
                             local, outliers=outliers)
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
                        lrows = pack_buf[dst, base + lo:base + hi]
                        ring_add(stage[lo:hi] if staged else lrows, lrows, recv[lo:hi], hidden, wire, local,
                                 outliers=outliers)
                    add_done[j].record(add_stream)
                else:
                    for base, recv in ((0, recv_cw), (c_half, recv_ccw)):
                        r0, r1 = base + lo, base + hi
                        final_rmsnorm_combine_v3(
                            out_bf16[r0:r1] if out_bf16 is not None else None,
                            pack_buf[rank, r0:r1], recv[lo:hi], expert_scale, shared_scale,
                            ids[r0:], weights[r0:], max(0, min(r1, valid_n) - r0), eps, hidden,
                            local, wire, out_pack[r0:r1] if out_pack is not None else None, fmt_ag,
                            outliers, scale_bf16,
                        )


def grouped_prefill_fp8_tp4_pipelined_v3(
    x, shared_fn, route_fn, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
    expert_norm_scale, shared_norm_scale, eps: float, micro_chunk: int | None = None,
    group=None, rank: int | None = None, world_size: int | None = None, x_chunks_fn=None,
    defer_tail_wait: bool = False, wire: int | None = None, fmt_ag: int | None = None,
    outliers: tuple[int, ...] | None = None, local: int | None = None, moe_pack_fn=None,
    return_packed: bool | None = None,
):
    """Drop-in for `grouped_prefill_fp8_tp4_pipelined_v2` (same signature and stream/event contract) plus:

    local         pack-buffer format (`SPARK_ERGO_MOE_LOCAL_PACK`): fp8b128 (v1 epilogue), nvfp4b16e8, nvfp4b32.
    moe_pack_fn   `fn(x_mc, topk_ids, pack, fmt, outliers)` writing slots 1..top_k of `pack` `[t_pad, top_k + 1, rb]`
                  in `fmt` (grouped_prefill_fp8_v3's nvfp4b16e8 epilogue). Without it, a 4-bit local runs the v1
                  epilogue into a scratch buffer and transcodes once per micro-chunk (correct, not the zero-transcode
                  speedup).
    shared_fn     may return `(bf16, x_scale, w_scale)` (cuBLASLt scale-1 FP8 GEMM): slot 0 is then packed with the
                  scales fused (`pack_scaled_bf16`).
    return_packed (`SPARK_ERGO_ZERO_UNPACK_AG`) needs an FP8 AllGather wire: returns `PackedRows` over all tokens
                  instead of BF16, with no unpack kernel.
    """
    import torch
    import torch.distributed as dist

    gp = _gp()
    group, rank = gp._tp_ring(group, rank, world_size)
    num_tokens, hidden = x.shape
    device = x.device
    wire = (wire_from_env("SPARK_ERGO_MOE_RING_WIRE") or FP8B128) if wire is None else wire
    local = (wire_from_env("SPARK_ERGO_MOE_LOCAL_PACK") or FP8B128) if local is None else local
    if local not in LOCAL_PACKS:
        raise ValueError("MoE local pack must be fp8b128, nvfp4b16e8 or nvfp4b32")
    if local != FP8B128 and wire != local:
        raise ValueError("a 4-bit local pack runs with the same ring wire only (homogeneous, in place)")
    fmt_ag = wire_from_env("SPARK_ERGO_MOE_AG_WIRE") if fmt_ag is None else (None if fmt_ag == NONE else fmt_ag)
    if fmt_ag not in (None, FP8B128, FP8B128H):
        raise ValueError("MoE AllGather wire must be bf16, fp8b128 or fp8b128h")
    packed_out = zero_unpack_from_env() if return_packed is None else bool(return_packed)
    if packed_out and fmt_ag is None:
        raise ValueError("return_packed needs an FP8 MoE AllGather wire (SPARK_ERGO_MOE_AG_WIRE)")
    outliers = outliers_from_env(hidden) if outliers is None else validate_outliers(outliers, hidden)
    lo_ol = outliers if has_sideband(local, len(outliers)) else ()
    t_all = gp._round_up(num_tokens, 8)
    out = None if packed_out else torch.empty((t_all, hidden), dtype=torch.bfloat16, device=device)
    rb_ag = row_bytes(fmt_ag, hidden, len(outliers)) if fmt_ag is not None else 0
    ag_all = (gp._workspace(f"ring_v3_ag_all_{_flip('moe')}", (t_all, rb_ag), torch.uint8, device)
              if packed_out else None)

    def result(done):
        res = PackedRows(ag_all[:num_tokens], fmt_ag, hidden, outliers) if packed_out else out[:num_tokens]
        return (res, done) if defer_tail_wait else res

    if num_tokens == 0:
        return result([])
    plan = gp._micro_chunk_plan(num_tokens, micro_chunk, rank)
    max_slots = int(os.environ.get("SPARK_ERGO_PREFILL_PACK_SLOTS", "2") or 2)
    n_slots = min(max(2, max_slots), len(plan))
    slot_rows = max(p[2] for p in plan)
    chunk_max = slot_rows // 4
    rb_local = row_bytes(local, hidden, len(lo_ol))
    rb_wire = row_bytes(wire, hidden, len(outliers))
    expert_scale, shared_scale, scale_bf16 = norm_scale_pair(expert_norm_scale, shared_norm_scale)

    main = torch.cuda.current_stream(device)
    comm_stream = gp.get_ring_comm_stream(device)
    add_stream = gp._stream("ring_add_v2", device,
                            priority=int(os.environ.get("SPARK_ERGO_RING_V2_ADD_PRIORITY", "-1")))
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
            packs = ws("ring_v3_pack_buf", (n_slots, slot_rows, top_k + 1, rb_local), torch.uint8, device)
            combined = (ws("ring_combined", (n_slots, chunk_max, hidden), torch.bfloat16, device)
                        if fmt_ag is None else None)
            ids_ws = [ws(f"ring_ids_{s}", (chunk_max, top_k), torch.int32, device) for s in range(n_slots)]
            weights_ws = [ws(f"ring_weights_{s}", (chunk_max, top_k), torch.float32, device) for s in range(n_slots)]
            recv_shape = (chunk_max // 2, top_k + 1, rb_wire)
            recv_cw = ws("ring_v3_recv_cw", recv_shape, torch.uint8, device)
            recv_ccw = ws("ring_v3_recv_ccw", recv_shape, torch.uint8, device)
            staged = wire != local
            stage_cw = ws("ring_v3_stage_cw", recv_shape, torch.uint8, device) if staged else None
            stage_ccw = ws("ring_v3_stage_ccw", recv_shape, torch.uint8, device) if staged else None
            if fmt_ag is not None:
                ag_local = ws("ring_v3_ag_local", (n_slots, chunk_max, rb_ag), torch.uint8, device)
                ag_full = (None if packed_out else
                           ws("ring_v3_ag_full", (n_slots, slot_rows, rb_ag), torch.uint8, device))
            scratch = (ws("ring_v3_v1_scratch", (slot_rows, top_k + 1, gp.fp8_b128_row_bytes(hidden)), torch.uint8,
                          device) if local != FP8B128 and moe_pack_fn is None else None)
        if idx >= n_slots:
            main.wait_event(comm_done[idx - n_slots])

        rows = hi - lo
        pack = packs[slot, :t_pad]
        if t_pad != rows:
            pack[rows:].zero_()  # all-zero bytes decode to 0 in every format
        if local == FP8B128:
            gp.grouped_prefill_fp8_tp4_pack(x_mc, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1,
                                            up_inv_scale_sq, pack)
        elif moe_pack_fn is not None:
            moe_pack_fn(x_mc, topk_ids, pack, local, lo_ol)
        else:
            # ponytail: one transcode pass per micro-chunk; pass moe_pack_fn (the 4-bit epilogue) for zero transcode.
            gp.grouped_prefill_fp8_tp4_pack(x_mc, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1,
                                            up_inv_scale_sq, scratch[:t_pad])
            ring_add(pack[:rows], scratch[:rows], None, hidden, local, FP8B128, outliers=lo_ol)
        if isinstance(shared_partial, tuple):  # after the MoE pack: the transcode fallback rewrites slot 0
            pack_scaled_bf16(*shared_partial, pack, local, slot_idx=0, outliers=lo_ol)
        else:
            pack_bf16(shared_partial, pack, local, slot_idx=0, outliers=lo_ol)
        del shared_partial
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
        _ring_fused_hops_v3(
            pack.view(4, chunk, top_k + 1, rb_local), hidden, expert_scale, shared_scale, scale_bf16, ids, weights,
            valid_n, eps,
            combined[slot, :chunk] if fmt_ag is None else None,
            ag_local[slot, :chunk] if fmt_ag is not None else None, fmt_ag if fmt_ag is not None else NONE,
            recv_cw[:h], recv_ccw[:h], stage_cw[:h] if stage_cw is not None else None,
            stage_ccw[:h] if stage_ccw is not None else None, group, rank, None, comm_stream, add_stream,
            wire, local, outliers,
        )
        comm_stream.wait_stream(add_stream)
        with torch.cuda.stream(comm_stream):
            if fmt_ag is None:
                dist.all_gather_into_tensor(out[lo:lo + t_pad], combined[slot, :chunk], group=group)
            elif packed_out:
                dist.all_gather_into_tensor(ag_all[lo:lo + t_pad], ag_local[slot, :chunk], group=group)
            else:
                dist.all_gather_into_tensor(ag_full[slot, :t_pad], ag_local[slot, :chunk], group=group)
                unpack_bf16(out[lo:lo + t_pad], ag_full[slot, :t_pad], hidden, fmt_ag, outliers=outliers)
        comm_done[idx].record(comm_stream)
    if not defer_tail_wait:
        main.wait_stream(comm_stream)
        main.wait_stream(add_stream)
    return result(comm_done)


def tp4_allreduce_rows_async_v3(ws, lo: int, hi: int, group=None, rank: int | None = None,
                                world_size: int | None = None, wire: int | None = None,
                                outliers: tuple[int, ...] | None = None, return_packed: bool | None = None,
                                x_scale=None, w_scale=None):
    """Drop-in for `tp4_allreduce_rows_async_v2` (same args and returned comm-stream event) plus:

    x_scale, w_scale  `ws[lo:hi]` holds an unscaled cuBLASLt FP8 GEMM output: the pack multiplies by
                      x_scale `[hi - lo]` (or `[1]`) and w_scale `[hidden]` (or `[1]`) in registers.
    return_packed     (`SPARK_ERGO_ZERO_UNPACK_AG`): skip the unpack; return `(event, PackedRows)` whose rows are
                      `ws` rows lo:hi in `wire`. `ws[lo:hi]` is then left unreduced.
    """
    import torch
    import torch.distributed as dist

    gp = _gp()
    hidden = int(ws.shape[1])
    wire = wire_from_env("SPARK_ERGO_WO_AR_WIRE") if wire is None else wire
    packed_out = zero_unpack_from_env() if return_packed is None else bool(return_packed)
    scaled = x_scale is not None or w_scale is not None
    if scaled and (x_scale is None or w_scale is None):
        raise ValueError("x_scale and w_scale go together")
    if wire is None or ws.dtype != torch.bfloat16 or tuple(ws.stride()) != (hidden, 1) or hidden % 1024:
        if packed_out or scaled:
            raise ValueError("return_packed / x_scale need a packed wo AllReduce wire (SPARK_ERGO_WO_AR_WIRE)")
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
    parity = _flip("wo") if lo == 0 else _PARITY["wo"]  # one buffer per layer: chunks of a layer start at row 0
    packed = None
    with torch.cuda.stream(comm):  # allocated on comm: a regrow frees only comm-ordered memory
        if packed_out:
            ag_all = gp._workspace(f"wo_ar_v3_ag_all_{parity}", (gp._round_up(int(ws.shape[0]), 8) + 8, rb),
                                   torch.uint8, device)
            packed = PackedRows(ag_all[lo:hi], wire, hidden, outliers)
        if rows > 0:
            pack = gp._workspace("wo_ar_v3_pack", (t_pad, rb), torch.uint8, device)
            recv_cw = gp._workspace("wo_ar_v3_recv_cw", (c_half, rb), torch.uint8, device)
            recv_ccw = gp._workspace("wo_ar_v3_recv_ccw", (c_half, rb), torch.uint8, device)
            local = gp._workspace("wo_ar_v3_local", (chunk, rb), torch.uint8, device)
            gathered = (ag_all[lo:lo + t_pad] if packed_out else
                        gp._workspace("wo_ar_v3_gathered", (t_pad, rb), torch.uint8, device))
            if scaled:
                pack_scaled_bf16(ws[lo:hi], x_scale, w_scale, pack[:rows], wire, outliers=outliers)
            else:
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
            if not packed_out:
                unpack_bf16(ws[lo:hi], gathered[:rows], hidden, wire, outliers=outliers)
    done = torch.cuda.Event()
    done.record(comm)
    return (done, packed) if packed_out else done


def tp4_allreduce_chunks_async_v3(layer, x, bounds, group=None, rank: int | None = None,
                                  world_size: int | None = None):
    """`tp4_allreduce_chunks_async_v2` with the v3 rows AllReduce. With SPARK_ERGO_ZERO_UNPACK_AG=1 each `done`
    entry is `(event, PackedRows)`."""
    import torch

    gp = _gp()
    torch.cuda.current_stream(x.device).wait_stream(gp.get_ring_comm_stream(x.device))
    out, done = None, []
    for lo, hi in bounds:
        out = gp.linear_apply_into(layer, x[lo:hi], bounds[-1][1], lo, out)
        done.append(tp4_allreduce_rows_async_v3(out, lo, hi, group, rank, world_size))
    return out, done


# ------------------------------------------------------------------------------- ring schedule math

def ring_schedule(t_pad: int, top_k: int, rb_wire: int, n_sub: int, staged: bool, wo_hops: int = 3) -> dict:
    """Per micro-chunk launch counts and message sizes of the MoE ring at `n_sub` sub-chunks (for the n_sub sweep).

    t_pad rows -> 4 shards of t_pad / 4 -> two directions of c_half rows -> n_sub sub-chunks per hop.
    """
    c_half = t_pad // 8
    n = max(1, min(n_sub, c_half))
    sub_rows = -(-c_half // n)
    return {
        "n_sub": n, "c_half_rows": c_half, "sub_rows": sub_rows,
        "sub_mb_per_direction": round(sub_rows * (top_k + 1) * rb_wire / 1e6, 3),
        "sendrecv_per_mc": 3 * n + wo_hops, "adds_per_mc": 2 * 2 * n, "combines_per_mc": 2 * n,
        "transcodes_per_mc": 2 * n if staged else 0,
    }
