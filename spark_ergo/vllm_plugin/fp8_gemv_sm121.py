"""SM121 small-M FP8 E4M3 x BF16 GEMV (W8A16) for the per-channel FP8 dense layers.

Reads the `[K, N]` column-major FP8 weight of `ErgoFp8PerTokenLinearMethod` in place
(as `[N, K]` row-major) and takes BF16 activations directly, so decode skips the
per-token activation quantization launch.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

MAX_M = 16


@lru_cache(maxsize=8)
def _load(symbol: str = "spark_ergo_fp8_gemv_sm121"):
    path = Path(__file__).resolve().parents[1] / "csrc" / "libfp8_gemv_sm121.so"
    try:
        run = getattr(ctypes.CDLL(str(path)), symbol)
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"SM121 FP8 GEMV symbol {symbol} needs the offline build at {path}") from exc
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    run.argtypes = [ptr] * 5 + [i32] * 3 + [ptr]  # x, w, scale, bias, out, M, N, K, stream.
    run.restype = ctypes.c_char_p
    return run


def supports(x_2d, w_t, w_scale, bias=None, max_m: int = MAX_M) -> bool:
    """Whether `fp8_gemv_sm121` handles these operands (else use the W8A8 GEMM)."""
    import torch

    m, k = x_2d.shape
    n = w_t.shape[1]
    return (
        1 <= m <= min(max_m, MAX_M)
        and k % 16 == 0
        and x_2d.dtype == torch.bfloat16
        and x_2d.is_cuda
        and x_2d.is_contiguous()
        and w_t.dtype == torch.float8_e4m3fn
        and w_t.shape[0] == k
        and w_t.stride() == (1, k)
        and w_t.device == x_2d.device
        and w_scale.dtype == torch.float32
        and w_scale.numel() == n
        and w_scale.is_contiguous()
        and w_scale.device == x_2d.device
        and (
            bias is None
            or (bias.dtype == torch.bfloat16 and bias.numel() == n
                and bias.is_contiguous() and bias.device == x_2d.device)
        )
    )


def fp8_gemv_sm121(x_2d, w_t, w_scale, bias=None, out=None, out_dtype=None):
    """Return `out_dtype(x_2d @ (w_t * w_scale) + bias)` as `[M, N]`, written into `out` when given.

    `x_2d` is contiguous BF16 `[M, K]` with `1 <= M <= 16` and `K % 16 == 0`; `w_t` is the
    column-major FP8 E4M3 `[K, N]` weight; `w_scale` holds `N` FP32 per-channel scales; `bias`
    is optional BF16 `[N]`. `out_dtype` may be `bfloat16` (default), `float16`, or `float32`.
    """
    import torch

    if not supports(x_2d, w_t, w_scale, bias):
        raise ValueError("SM121 FP8 GEMV operands not supported (see fp8_gemv_sm121.supports)")
    m, k = x_2d.shape
    n = w_t.shape[1]
    target_dtype = out.dtype if out is not None else (out_dtype or torch.bfloat16)
    symbol_map = {
        torch.bfloat16: "spark_ergo_fp8_gemv_sm121",
        torch.float16: "spark_ergo_fp8_gemv_sm121_fp16",
        torch.float32: "spark_ergo_fp8_gemv_sm121_fp32",
    }
    symbol = symbol_map.get(target_dtype)
    if symbol is None:
        raise ValueError(f"SM121 FP8 GEMV unsupported out_dtype={target_dtype!r}")
    if out is None:
        out = x_2d.new_empty((m, n), dtype=target_dtype)
    elif (out.shape != (m, n) or out.dtype != target_dtype
          or not out.is_contiguous() or out.device != x_2d.device):
        raise ValueError(f"out must be contiguous {target_dtype} [M, N] on the input device")
    run = _load(symbol)
    with torch.cuda.device(x_2d.device):
        if x_2d.data_ptr() % 16:
            x_2d = x_2d.clone()
        error = run(
            x_2d.data_ptr(), w_t.data_ptr(), w_scale.data_ptr(),
            bias.data_ptr() if bias is not None else None, out.data_ptr(),
            m, n, k, torch.cuda.current_stream(x_2d.device).cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 FP8 GEMV launch failed: {error.decode()}")
    return out


def supports_int8(x_2d, w_t, w_scale, bias=None) -> bool:
    """Whether `int8_gemv_sm121` handles these operands (1 <= M <= 16)."""
    import torch

    m, k = x_2d.shape
    n = w_t.shape[1]
    return (
        1 <= m <= MAX_M
        and k % 16 == 0
        and x_2d.dtype == torch.bfloat16
        and x_2d.is_cuda
        and x_2d.is_contiguous()
        and w_t.dtype == torch.int8
        and w_t.shape[0] == k
        and w_t.stride() == (1, k)
        and w_t.device == x_2d.device
        and w_scale.dtype == torch.float32
        and w_scale.numel() == n
        and w_scale.is_contiguous()
        and w_scale.device == x_2d.device
        and (
            bias is None
            or (bias.dtype == torch.bfloat16 and bias.numel() == n
                and bias.is_contiguous() and bias.device == x_2d.device)
        )
    )


def int8_gemv_sm121(x_2d, w_t, w_scale, bias=None, out=None, out_dtype=None):
    """Return `out_dtype(x_2d @ (int8(w_t) * w_scale) + bias)` as `[M, N]` (W8A16 INT8)."""
    import torch

    if not supports_int8(x_2d, w_t, w_scale, bias):
        raise ValueError("SM121 INT8 GEMV operands not supported")
    m, k = x_2d.shape
    n = w_t.shape[1]
    target_dtype = out.dtype if out is not None else (out_dtype or torch.bfloat16)
    symbol_map = {
        torch.bfloat16: "spark_ergo_int8_gemv_sm121",
        torch.float16: "spark_ergo_int8_gemv_sm121_fp16",
        torch.float32: "spark_ergo_int8_gemv_sm121_fp32",
    }
    symbol = symbol_map.get(target_dtype)
    if symbol is None:
        raise ValueError(f"SM121 INT8 GEMV unsupported out_dtype={target_dtype!r}")
    if out is None:
        out = x_2d.new_empty((m, n), dtype=target_dtype)
    elif (out.shape != (m, n) or out.dtype != target_dtype
          or not out.is_contiguous() or out.device != x_2d.device):
        raise ValueError(f"out must be contiguous {target_dtype} [M, N] on the input device")
    run = _load(symbol)
    with torch.cuda.device(x_2d.device):
        if x_2d.data_ptr() % 16:
            x_2d = x_2d.clone()
        error = run(
            x_2d.data_ptr(), w_t.data_ptr(), w_scale.data_ptr(),
            bias.data_ptr() if bias is not None else None, out.data_ptr(),
            m, n, k, torch.cuda.current_stream(x_2d.device).cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 INT8 GEMV launch failed: {error.decode()}")
    return out
