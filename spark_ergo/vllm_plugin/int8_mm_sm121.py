"""SM121 single-pass INT8 W8A16 tensor-core GEMM for the shared INT8 LM head at M > 16.

`int8_gemv_sm121` streams the 512 MiB `[N, K]` INT8 weight once per 16 rows of x; this
kernel streams it once for up to 64 rows. Larger M (e.g. `echo=True` prompt logprobs) runs
in 64-row slices.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

MAX_M = 64  # Rows per kernel launch.


@lru_cache(maxsize=4)
def _load(symbol: str):
    path = Path(__file__).resolve().parents[1] / "csrc" / "libint8_mm_sm121.so"
    try:
        run = getattr(ctypes.CDLL(str(path)), symbol)
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"SM121 INT8 MM symbol {symbol} needs the offline build at {path}") from exc
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    run.argtypes = [ptr] * 5 + [i32] * 3 + [ptr]  # x, w, scale, bias, out, M, N, K, stream.
    run.restype = ctypes.c_char_p
    return run


def supports(x_2d, w_t, w_scale, bias=None) -> bool:
    """Whether `int8_mm_sm121` handles these operands (any M >= 1, K % 64 == 0)."""
    import torch

    m, k = x_2d.shape
    n = w_t.shape[1]
    return (
        m >= 1
        and k >= 64
        and k % 64 == 0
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


def int8_mm_sm121(x_2d, w_t, w_scale, bias=None, out=None, out_dtype=None):
    """Return `out_dtype(x_2d @ (int8(w_t) * w_scale) + bias)` as `[M, N]`, into `out` when given.

    `x_2d` is contiguous BF16 `[M, K]` with `K % 64 == 0`; `w_t` is the column-major INT8
    `[K, N]` weight; `w_scale` holds `N` FP32 per-channel scales; `bias` is optional BF16
    `[N]`. `out_dtype` may be `bfloat16` (default), `float16`, or `float32`.
    """
    import torch

    if not supports(x_2d, w_t, w_scale, bias):
        raise ValueError("SM121 INT8 MM operands not supported (see int8_mm_sm121.supports)")
    m, k = x_2d.shape
    n = w_t.shape[1]
    target_dtype = out.dtype if out is not None else (out_dtype or torch.bfloat16)
    symbol = {
        torch.bfloat16: "spark_ergo_int8_mm_sm121_bf16",
        torch.float16: "spark_ergo_int8_mm_sm121_fp16",
        torch.float32: "spark_ergo_int8_mm_sm121_fp32",
    }.get(target_dtype)
    if symbol is None:
        raise ValueError(f"SM121 INT8 MM unsupported out_dtype={target_dtype!r}")
    if out is None:
        out = x_2d.new_empty((m, n), dtype=target_dtype)
    elif out.shape != (m, n) or not out.is_contiguous() or out.device != x_2d.device:
        raise ValueError(f"out must be contiguous {target_dtype} [M, N] on the input device")
    run = _load(symbol)
    with torch.cuda.device(x_2d.device):
        if x_2d.data_ptr() % 16:
            x_2d = x_2d.clone()
        stream = torch.cuda.current_stream(x_2d.device).cuda_stream
        x_row, out_row = k * x_2d.element_size(), n * out.element_size()
        for i in range(0, m, MAX_M):
            rows = min(MAX_M, m - i)
            error = run(
                x_2d.data_ptr() + i * x_row, w_t.data_ptr(), w_scale.data_ptr(),
                bias.data_ptr() if bias is not None else None, out.data_ptr() + i * out_row,
                rows, n, k, stream,
            )
            if error is not None:
                raise RuntimeError(f"SM121 INT8 MM launch failed: {error.decode()}")
    return out
