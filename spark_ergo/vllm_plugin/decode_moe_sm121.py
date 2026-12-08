"""SM121 FP16-MMA EXL3 ReLU² decode with direct per-route scatter."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path
from threading import local

MAX_DECODE_MOE_ROWS = 64
MAX_ROWS = MAX_DECODE_MOE_ROWS
MAX_TOP_K = 8
_WORKSPACES = local()


@lru_cache(maxsize=2)
def _load_decode_moe_sm121(use_v4):
    path = Path(__file__).resolve().parents[1] / "csrc" / "libdecode_moe_sm121.so"
    try:
        library = ctypes.CDLL(str(path))
        run = library.spark_ergo_decode_moe_sm121_v4 if use_v4 else library.spark_ergo_decode_moe_sm121_v3
        worklist_words = library.spark_ergo_decode_moe_sm121_worklist_words
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"SM121 EXL3 decode needs the current offline build at {path}") from exc
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    run.argtypes = (
        [ptr] * 2 + [i32] * 5  # Input, IDs, rows, top-k, experts, hidden, inter.
        + [ptr] * 8  # Up and down projection tables, four each.
        + [ptr] * 6  # Inverse scale, worklist, rotated input, activation, output, shared partial.
        + [i32] * 6 + [ptr]  # Offset, three scalar types, int64 IDs, mul1, stream.
    )
    run.restype = ctypes.c_char_p
    worklist_words.argtypes = []
    worklist_words.restype = i32
    return run, worklist_words()


def _workspace(x, slots, inter_size, stream, worklist_words):
    import torch

    hidden = x.shape[1]
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        cache = getattr(_WORKSPACES, "buffers", None)
        if cache is None:
            cache = _WORKSPACES.buffers = {}
        key = (x.device, stream.cuda_stream, slots, hidden, inter_size)
        if key in cache:
            return cache[key]

    # Graph captures own their scratch through the graph allocator. Eager calls
    # on the same stream reuse buffers across layers.
    buffers = (
        torch.empty(worklist_words, dtype=torch.int32, device=x.device),
        x.new_empty((slots, hidden), dtype=torch.half),
        x.new_empty((slots, inter_size), dtype=torch.half),
    )
    if not capturing:
        cache[key] = buffers
    return buffers


def decode_moe_sm121_into(
    x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
    out_routes, slot_offset=0, shared_partial=None,
) -> None:
    """Write local EXL3 partials to contiguous ``out_routes[T, top_k + slot_offset, H]``.

    ``mul1=False`` selects MCG. Pointer tables are CUDA int64 vectors in
    ``(trellis, suh, svh)`` order. Keep the pointed-to storage alive through
    kernel execution and graph replay. Bit tables are CUDA int32 vectors with
    widths encoded as 4, 6, or 8 (twice the bit count). Pass the safe up SVH
    pointer table when providing the optional float32 inverse-square scale.
    Negative and out-of-range expert IDs write zero. With ``slot_offset=1``,
    ``shared_partial=None`` leaves the first slot for the caller. A supplied
    ``shared_partial`` must be contiguous ``[T, H]`` on the input device and
    aligned to four elements. The kernel copies it into the first slot and
    converts to the output dtype if needed.

    Set ``SPARK_ERGO_DECODE_MOE_V4=0`` to select the legacy launcher. CUDA
    graphs replay the launcher selected at capture time.
    """
    import torch

    if x.ndim != 2 or not x.is_cuda:
        raise ValueError("SM121 decode expects a CUDA input [T, hidden]")
    rows, hidden = x.shape
    if not 1 <= rows <= MAX_DECODE_MOE_ROWS or any(
        width <= 0 or width % 128 or width // 128 > 65535 for width in (hidden, inter_size)
    ):
        raise ValueError(f"SM121 decode requires T in [1, {MAX_DECODE_MOE_ROWS}] and hidden/inter multiples of 128")
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != rows
            or not 1 <= topk_ids.shape[1] <= MAX_TOP_K
            or topk_ids.dtype not in (torch.int32, torch.int64) or topk_ids.device != x.device):
        raise ValueError("topk_ids must have shape [T, top_k] with 1 <= top_k <= 8 and CUDA int32/int64 dtype")
    top_k = topk_ids.shape[1]
    if slot_offset not in (0, 1) or out_routes.shape != (rows, top_k + slot_offset, hidden):
        raise ValueError("out_routes must have shape [T, top_k + slot_offset, hidden] and slot_offset 0 or 1")
    if out_routes.device != x.device or not out_routes.is_contiguous():
        raise ValueError("out_routes must be contiguous and on the input device")
    scalar_types = {torch.half: 0, torch.bfloat16: 1, torch.float32: 2}
    if x.dtype not in scalar_types or out_routes.dtype not in scalar_types:
        raise ValueError("SM121 decode supports FP16, BF16, and FP32 input and output")
    if out_routes.data_ptr() % (4 * out_routes.element_size()):
        raise ValueError("out_routes must be aligned to four elements")
    shared_ptr, shared_type = None, 0
    if shared_partial is not None:
        if (slot_offset != 1 or shared_partial.shape != x.shape or shared_partial.device != x.device
                or shared_partial.dtype not in scalar_types or not shared_partial.is_contiguous()
                or shared_partial.data_ptr() % (4 * shared_partial.element_size())):
            raise ValueError("shared_partial must be contiguous, four-element aligned [T, hidden] on the input device "
                             "with FP16, BF16, or FP32 dtype and slot_offset=1")
        shared_ptr, shared_type = shared_partial.data_ptr(), scalar_types[shared_partial.dtype]

    if len(up_ptrs) != 3 or len(down_ptrs) != 3 or len(bit_tables) != 2:
        raise ValueError("SM121 decode requires three pointer tables per projection and two bit tables")
    experts = up_ptrs[0].numel()
    if not experts:
        raise ValueError("SM121 decode requires at least one local expert")
    tables = [(*up_ptrs, *down_ptrs), bit_tables]
    if up_inv_scale_sq is not None:
        tables.append((up_inv_scale_sq,))
    for group, dtype in zip(tables, (torch.int64, torch.int32, torch.float32)):
        if any(t.device != x.device or t.dtype != dtype or t.shape != (experts,)
               or not t.is_contiguous() for t in group):
            raise ValueError(f"Expected contiguous {dtype} expert tables of shape ({experts},) on {x.device}")

    run, worklist_words = _load_decode_moe_sm121(os.environ.get("SPARK_ERGO_DECODE_MOE_V4", "1") == "1")
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        x = x.contiguous()
        if x.data_ptr() % (4 * x.element_size()):
            x = x.clone()
        ids = topk_ids.contiguous()
        work, rotated, act = _workspace(x, rows * top_k, inter_size, stream, worklist_words)
        error = run(
            x.data_ptr(), ids.data_ptr(), rows, top_k, experts, hidden, inter_size,
            *(t.data_ptr() for t in (*up_ptrs, bit_tables[0], *down_ptrs, bit_tables[1])),
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            work.data_ptr(), rotated.data_ptr(), act.data_ptr(), out_routes.data_ptr(), shared_ptr,
            slot_offset, scalar_types[x.dtype], scalar_types[out_routes.dtype], shared_type,
            int(ids.dtype == torch.int64), int(bool(mul1)), stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 EXL3 decode CUDA launch failed: {error.decode()}")


def decode_moe_sm121(x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq):
    """Return local EXL3 partials of shape ``[T, top_k, H]`` in the input dtype."""
    out = x.new_empty((x.shape[0], topk_ids.shape[1], x.shape[1]))
    decode_moe_sm121_into(x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out)
    return out
