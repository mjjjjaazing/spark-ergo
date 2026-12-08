"""SM121 grouped EXL3 prefill, with one result row per original route."""

from __future__ import annotations

import ctypes
import inspect
import math
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

SEGMENT_ROWS = 64
FP8_SEGMENT_ROWS = 128

_TLS = threading.local()


def _cache() -> dict:
    cache = getattr(_TLS, "cache", None)
    if cache is None:
        cache = _TLS.cache = {}
    return cache


def _workspace(name: str, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
    """Grow-only per-thread scratch tensor, reused across layers and calls.

    Reusing a single buffer per scratch tensor avoids PyTorch CUDACachingAllocator
    multi-stream `record_stream()` limbo accumulation across 63 un-synced MoE layers
    (which otherwise queues ~14 GiB of duplicate pack/recv buffers during T=8192 prefill).
    Call `clear_grouped_prefill_workspaces()` before KV sizing to release scratch memory.
    """
    import torch

    numel = math.prod(shape)
    key = (name, str(device), dtype)
    cache = _cache()
    buf = cache.pop(key, None)
    if buf is None or buf.numel() < numel:
        grew_large = (
            buf is not None
            and buf.numel() * buf.element_size() >= (32 << 20)
            and not torch.cuda.is_current_stream_capturing()
        )
        buf = None
        if grew_large:
            torch.cuda.empty_cache()
        buf = torch.empty(max(numel, 1), dtype=dtype, device=device)
    cache[key] = buf
    return buf[:numel].view(shape)


def clear_grouped_prefill_workspaces() -> None:
    """Release cached prefill scratch buffers (keeps CUDA streams intact)."""
    import torch

    try:
        from spark_ergo.vllm_plugin.ergo_exl3_quant import clear_prequant_fp8_cache

        clear_prequant_fp8_cache()
    except Exception:
        pass
    try:
        from spark_ergo.vllm_plugin.flash_prefill_fp8_sm121 import clear_flash_prefill_scratch

        clear_flash_prefill_scratch()
    except Exception:
        pass
    clear_prerot_moe_cache()
    cache = getattr(_TLS, "cache", None)
    if not cache:
        return
    for key in [k for k, v in cache.items() if isinstance(v, torch.Tensor)]:
        cache.pop(key, None)


def _stream(name: str, device: Any, priority: int = 0) -> Any:
    import torch

    key = (name, str(device), priority)
    cache = _cache()
    if key not in cache:
        cache[key] = torch.cuda.Stream(device=device, priority=priority)
    return cache[key]


def get_ring_comm_stream(device: Any) -> Any:
    """The high-priority stream that issues every TP4 prefill collective here, in one FIFO order on all ranks."""
    return _stream("ring_comm", device, priority=-1)


def _segment_plan(counts: Any, slots: int, segment_rows: int = SEGMENT_ROWS) -> tuple[Any, Any, int]:
    # The last count is the padding bin. The rotation kernel writes zeros for
    # those slots. Neither projection includes it in its grid.
    expert_counts = counts[:-1]
    row_ends = expert_counts.cumsum(0)
    segment_ends = ((expert_counts + segment_rows - 1) // segment_rows).cumsum(0)
    # The first segment per active expert costs one route. Each additional
    # segment costs segment_rows more. The device skips blocks beyond the actual count.
    active_bound = min(expert_counts.numel(), slots)
    capacity = active_bound + max(0, slots - active_bound) // segment_rows
    return row_ends, segment_ends, capacity


@lru_cache(maxsize=1)
def _load_grouped_prefill():
    library_path = Path(__file__).resolve().parents[1] / "csrc" / "libgrouped_prefill.so"
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"Grouped EXL3 prefill needs the offline SM121 build: {library_path}") from exc
    run = library.spark_ergo_grouped_prefill
    ptr = ctypes.c_void_p
    i32 = ctypes.c_int
    run.argtypes = [ptr] * 5 + [i32] * 6 + [ptr] * 12 + [i32] * 2 + [ptr]
    run.restype = ctypes.c_char_p
    return run


@lru_cache(maxsize=1)
def _load_grouped_prefill_fp8_lib():
    library_path = Path(__file__).resolve().parents[1] / "csrc" / "libgrouped_prefill_fp8.so"
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"SM121 FP8 grouped prefill needs the offline build: {library_path}") from exc
    ptr = ctypes.c_void_p
    i32 = ctypes.c_int
    signatures = {
        "spark_ergo_grouped_prefill_fp8": [ptr] * 5 + [i32] * 5 + [ptr] * 14 + [i32] * 2 + [ptr],
        "spark_ergo_grouped_prefill_fp8_scatter_b128": [ptr] * 7 + [i32] * 8 + [ptr] * 14 + [i32] + [ptr],
        "spark_ergo_pack_bf16_to_fp8_b128": [ptr, ptr, i32, i32, i32, i32, ptr],
        "spark_ergo_fp8_b128_add_inplace": [ptr, ptr, i32, i32, ptr],
        "spark_ergo_fp8_b128_add_to_bf16": [ptr, ptr, ptr, i32, i32, ptr],
        "spark_ergo_fp8_b128_final_rmsnorm_combine": [ptr] * 7 + [i32] * 4 + [ctypes.c_float, ptr],
    }
    for name, argtypes in signatures.items():
        fn = getattr(library, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_char_p
    return library


@lru_cache(maxsize=1)
def _load_grouped_prefill_fp8_v2_lib():
    override = os.environ.get("SPARK_ERGO_V2_LIB", "").strip()
    library_path = Path(override) if override else Path(__file__).resolve().parents[1] / "csrc" / "libgrouped_prefill_fp8_v2.so"
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"SM121 FP8 grouped prefill v2 needs libgrouped_prefill_fp8_v2.so: {library_path}") from exc
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    library.spark_ergo_grouped_prefill_fp8_v2_suh_all_equal.argtypes = [p, i32, i32, p, p]
    library.spark_ergo_grouped_prefill_fp8_v2_suh_all_equal.restype = ctypes.c_char_p
    library.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes.argtypes = [i32] * 7
    library.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes.restype = i64
    library.spark_ergo_grouped_prefill_fp8_tp4_v2.argtypes = (
        [p] * 2 + [i32] * 6 + [p] * 9 + [p, i64] + [p] + [i32] * 4 + [p]
    )
    library.spark_ergo_grouped_prefill_fp8_tp4_v2.restype = ctypes.c_char_p
    return library


@lru_cache(maxsize=1)
def _load_grouped_prefill_fp8_v3_lib():
    override = os.environ.get("SPARK_ERGO_V3_LIB", "").strip()
    library_path = Path(override) if override else Path(__file__).resolve().parents[1] / "csrc" / "libgrouped_prefill_fp8_v3.so"
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"SM121 FP8 grouped prefill v3 needs libgrouped_prefill_fp8_v3.so: {library_path}") from exc
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    library.spark_ergo_grouped_prefill_fp8_v3_row_bytes.argtypes = [i32, i32, i32]
    library.spark_ergo_grouped_prefill_fp8_v3_row_bytes.restype = i64
    library.spark_ergo_grouped_prefill_fp8_v3_suh_all_equal.argtypes = [p, i32, i32, p, p]
    library.spark_ergo_grouped_prefill_fp8_v3_suh_all_equal.restype = ctypes.c_char_p
    library.spark_ergo_grouped_prefill_fp8_v3_workspace_bytes.argtypes = [i32] * 7
    library.spark_ergo_grouped_prefill_fp8_v3_workspace_bytes.restype = i64
    library.spark_ergo_grouped_prefill_fp8_tp4_v3.argtypes = (
        [p, p]
        + [i32] * 6
        + [p, p, p, i32]
        + [p, p, p, i32]
        + [p, p, p]
        + [p, i64]
        + [p, i32, p, i32]
        + [i32] * 3
        + [p]
    )
    library.spark_ergo_grouped_prefill_fp8_tp4_v3.restype = ctypes.c_char_p
    return library


@lru_cache(maxsize=1)
def _load_grouped_prefill_fp8_v4_lib():
    override = os.environ.get("SPARK_ERGO_V4_LIB", "").strip()
    library_path = Path(override) if override else Path(__file__).resolve().parents[1] / "csrc" / "libgrouped_prefill_fp8_v4.so"
    try:
        library = ctypes.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(f"SM121 FP8 grouped prefill v4 needs libgrouped_prefill_fp8_v4.so: {library_path}") from exc
    p, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    library.spark_ergo_grouped_prefill_fp8_v4_row_bytes.argtypes = [i32, i32, i32]
    library.spark_ergo_grouped_prefill_fp8_v4_row_bytes.restype = i64
    library.spark_ergo_grouped_prefill_fp8_v4_suh_all_equal.argtypes = [p, i32, i32, p, p]
    library.spark_ergo_grouped_prefill_fp8_v4_suh_all_equal.restype = ctypes.c_char_p
    library.spark_ergo_grouped_prefill_fp8_v4_workspace_bytes.argtypes = [i32] * 7
    library.spark_ergo_grouped_prefill_fp8_v4_workspace_bytes.restype = i64
    library.spark_ergo_grouped_prefill_fp8_tp4_v4.argtypes = (
        [p, p]
        + [i32] * 6
        + [p, p, p, i32]
        + [p, p, p, i32]
        + [p, p, p]
        + [p, i64]
        + [p, i32, p, i32]
        + [i32] * 3
        + [p]
    )
    library.spark_ergo_grouped_prefill_fp8_tp4_v4.restype = ctypes.c_char_p
    return library


_SHARED_UP_SUH_CACHE: dict[tuple[int, int, int], bool] = {}
_BIT_SCALAR_CACHE: dict[tuple[int, int], tuple[int, int]] = {}
_OUTLIER_DEV_CACHE: dict[tuple[tuple[int, ...], str], Any] = {}
_PREROT_MOE_CACHE: dict[tuple[int, tuple[int, int]], tuple[Any, Any, Any]] = {}


def register_prerot_moe(src_bf16, rot_fp8, rot_scale) -> None:
    if len(_PREROT_MOE_CACHE) >= 4:
        _PREROT_MOE_CACHE.clear()
    _PREROT_MOE_CACHE[(int(src_bf16.data_ptr()), tuple(src_bf16.shape))] = (src_bf16, rot_fp8, rot_scale)


def lookup_prerot_moe(x):
    if not _PREROT_MOE_CACHE:
        return None
    entry = _PREROT_MOE_CACHE.get((int(x.data_ptr()), tuple(x.shape)))
    if entry is None:
        return None
    ref, rot_fp8, rot_scale = entry
    if ref.device != x.device:
        return None
    return rot_fp8, rot_scale


def clear_prerot_moe_cache() -> None:
    _PREROT_MOE_CACHE.clear()


def _outlier_dev_tensor(outliers: tuple[int, ...], device):
    if not outliers:
        return None
    key = (tuple(int(c) for c in outliers), str(device))
    t = _OUTLIER_DEV_CACHE.get(key)
    if t is None:
        import torch

        t = torch.tensor(key[0], dtype=torch.int32, device=device)
        _OUTLIER_DEV_CACHE[key] = t
    return t


def _resolve_scalar_bits(bit_tables, up_bits: int | None, down_bits: int | None) -> tuple[int, int]:
    if up_bits is not None and down_bits is not None:
        return int(up_bits), int(down_bits)
    key = (int(bit_tables[0].data_ptr()), int(bit_tables[1].data_ptr()))
    cached = _BIT_SCALAR_CACHE.get(key)
    if cached is not None:
        return cached
    # kernels.build_mixedk_bit_tables stores 2 * bits (half-bit units) in each table entry.
    pair = (int(bit_tables[0][0].item()) // 2, int(bit_tables[1][0].item()) // 2)
    _BIT_SCALAR_CACHE[key] = pair
    return pair


def _is_shared_up_suh(up_suh_ptrs, experts: int, hidden: int, device) -> bool:
    key = (int(up_suh_ptrs.data_ptr()), experts, hidden)
    cached = _SHARED_UP_SUH_CACHE.get(key)
    if cached is not None:
        return cached
    import torch

    if os.environ.get("SPARK_ERGO_MOE_V4", "0") == "1":
        lib = _load_grouped_prefill_fp8_v4_lib()
        fn = lib.spark_ergo_grouped_prefill_fp8_v4_suh_all_equal
    elif os.environ.get("SPARK_ERGO_MOE_V3", "0") == "1":
        lib = _load_grouped_prefill_fp8_v3_lib()
        fn = lib.spark_ergo_grouped_prefill_fp8_v3_suh_all_equal
    else:
        lib = _load_grouped_prefill_fp8_v2_lib()
        fn = lib.spark_ergo_grouped_prefill_fp8_v2_suh_all_equal
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    with torch.cuda.device(device):
        err = fn(
            up_suh_ptrs.data_ptr(), experts, hidden, flag.data_ptr(), torch.cuda.current_stream(device).cuda_stream
        )
    if err is not None:
        raise RuntimeError(f"suh_all_equal failed: {err.decode()}")
    ok = int(flag.item()) == 0
    _SHARED_UP_SUH_CACHE[key] = ok
    return ok


def _load_grouped_prefill_fp8():
    return _load_grouped_prefill_fp8_lib().spark_ergo_grouped_prefill_fp8


def fp8_b128_row_bytes(hidden: int) -> int:
    return hidden + (hidden // 128) * 4


def pack_bf16_to_fp8_b128(in_bf16, out_pack, slot_idx: int = 0) -> None:
    import torch

    rows, hidden = in_bf16.shape
    stride_slots = int(out_pack.shape[1])
    run_pack = _load_grouped_prefill_fp8_lib().spark_ergo_pack_bf16_to_fp8_b128
    src = in_bf16.to(torch.bfloat16).contiguous()
    with torch.cuda.device(src.device):
        stream = torch.cuda.current_stream(src.device)
        error = run_pack(src.data_ptr(), out_pack.data_ptr(), rows, hidden, stride_slots, slot_idx, stream.cuda_stream)
    if error is not None:
        raise RuntimeError(f"pack_bf16_to_fp8_b128 failed: {error.decode()}")


def fp8_b128_add_inplace(dst_pack, src_pack, hidden: int) -> None:
    import torch

    row_bytes = fp8_b128_row_bytes(hidden)
    total_rows = dst_pack.numel() // row_bytes
    run_add = _load_grouped_prefill_fp8_lib().spark_ergo_fp8_b128_add_inplace
    with torch.cuda.device(dst_pack.device):
        stream = torch.cuda.current_stream(dst_pack.device)
        error = run_add(dst_pack.data_ptr(), src_pack.data_ptr(), total_rows, hidden, stream.cuda_stream)
    if error is not None:
        raise RuntimeError(f"fp8_b128_add_inplace failed: {error.decode()}")


def fp8_b128_add_to_bf16(out_bf16, a_pack, b_pack, hidden: int) -> None:
    import torch

    row_bytes = fp8_b128_row_bytes(hidden)
    total_rows = a_pack.numel() // row_bytes
    run_add_bf16 = _load_grouped_prefill_fp8_lib().spark_ergo_fp8_b128_add_to_bf16
    with torch.cuda.device(out_bf16.device):
        stream = torch.cuda.current_stream(out_bf16.device)
        error = run_add_bf16(
            out_bf16.data_ptr(), a_pack.data_ptr(), b_pack.data_ptr(), total_rows, hidden, stream.cuda_stream
        )
    if error is not None:
        raise RuntimeError(f"fp8_b128_add_to_bf16 failed: {error.decode()}")


def fp8_b128_final_rmsnorm_combine(
    out_bf16, a_pack, b_pack, expert_norm_scale, shared_norm_scale, topk_ids, topk_weights,
    valid_rows: int, eps: float,
) -> None:
    """Final ring hop fused with Ergo's expert + shared output RMSNorm combine.

    `a_pack`, `b_pack`: `[rows, top_k + 1, row_bytes]` block-128 FP8 (slot 0 = shared expert).
    Writes `out_bf16[r] = bf16(bf16(sum_k w * bf16(rmsnorm_e(a + b)[k])) + bf16(rmsnorm_shared(a + b)[0]))`,
    matching `ergo_expert_rmsnorm_combine` + `_combine_shared_and_routed` on the FP32 sum. Rows >= valid_rows are 0.
    """
    import torch

    rows, hidden = out_bf16.shape
    top_k = int(a_pack.shape[1]) - 1
    if out_bf16.dtype != torch.bfloat16 or not out_bf16.is_contiguous():
        raise ValueError("out_bf16 must be a contiguous bfloat16 [rows, hidden] tensor")
    expected = (rows, top_k + 1, fp8_b128_row_bytes(hidden))
    if tuple(a_pack.shape) != expected or tuple(b_pack.shape) != expected:
        raise ValueError(f"a_pack/b_pack must be {expected}, got {tuple(a_pack.shape)} / {tuple(b_pack.shape)}")
    if not (a_pack.is_contiguous() and b_pack.is_contiguous()):
        raise ValueError("a_pack and b_pack must be contiguous")
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    expert_scale = expert_norm_scale.to(torch.float32).contiguous()
    shared_scale = shared_norm_scale.to(torch.float32).contiguous()
    if ids.shape[-1] != top_k or weights.shape[-1] != top_k or expert_scale.shape[-1] != hidden:
        raise ValueError("topk_ids/topk_weights must be [*, top_k] and expert_norm_scale [experts, hidden]")
    # Never read topk rows the caller did not pass.
    valid_rows = max(0, min(int(valid_rows), rows, int(ids.shape[0]), int(weights.shape[0])))
    run = _load_grouped_prefill_fp8_lib().spark_ergo_fp8_b128_final_rmsnorm_combine
    with torch.cuda.device(out_bf16.device):
        stream = torch.cuda.current_stream(out_bf16.device)
        error = run(
            a_pack.data_ptr(), b_pack.data_ptr(), expert_scale.data_ptr(), shared_scale.data_ptr(),
            ids.data_ptr(), weights.data_ptr(), out_bf16.data_ptr(),
            rows, valid_rows, top_k, hidden, float(eps), stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"fp8_b128_final_rmsnorm_combine failed: {error.decode()}")


def grouped_prefill_fp8_tp4_pack_v3(
    x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
    *, out_fmt: int = 0, outliers: tuple[int, ...] = (), up_bits: int | None = None, down_bits: int | None = None,
) -> None:
    """Single-call SM121 FP8-MMA grouped EXL3 prefill v3 (scalar bits, fine M, lead2, direct FP8B128 or NVFP4B16E8)."""
    import torch

    rows, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    if rows == 0 or top_k == 0:
        return
    if mul1:
        raise ValueError("grouped_prefill_fp8_tp4_pack_v3 supports mcg codebook only (mul1=False)")
    stride_slots = int(out_pack.shape[1])
    experts = int(up_ptrs[0].numel())
    device = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    lib_v3 = _load_grouped_prefill_fp8_v3_lib()
    v3_flags = int(os.environ.get("SPARK_ERGO_MOE_V3_FLAGS", "59") or 59)  # SHARED|EVICT|BAL|FINE|LEAD2
    max_rows = int(os.environ.get("SPARK_ERGO_MOE_V3_MAX_ROWS", "96") or 96)
    if (v3_flags & 1) and not _is_shared_up_suh(up_ptrs[1], experts, hidden, device):
        v3_flags &= ~1
    shared_flag = 1 if (v3_flags & 1) else 0
    ws_bytes = int(
        lib_v3.spark_ergo_grouped_prefill_fp8_v3_workspace_bytes(
            rows, top_k, experts, hidden, inter_size, max_rows, shared_flag
        )
    )
    ws_buf = _workspace("moe_v3_ws", (ws_bytes,), torch.uint8, device)
    k_up, k_down = _resolve_scalar_bits(bit_tables, up_bits, down_bits)
    prerot = lookup_prerot_moe(x) if shared_flag else None
    if prerot is not None:
        rot_fp8_in, rot_scales_in = prerot
        x_ptr = None
        rot_ptr = rot_fp8_in.data_ptr()
        rot_s_ptr = rot_scales_in.data_ptr()
    else:
        x_bf16 = x.to(torch.bfloat16).contiguous()
        x_ptr = x_bf16.data_ptr()
        rot_ptr = None
        rot_s_ptr = None
    ol_tuple = tuple(int(c) for c in outliers) if out_fmt == 4 else ()
    ol_dev = _outlier_dev_tensor(ol_tuple, device)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        error = lib_v3.spark_ergo_grouped_prefill_fp8_tp4_v3(
            x_ptr, ids.data_ptr(),
            rows, top_k, experts, hidden, inter_size, stride_slots,
            up_ptrs[0].data_ptr(), up_ptrs[1].data_ptr(), up_ptrs[2].data_ptr(), k_up,
            down_ptrs[0].data_ptr(), down_ptrs[1].data_ptr(), down_ptrs[2].data_ptr(), k_down,
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            rot_ptr, rot_s_ptr,
            ws_buf.data_ptr(), ws_bytes,
            out_pack.data_ptr(), int(out_fmt),
            ol_dev.data_ptr() if ol_dev is not None else None, len(ol_tuple),
            v3_flags, max_rows, 15,
            stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 FP8 grouped prefill v3 failed: {error.decode()}")


def grouped_prefill_fp8_tp4_pack_v4(
    x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
    *, out_fmt: int = 0, outliers: tuple[int, ...] = (), up_bits: int | None = None, down_bits: int | None = None,
) -> None:
    """Single-call SM121 FP8-MMA grouped EXL3 prefill v4 (N-loop DOWN_N512/N256 + optional interleaved DQ)."""
    import torch

    rows, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    if rows == 0 or top_k == 0:
        return
    if mul1:
        raise ValueError("grouped_prefill_fp8_tp4_pack_v4 supports mcg codebook only (mul1=False)")
    stride_slots = int(out_pack.shape[1])
    experts = int(up_ptrs[0].numel())
    device = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    lib_v4 = _load_grouped_prefill_fp8_v4_lib()
    # Default 147 = SHARED(1) | EVICT(2) | FINE(16) | DOWN_N512(128); 403 adds INTERLEAVE_DQ(256).
    v4_flags = int(os.environ.get("SPARK_ERGO_MOE_V4_FLAGS", "147") or 147)
    max_rows = int(os.environ.get("SPARK_ERGO_MOE_V4_MAX_ROWS", "128") or 128)
    if (v4_flags & 1) and not _is_shared_up_suh(up_ptrs[1], experts, hidden, device):
        v4_flags &= ~1
    shared_flag = 1 if (v4_flags & 1) else 0
    ws_bytes = int(
        lib_v4.spark_ergo_grouped_prefill_fp8_v4_workspace_bytes(
            rows, top_k, experts, hidden, inter_size, max_rows, v4_flags
        )
    )
    ws_buf = _workspace("moe_v4_ws", (ws_bytes,), torch.uint8, device)
    k_up, k_down = _resolve_scalar_bits(bit_tables, up_bits, down_bits)
    prerot = lookup_prerot_moe(x) if shared_flag else None
    if prerot is not None:
        rot_fp8_in, rot_scales_in = prerot
        x_ptr = None
        rot_ptr = rot_fp8_in.data_ptr()
        rot_s_ptr = rot_scales_in.data_ptr()
    else:
        x_bf16 = x.to(torch.bfloat16).contiguous()
        x_ptr = x_bf16.data_ptr()
        rot_ptr = None
        rot_s_ptr = None
    ol_tuple = tuple(int(c) for c in outliers) if out_fmt == 4 else ()
    ol_dev = _outlier_dev_tensor(ol_tuple, device)
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        error = lib_v4.spark_ergo_grouped_prefill_fp8_tp4_v4(
            x_ptr, ids.data_ptr(),
            rows, top_k, experts, hidden, inter_size, stride_slots,
            up_ptrs[0].data_ptr(), up_ptrs[1].data_ptr(), up_ptrs[2].data_ptr(), k_up,
            down_ptrs[0].data_ptr(), down_ptrs[1].data_ptr(), down_ptrs[2].data_ptr(), k_down,
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            rot_ptr, rot_s_ptr,
            ws_buf.data_ptr(), ws_bytes,
            out_pack.data_ptr(), int(out_fmt),
            ol_dev.data_ptr() if ol_dev is not None else None, len(ol_tuple),
            v4_flags, max_rows, 15,
            stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 FP8 grouped prefill v4 failed: {error.decode()}")


def grouped_prefill_fp8_tp4_pack(
    x, topk_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
    all_valid: bool = True,
) -> None:
    """Run SM121 FP8-MMA grouped EXL3 prefill and scatter directly into out_pack[:, 1:top_k+1, :] in block-128 FP8.

    The up projection's epilogue quantizes the activation straight to E4M3 with one scale per 128 columns
    (`act_fp8 [num_valid, inter]`, `down_scales [num_valid, inter / 128]`); the down K loop applies those scales.

    `x` is read once per token as BF16 (no `x.to(half)` copy). `all_valid=True` (TP4: every route is a real
    expert) runs with no GPU->CPU sync; pass `all_valid=False` if any `topk_ids` entry can be negative.
    """
    import torch

    rows, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    stride_slots = int(out_pack.shape[1])
    experts = int(up_ptrs[0].numel())
    device = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    if all_valid and not mul1 and os.environ.get("SPARK_ERGO_MOE_V4", "0") == "1":
        grouped_prefill_fp8_tp4_pack_v4(
            x, ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
            out_fmt=0, outliers=(),
        )
        return
    if all_valid and not mul1 and os.environ.get("SPARK_ERGO_MOE_V3", "0") == "1":
        grouped_prefill_fp8_tp4_pack_v3(
            x, ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq, out_pack,
            out_fmt=0, outliers=(),
        )
        return
    if all_valid and os.environ.get("SPARK_ERGO_MOE_V2", "0") == "1":
        if rows == 0 or top_k == 0:
            return
        lib_v2 = _load_grouped_prefill_fp8_v2_lib()
        v2_flags = int(os.environ.get("SPARK_ERGO_MOE_V2_FLAGS", "7") or 7)  # SHARED_UP_SUH | EVICT_FIRST | BLOCK_K64
        max_rows = int(os.environ.get("SPARK_ERGO_MOE_V2_MAX_ROWS", "128") or 128)
        if (v2_flags & 1) and not _is_shared_up_suh(up_ptrs[1], experts, hidden, device):
            v2_flags &= ~1
        shared_flag = 1 if (v2_flags & 1) else 0
        ws_bytes = int(
            lib_v2.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes(
                rows, top_k, experts, hidden, inter_size, max_rows, shared_flag
            )
        )
        ws_buf = _workspace("moe_v2_ws", (ws_bytes,), torch.uint8, device)
        x_bf16 = x.to(torch.bfloat16).contiguous()
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            error = lib_v2.spark_ergo_grouped_prefill_fp8_tp4_v2(
                x_bf16.data_ptr(), ids.data_ptr(),
                rows, top_k, experts, hidden, inter_size, stride_slots,
                *(t.data_ptr() for t in (*up_ptrs, bit_tables[0], *down_ptrs, bit_tables[1])),
                up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
                ws_buf.data_ptr(), ws_bytes,
                out_pack.data_ptr(), int(bool(mul1)), v2_flags, max_rows, 15,
                stream.cuda_stream,
            )
        if error is not None:
            raise RuntimeError(f"SM121 FP8 grouped prefill v2 failed: {error.decode()}")
        return
    flat_ids = ids.view(-1)
    if all_valid:
        num_valid = int(flat_ids.numel())
        sorted_slots_flat = torch.argsort(flat_ids, stable=True)
        slot_pos = torch.empty_like(flat_ids)
    else:
        valid_slots = torch.nonzero(flat_ids >= 0, as_tuple=False).view(-1)
        num_valid = int(valid_slots.numel())
        order = torch.argsort(flat_ids.index_select(0, valid_slots), stable=True)
        sorted_slots_flat = valid_slots.index_select(0, order)
        slot_pos = torch.full_like(flat_ids, -1)
    if num_valid == 0:
        return
    sorted_eids = flat_ids.index_select(0, sorted_slots_flat)
    slot_pos.index_copy_(0, sorted_slots_flat, torch.arange(num_valid, dtype=torch.int32, device=device))

    sorted_tokens = torch.div(sorted_slots_flat, top_k, rounding_mode="floor").to(torch.int32)
    # Slot 0 holds shared_partial; routed slots occupy 1..top_k.
    sorted_route_slots = ((sorted_slots_flat % top_k) + 1).to(torch.int32)

    # searchsorted, not bincount: CUDA bincount reads min/max back to the host (2 syncs per call).
    row_ends = torch.searchsorted(
        sorted_eids, torch.arange(experts, dtype=torch.int32, device=device), right=True
    )
    counts = torch.diff(row_ends, prepend=row_ends.new_zeros(1))
    segment_ends = ((counts + FP8_SEGMENT_ROWS - 1) // FP8_SEGMENT_ROWS).cumsum(0)
    active_bound = min(experts, num_valid)
    capacity = active_bound + max(0, num_valid - active_bound) // FP8_SEGMENT_ROWS

    x_bf16 = x.to(torch.bfloat16).contiguous()
    rot_fp8 = _workspace("rot_fp8", (num_valid, hidden), torch.uint8, device)
    up_scales = _workspace("up_scales", (num_valid,), torch.float32, device)
    act_fp8 = _workspace("act_fp8", (num_valid, inter_size), torch.uint8, device)
    down_scales = _workspace("down_scales", (num_valid, inter_size // 128), torch.float32, device)

    run_scatter = _load_grouped_prefill_fp8_lib().spark_ergo_grouped_prefill_fp8_scatter_b128
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        error = run_scatter(
            x_bf16.data_ptr(), ids.data_ptr(), slot_pos.data_ptr(),
            sorted_tokens.data_ptr(), sorted_route_slots.data_ptr(),
            row_ends.data_ptr(), segment_ends.data_ptr(),
            rows, top_k, num_valid, capacity, experts, hidden, inter_size, stride_slots,
            *(t.data_ptr() for t in (*up_ptrs, bit_tables[0], *down_ptrs, bit_tables[1])),
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            rot_fp8.data_ptr(), up_scales.data_ptr(), act_fp8.data_ptr(), down_scales.data_ptr(),
            out_pack.data_ptr(), int(bool(mul1)),
            stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 FP8 scatter-b128 prefill failed: {error.decode()}")


def _tp_ring(group, rank, world_size):
    if group is None:
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        group, rank, world_size = tp.device_group, tp.rank_in_group, tp.world_size
    assert world_size == 4 and rank is not None
    return group, rank


def _round_up(n: int, mult: int) -> int:
    return -(-n // mult) * mult


def _ring_recv(c_half: int, slots: int, row_bytes: int, device):
    """TLS recv buffers, one per ring direction. Never freed mid-prefill, so NCCL never parks them in limbo."""
    import torch

    shape = (c_half, slots, row_bytes)
    return (
        _workspace("ring_recv_cw", shape, torch.uint8, device),
        _workspace("ring_recv_ccw", shape, torch.uint8, device),
    )


def ring_fp8_b128_reduce_scatter(
    pack_buf, hidden: int, group=None, rank: int | None = None, world_size: int | None = None, out=None,
):
    """Bidirectional neighbor-only 3-hop Ring ReduceScatter over block-128 FP8 packed routes.

    Input `pack_buf` has shape `[4, C, slots, row_bytes]` (uint8) where `C % 2 == 0`; it is summed in place.
    Uses ONLY direct ring neighbor P2P (`(r+1)%4` and `(r-1)%4`) — safe on switchless ring4
    and transfers 1.94x fewer bytes than BF16 ReduceScatter. Runs on the current stream with TLS recv buffers.
    Returns `out` (allocated when None) `[C, slots, hidden]` bfloat16 for the calling rank's shard.
    """
    import torch
    import torch.distributed as dist

    group, rank = _tp_ring(group, rank, world_size)
    _, c_rows, slots, row_bytes = pack_buf.shape
    assert c_rows % 2 == 0
    c_half = c_rows // 2
    if out is None:
        out = torch.empty((c_rows, slots, hidden), dtype=torch.bfloat16, device=pack_buf.device)
    assert tuple(out.shape) == (c_rows, slots, hidden) and out.dtype == torch.bfloat16

    nxt = dist.get_global_rank(group, (rank + 1) % 4)
    prv = dist.get_global_rank(group, (rank - 1) % 4)
    recv_cw, recv_ccw = _ring_recv(c_half, slots, row_bytes, pack_buf.device)

    for k in range(3):
        cw_send = (rank - 1 - k) % 4
        cw_recv = (rank - 2 - k) % 4
        ccw_send = (rank + 1 + k) % 4
        ccw_recv = (rank + 2 + k) % 4
        ops = [
            dist.P2POp(dist.isend, pack_buf[cw_send, :c_half], nxt, group=group),
            dist.P2POp(dist.irecv, recv_cw, prv, group=group),
            dist.P2POp(dist.isend, pack_buf[ccw_send, c_half:], prv, group=group),
            dist.P2POp(dist.irecv, recv_ccw, nxt, group=group),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        if k < 2:
            fp8_b128_add_inplace(pack_buf[cw_recv, :c_half], recv_cw, hidden)
            fp8_b128_add_inplace(pack_buf[ccw_recv, c_half:], recv_ccw, hidden)
        else:
            fp8_b128_add_to_bf16(out[:c_half], pack_buf[rank, :c_half], recv_cw, hidden)
            fp8_b128_add_to_bf16(out[c_half:], pack_buf[rank, c_half:], recv_ccw, hidden)
    return out


def _ring_fused_hops(
    pack_buf, hidden: int, expert_scale, shared_scale, ids, weights, valid_n: int, eps: float,
    out_combined, recv_cw, recv_ccw, group, rank: int, n_sub: int | None, comm_stream, add_stream,
) -> None:
    """Enqueue the fused ring's 3 hops: NCCL on `comm_stream`, FP8 adds + final combine on `add_stream`.

    The caller orders both streams after every producer of `pack_buf`, `ids`, `weights`, `out_combined` and the
    recv buffers, and leaves all of them alone until it has waited for both streams.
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
    add_done = [torch.cuda.Event() for _ in range(n_sub)]

    nxt = dist.get_global_rank(group, (rank + 1) % 4)
    prv = dist.get_global_rank(group, (rank - 1) % 4)
    for k in range(3):
        cw_send = (rank - 1 - k) % 4
        cw_recv = (rank - 2 - k) % 4
        ccw_send = (rank + 1 + k) % 4
        ccw_recv = (rank + 2 + k) % 4
        for j in range(n_sub):
            lo, hi = bounds[j], bounds[j + 1]
            with torch.cuda.stream(comm_stream):
                if k:
                    # Sends the chunk add(k-1, j) produced and reuses the recv rows it read.
                    comm_stream.wait_event(add_done[j])
                reqs = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, pack_buf[cw_send, lo:hi], nxt, group=group),
                    dist.P2POp(dist.irecv, recv_cw[lo:hi], prv, group=group),
                    dist.P2POp(dist.isend, pack_buf[ccw_send, c_half + lo:c_half + hi], prv, group=group),
                    dist.P2POp(dist.irecv, recv_ccw[lo:hi], nxt, group=group),
                ])
            with torch.cuda.stream(add_stream):
                for req in reqs:
                    req.wait()  # add_stream waits for this sub-chunk's NCCL work, host does not block
                if k < 2:
                    fp8_b128_add_inplace(pack_buf[cw_recv, lo:hi], recv_cw[lo:hi], hidden)
                    fp8_b128_add_inplace(pack_buf[ccw_recv, c_half + lo:c_half + hi], recv_ccw[lo:hi], hidden)
                    add_done[j].record(add_stream)
                else:
                    for base, recv in ((0, recv_cw), (c_half, recv_ccw)):
                        r0, r1 = base + lo, base + hi
                        fp8_b128_final_rmsnorm_combine(
                            out_combined[r0:r1], pack_buf[rank, r0:r1], recv[lo:hi],
                            expert_scale, shared_scale, ids[r0:], weights[r0:],
                            max(0, min(r1, valid_n) - r0), eps,
                        )


def ring_fp8_b128_reduce_scatter_fused(
    pack_buf, hidden: int, expert_norm_scale, shared_norm_scale, topk_ids_slice, topk_weights_slice,
    valid_n: int, eps: float, out_combined=None,
    group=None, rank: int | None = None, world_size: int | None = None, n_sub: int | None = None,
):
    """Pipelined `ring_fp8_b128_reduce_scatter` whose last hop runs `fp8_b128_final_rmsnorm_combine`.

    `pack_buf`: `[4, C, top_k + 1, row_bytes]`, `C % 2 == 0`. `topk_ids_slice` / `topk_weights_slice` hold this
    rank's shard routes (rows `rank * C ...`, at least `valid_n` rows). Returns `out_combined` `[C, hidden]` bf16
    with rows >= valid_n zeroed.

    Same wire pattern and per-row FP8 hop arithmetic as the unfused ring, so packs are bitwise identical at the
    last hop for any `n_sub`. Each half is split into `n_sub` row sub-chunks. All NCCL calls go out on
    `comm_stream` in one fixed (hop, sub-chunk) order on every rank; adds run on `add_stream`. Events order
    recv(k, j) -> add(k, j) -> send/recv(k + 1, j), so add(k, j) overlaps the wire time of sub-chunk j + 1.
    """
    import torch

    group, rank = _tp_ring(group, rank, world_size)
    _, c_rows, slots, row_bytes = pack_buf.shape
    assert c_rows % 2 == 0 and row_bytes == fp8_b128_row_bytes(hidden)
    device = pack_buf.device

    if out_combined is None:
        out_combined = torch.empty((c_rows, hidden), dtype=torch.bfloat16, device=device)
    assert tuple(out_combined.shape) == (c_rows, hidden) and out_combined.dtype == torch.bfloat16
    ids = _workspace("ring_ids", tuple(topk_ids_slice.shape), torch.int32, device)
    if ids.numel() > 0:
        ids.copy_(topk_ids_slice)
    weights = _workspace("ring_weights", tuple(topk_weights_slice.shape), torch.float32, device)
    if weights.numel() > 0:
        weights.copy_(topk_weights_slice)
    expert_scale = expert_norm_scale.to(torch.float32).contiguous()  # no-op when already fp32 + contiguous
    shared_scale = shared_norm_scale.to(torch.float32).contiguous()
    recv_cw, recv_ccw = _ring_recv(c_rows // 2, slots, row_bytes, device)

    main = torch.cuda.current_stream(device)
    comm_stream = get_ring_comm_stream(device)
    add_stream = _stream("ring_add", device, priority=-1)
    # pack_buf, topk slices, out_combined, and recv buffers are all produced on main and
    # stream-ordered back onto main via main.wait_stream(comm_stream/add_stream) below, so
    # they stay alive until both streams finish without needing record_stream() limbo blocks.
    comm_stream.wait_stream(main)
    add_stream.wait_stream(main)
    _ring_fused_hops(
        pack_buf, hidden, expert_scale, shared_scale, ids, weights, valid_n, eps,
        out_combined, recv_cw, recv_ccw, group, rank, n_sub, comm_stream, add_stream,
    )
    main.wait_stream(comm_stream)
    main.wait_stream(add_stream)
    return out_combined


def _micro_chunk_plan(num_tokens: int, micro_chunk: int | None, rank: int, world_size: int = 4):
    """Micro-chunks `(lo, hi, t_pad, valid_n)` covering `[0, num_tokens)`.

    `t_pad` pads `hi - lo` to a multiple of `2 * world_size` (balanced CW/CCW ring halves). The chunk step is
    `micro_chunk` rounded up to that multiple, so only the last micro-chunk pads and every `lo + t_pad` stays
    within `_round_up(num_tokens, 2 * world_size)`. `valid_n` is this rank's real rows in its `t_pad / world_size`
    shard. Default `micro_chunk` (env `SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK`): 2048 for >= 4096 tokens, 1024 for
    >= 2048, else one chunk.
    """
    if micro_chunk is None:
        bal_mc = None
        if os.environ.get("SPARK_ERGO_PREFILL_BALANCED_CHUNKS", "0") == "1":
            from spark_ergo.vllm_plugin.stage_c_nchunk import balanced_micro_chunk

            bal_mc = balanced_micro_chunk(num_tokens)
        micro_chunk = bal_mc or int(os.environ.get("SPARK_ERGO_FP8_PREFILL_MICRO_CHUNK") or 0) or (
            2048 if num_tokens >= 4096 else 1024 if num_tokens >= 2048 else num_tokens
        )
    mult = 2 * world_size
    step = _round_up(max(1, int(micro_chunk)), mult)
    plan = []
    for lo in range(0, num_tokens, step):
        hi = min(lo + step, num_tokens)
        t_pad = _round_up(hi - lo, mult)
        chunk = t_pad // world_size
        plan.append((lo, hi, t_pad, max(0, min(chunk, hi - lo - rank * chunk))))
    return plan


@lru_cache(maxsize=None)
def _apply_takes_out(method_type: type) -> bool:
    try:
        return "out" in inspect.signature(method_type.apply).parameters
    except (TypeError, ValueError):
        return False


def linear_apply_into(layer, x, rows_total: int, lo: int, ws=None):
    """Write `layer.quant_method.apply(layer, x, bias=None)` into rows `lo:lo + len(x)` of the "allreduce_chunks"
    workspace `[rows_total, N]` and return the workspace (allocated when `ws` is None).

    When `apply` takes `out=` (and `layer.output_size` gives N for a new workspace) the GEMM writes the rows in
    place. Otherwise, or when `apply` hands back another tensor, the result is copied in; a workspace allocated
    then takes the result's width and dtype.
    """
    method = layer.quant_method
    hi = lo + x.shape[0]
    n_cols = getattr(layer, "output_size", None)
    if _apply_takes_out(type(method)) and (ws is not None or n_cols is not None):
        if ws is None:
            ws = _workspace("allreduce_chunks", (rows_total, int(n_cols)), x.dtype, x.device)
        rows = ws[lo:hi]
        part = method.apply(layer, x, bias=None, out=rows)
        if part is None or part.data_ptr() == rows.data_ptr():
            return ws
    else:
        part = method.apply(layer, x, bias=None)
    if ws is None:
        ws = _workspace("allreduce_chunks", (rows_total, part.shape[-1]), part.dtype, part.device)
    ws[lo:hi].copy_(part)
    return ws


def tp4_allreduce_rows_async(
    ws, lo: int, hi: int, group=None, rank: int | None = None, world_size: int | None = None,
    *, allow_packed: bool = False,
):
    """Queue an in-place TP4 AllReduce of `ws[lo:hi]` on the ring comm stream, after all main-stream work queued so
    far. Returns the comm-stream event a reader of those rows waits on (or `(event, PackedRows)` when `allow_packed`
    and `SPARK_ERGO_RING_V3=1` + `SPARK_ERGO_ZERO_UNPACK_AG=1` apply).

    The caller makes sure the comm stream is done with earlier users of `ws` before main rewrites it.
    """
    import torch
    import torch.distributed as dist

    wo_wire = os.environ.get("SPARK_ERGO_WO_AR_WIRE", "").strip().lower()
    if (
        wo_wire in ("fp8b128", "fp8b128h", "int6b64", "nvfp4b16", "nvfp4b16e8", "nvfp4b32")
        and ws.dtype == torch.bfloat16
        and ws.ndim == 2
        and ws.shape[1] % 1024 == 0
        and tuple(ws.stride()) == (int(ws.shape[1]), 1)
    ):
        if os.environ.get("SPARK_ERGO_RING_V3", "0") == "1" or wo_wire in ("nvfp4b16e8", "nvfp4b32"):
            want_packed = (
                allow_packed
                and os.environ.get("SPARK_ERGO_ZERO_UNPACK_AG", "0") == "1"
                and os.environ.get("SPARK_ERGO_FUSED_RESIDUAL_NORM_V2", "0") == "1"
                and wo_wire in ("fp8b128", "fp8b128h")
            )
            if os.environ.get("SPARK_ERGO_RDMA_RING", "0") == "1":
                from spark_ergo.vllm_plugin.prefill_rdma_ring import tp4_allreduce_rows_async_rdma

                return tp4_allreduce_rows_async_rdma(
                    ws, lo, hi, group, rank, world_size, return_packed=want_packed
                )
            from spark_ergo.vllm_plugin.prefill_comm_v3 import tp4_allreduce_rows_async_v3

            return tp4_allreduce_rows_async_v3(
                ws, lo, hi, group, rank, world_size, return_packed=want_packed
            )
        from spark_ergo.vllm_plugin.prefill_comm_v2 import tp4_allreduce_rows_async_v2

        return tp4_allreduce_rows_async_v2(ws, lo, hi, group, rank, world_size)

    group, _ = _tp_ring(group, rank, world_size)
    main = torch.cuda.current_stream(ws.device)
    comm = get_ring_comm_stream(ws.device)
    ready = torch.cuda.Event()
    ready.record(main)
    comm.wait_event(ready)
    with torch.cuda.stream(comm):
        dist.all_reduce(ws[lo:hi], group=group)
    done = torch.cuda.Event()
    done.record(comm)
    return done


def tp4_allreduce_chunks_async(
    layer, x, bounds, group=None, rank: int | None = None, world_size: int | None = None,
):
    """Row-chunked TP4 AllReduce of a row-parallel linear's partial output; chunk i's AllReduce runs while the main
    stream computes chunk i + 1 and beyond.

    For each `(lo, hi)` of `bounds` (consecutive, from row 0) main writes `apply(layer, x[lo:hi])` into rows `lo:hi`
    of the persistent "allreduce_chunks" workspace (`linear_apply_into`, in place when `apply` takes `out=`), then
    the ring comm stream AllReduces those rows in place. Returns `(out, done)`: `out` is the `[bounds[-1][1], N]`
    workspace view, and the caller's stream must wait on event `done[i]` before it reads chunk i.

    The AllReduces go out on the ring comm stream ahead of whatever the caller queues there next (e.g. the ring of
    `grouped_prefill_fp8_tp4_pipelined`), in the same order on every rank. The comm stream touches only the
    workspace, never a per-call tensor, so no record_stream(). Main waits for all earlier comm work before the
    first GEMM writes the workspace.
    """
    import torch

    torch.cuda.current_stream(x.device).wait_stream(get_ring_comm_stream(x.device))
    out, done = None, []
    for lo, hi in bounds:
        out = linear_apply_into(layer, x[lo:hi], bounds[-1][1], lo, out)
        done.append(tp4_allreduce_rows_async(out, lo, hi, group, rank, world_size))
    return out, done


def grouped_prefill_fp8_tp4_pipelined(
    x, shared_fn, route_fn, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
    expert_norm_scale, shared_norm_scale, eps: float, micro_chunk: int | None = None,
    group=None, rank: int | None = None, world_size: int | None = None, x_chunks_fn=None,
    defer_tail_wait: bool = False,
):
    """TP4 FP8 MoE prefill where micro-chunk i + 1's compute overlaps micro-chunk i's Ring-FP8-RS + AllGather.

    Per micro-chunk this is exactly `pack_bf16_to_fp8_b128` (shared, slot 0) + `grouped_prefill_fp8_tp4_pack` +
    `ring_fp8_b128_reduce_scatter_fused` + all_gather. `shared_fn(x_mc)` -> `shared_partial [mc, hidden]` and
    `route_fn(x_mc)` -> `(topk_weights [mc, top_k], topk_ids [mc, top_k])` run on the current (main) stream and
    must not issue collectives. Returns `[num_tokens, hidden]` bf16, a view of a buffer padded to a multiple of 8.

    `x_chunks_fn(idx, lo, hi)`, when given, returns micro-chunk idx's `[hi - lo, hidden]` input on the main stream
    in place of `x[lo:hi]`, called once per micro-chunk in order; `x` then only supplies the shape and device.

    Streams: main runs only local compute into ping-pong slot `idx % 2` and records `compute_done[slot]`.
    comm/add streams wait for it and run the fused ring into `combined[slot]`; comm then waits for add,
    all-gathers into `out` and records `comm_done[slot]`. Main waits for `comm_done[slot]` before it rewrites the
    slot (micro-chunk idx + 2). Every NCCL call goes out on comm_stream in one fixed order, so micro-chunk i + 1's
    ring also starts after micro-chunk i's final adds released the shared recv buffers. All buffers the side
    streams touch are TLS workspaces sized before the loop, or outlive the final join: no record_stream().

    `defer_tail_wait=True` skips the final join and returns `(out, done)`: `done[i]` is recorded on comm_stream once
    micro-chunk i is gathered into `out`, and `done[-1]` also covers every earlier side-stream op of this call. The
    caller makes main wait on `done[i]` before reading chunk i, and on `done[-1]` before the next call that touches
    these workspaces, and keeps `out` referenced until then.
    """
    import torch
    import torch.distributed as dist

    group, rank = _tp_ring(group, rank, world_size)
    num_tokens, hidden = x.shape
    device = x.device
    out = torch.empty((_round_up(num_tokens, 8), hidden), dtype=torch.bfloat16, device=device)
    if num_tokens == 0:
        return (out, []) if defer_tail_wait else out
    plan = _micro_chunk_plan(num_tokens, micro_chunk, rank)
    max_slots = int(os.environ.get("SPARK_ERGO_PREFILL_PACK_SLOTS", "2") or 2)
    n_slots = min(max(2, max_slots), len(plan))
    slot_rows = max(p[2] for p in plan)
    chunk_max = slot_rows // 4
    row_bytes = fp8_b128_row_bytes(hidden)
    expert_scale = expert_norm_scale.to(torch.float32).contiguous()
    shared_scale = shared_norm_scale.to(torch.float32).contiguous()

    main = torch.cuda.current_stream(device)
    comm_stream = get_ring_comm_stream(device)
    add_stream = _stream("ring_add", device, priority=-1)
    compute_done = [torch.cuda.Event() for _ in range(n_slots)]
    comm_done = [torch.cuda.Event() for _ in plan]

    for idx, (lo, hi, t_pad, valid_n) in enumerate(plan):
        slot = idx % n_slots
        x_mc = x[lo:hi] if x_chunks_fn is None else x_chunks_fn(idx, lo, hi)
        shared_partial = shared_fn(x_mc)
        topk_weights, topk_ids = route_fn(x_mc)
        if idx == 0:
            # Size every side-stream buffer before any side-stream work, so none regrows (and frees) mid-loop.
            # "pack_buf" is the same workspace the single-shot path uses: 2 slots of mc rows = one 2 * mc buffer.
            top_k = int(topk_ids.shape[1])
            packs = _workspace("pack_buf", (n_slots, slot_rows, top_k + 1, row_bytes), torch.uint8, device)
            combined = _workspace("ring_combined", (n_slots, chunk_max, hidden), torch.bfloat16, device)
            ids_ws = [_workspace(f"ring_ids_{s}", (chunk_max, top_k), torch.int32, device) for s in range(n_slots)]
            weights_ws = [
                _workspace(f"ring_weights_{s}", (chunk_max, top_k), torch.float32, device) for s in range(n_slots)
            ]
            recv_cw, recv_ccw = _ring_recv(chunk_max // 2, top_k + 1, row_bytes, device)
        if idx >= n_slots:
            main.wait_event(comm_done[idx - n_slots])  # micro-chunk idx - 2 is done with this slot

        rows = hi - lo
        pack = packs[slot, :t_pad]
        if t_pad != rows:
            pack[rows:].zero_()
        pack_bf16_to_fp8_b128(shared_partial, pack, slot_idx=0)
        del shared_partial
        grouped_prefill_fp8_tp4_pack(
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
        local = combined[slot, :chunk]
        _ring_fused_hops(
            pack.view(4, chunk, top_k + 1, row_bytes), hidden, expert_scale, shared_scale, ids, weights,
            valid_n, eps, local, recv_cw[:chunk // 2], recv_ccw[:chunk // 2], group, rank, None,
            comm_stream, add_stream,
        )
        comm_stream.wait_stream(add_stream)
        with torch.cuda.stream(comm_stream):
            dist.all_gather_into_tensor(out[lo:lo + t_pad], local, group=group)
        comm_done[idx].record(comm_stream)
    if defer_tail_wait:
        return out[:num_tokens], comm_done
    main.wait_stream(comm_stream)
    main.wait_stream(add_stream)
    return out[:num_tokens]


def ring_fp8_b128_allreduce_prefill(x_bf16, group=None, rank: int | None = None, world_size: int | None = None):
    """TP4 AllReduce of `[T, H]` partials (attention `wo` prefill): block-128 FP8 Ring-RS, then BF16 AllGather.

    One-slot `pack_bf16_to_fp8_b128` -> `ring_fp8_b128_reduce_scatter` (3-hop, neighbor-only) ->
    `all_gather_into_tensor`, all on the current stream. Pack, recv and shard buffers are TLS workspaces.
    Wire bytes per rank: 0.77 T*H (FP8 RS) + 1.5 T*H (BF16 AG) vs 3 T*H for a BF16 ring all_reduce (1.32x fewer).
    Every hop requantizes to FP8, so the sum matches a BF16 all_reduce to FP8 precision, not bitwise.
    Returns a new `[T, H]` bf16 tensor (a view of a buffer padded to a multiple of 8 rows).
    """
    import torch
    import torch.distributed as dist

    group, rank = _tp_ring(group, rank, world_size)
    rows, hidden = x_bf16.shape
    device = x_bf16.device
    t_pad = _round_up(rows, 8)
    out = torch.empty((t_pad, hidden), dtype=torch.bfloat16, device=device)
    if rows == 0:
        return out
    chunk = t_pad // 4
    row_bytes = fp8_b128_row_bytes(hidden)
    # Shares the MoE "pack_buf" / "ring_combined" workspaces: every function here joins its side streams back
    # into the caller's stream before returning, so consecutive users never overlap.
    pack = _workspace("pack_buf", (t_pad, 1, row_bytes), torch.uint8, device)
    if t_pad != rows:
        pack[rows:].zero_()
    pack_bf16_to_fp8_b128(x_bf16, pack)
    local = _workspace("ring_combined", (chunk, 1, hidden), torch.bfloat16, device)
    ring_fp8_b128_reduce_scatter(
        pack.view(4, chunk, 1, row_bytes), hidden, group=group, rank=rank, world_size=4, out=local,
    )
    dist.all_gather_into_tensor(out, local.view(chunk, hidden), group=group)
    return out[:rows]


def grouped_prefill_fp8_compact(
    x, local_ids, up_ptrs, down_ptrs, bit_tables, inter_size, mul1, up_inv_scale_sq,
):
    """Run SM121 FP8-MMA grouped EXL3 prefill over ONLY valid (non-negative) local routes.

    Returns `(compact_out [num_valid, H], slot_pos [rows, top_k])` where `slot_pos[t, k]`
    is the row index in `compact_out` (or `-1` if `local_ids[t, k] < 0`).
    """
    import torch

    rows, hidden = x.shape
    top_k = int(local_ids.shape[1])
    experts = int(up_ptrs[0].numel())
    flat_ids = local_ids.reshape(-1)
    valid_mask = flat_ids >= 0
    valid_slots = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    num_valid = int(valid_slots.numel())
    if num_valid == 0:
        return (
            x.new_empty((0, hidden)),
            torch.full((rows, top_k), -1, dtype=torch.int32, device=x.device),
        )

    valid_eids = flat_ids.index_select(0, valid_slots).to(torch.int32)
    order = torch.argsort(valid_eids, stable=True)
    sorted_eids = valid_eids.index_select(0, order).contiguous()
    sorted_slots = valid_slots.index_select(0, order)
    sorted_tokens = torch.div(sorted_slots, top_k, rounding_mode="floor").to(torch.int32).contiguous()

    # Map original [rows, top_k] slot -> sorted position in compact_out (or -1)
    slot_pos = torch.full((rows * top_k,), -1, dtype=torch.int32, device=x.device)
    slot_pos.index_copy_(
        0, sorted_slots, torch.arange(num_valid, dtype=torch.int32, device=x.device)
    )
    slot_pos = slot_pos.view(rows, top_k)

    counts = torch.bincount(sorted_eids.to(torch.int64), minlength=experts)
    row_ends = counts.cumsum(0).contiguous()
    segment_ends = ((counts + FP8_SEGMENT_ROWS - 1) // FP8_SEGMENT_ROWS).cumsum(0).contiguous()
    active_bound = min(experts, num_valid)
    capacity = active_bound + max(0, num_valid - active_bound) // FP8_SEGMENT_ROWS

    x_half = x.to(torch.half).contiguous()
    rot_fp8 = torch.empty((num_valid, hidden), dtype=torch.uint8, device=x.device)
    up_scales = torch.empty((num_valid,), dtype=torch.float32, device=x.device)
    act_fp8 = torch.empty((num_valid, inter_size), dtype=torch.uint8, device=x.device)
    down_scales = torch.empty((num_valid, inter_size // 128), dtype=torch.float32, device=x.device)
    compact_out = x.new_empty((num_valid, hidden))
    output_type = {torch.half: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]

    run = _load_grouped_prefill_fp8()
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        error = run(
            x_half.data_ptr(), sorted_tokens.data_ptr(), sorted_eids.data_ptr(),
            row_ends.data_ptr(), segment_ends.data_ptr(),
            num_valid, capacity, experts, hidden, inter_size,
            *(t.data_ptr() for t in (*up_ptrs, bit_tables[0], *down_ptrs, bit_tables[1])),
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            rot_fp8.data_ptr(), up_scales.data_ptr(), act_fp8.data_ptr(), down_scales.data_ptr(),
            compact_out.data_ptr(), output_type, int(bool(mul1)),
            stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"SM121 FP8 grouped EXL3 prefill failed: {error.decode()}")
    return compact_out, slot_pos


def grouped_prefill(x, eid, order, counts, up_ptrs, down_ptrs, bit_tables,
                    inter_size, top_k, mul1, up_inv_scale_sq):
    import torch

    rows, hidden = x.shape
    slots = eid.numel()
    row_ends, segment_ends, capacity = _segment_plan(counts, slots)
    output = x.new_empty((rows, top_k, hidden))
    x_half = x.to(torch.half).contiguous()
    rotated = x_half.new_empty((slots, hidden))
    activated = x_half.new_empty((slots, inter_size))
    output_type = {torch.half: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]
    run = _load_grouped_prefill()
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        error = run(
            x_half.data_ptr(), eid.data_ptr(), order.data_ptr(), row_ends.data_ptr(),
            segment_ends.data_ptr(), slots, capacity, row_ends.numel(), top_k, hidden, inter_size,
            *(tensor.data_ptr() for tensor in (*up_ptrs, bit_tables[0], *down_ptrs, bit_tables[1])),
            up_inv_scale_sq.data_ptr() if up_inv_scale_sq is not None else None,
            rotated.data_ptr(), activated.data_ptr(), output.data_ptr(), output_type, mul1,
            stream.cuda_stream,
        )
    if error is not None:
        raise RuntimeError(f"Grouped EXL3 prefill CUDA launch failed: {error.decode()}")
    return output
