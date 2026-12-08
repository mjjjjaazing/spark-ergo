#!/usr/bin/env python3
"""Build, verify and time grouped_prefill_fp8_v2 against v1 on one SM121 GPU (run inside the spark-ergo image).

    python3 scripts/bench_grouped_prefill_v2.py --build-only           # nvcc + ptxas -v register/spill report
    python3 scripts/bench_grouped_prefill_v2.py --rows 2048 4096       # build, parity, interleaved timing
    python3 scripts/bench_grouped_prefill_v2.py --layer-file <tp4 rank-local layer-005.safetensors> --rows 4096

Parity is bit-exact by design (every v2 option keeps each route's arithmetic), so the report gives `bit_exact`
plus max_abs / mean_abs / cosine of the dequantized packs. Timing alternates candidates 0/1/0/1 with CUDA events.
Everything above `# ---- GPU ----` is pure Python so tests/test_grouped_prefill_v2.py can import it without torch.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[1]
CSRC = REPO / "spark_ergo" / "csrc"
V2_SRC = CSRC / "grouped_prefill_fp8_v2.cu"
DEFAULT_V2_LIB = Path("/tmp/libgrouped_prefill_fp8_v2.so")
V1_LIB_CANDIDATES = (CSRC / "libgrouped_prefill_fp8.so", Path("/opt/spark-ergo/spark_ergo/csrc/libgrouped_prefill_fp8.so"))
EXL3_EXT = Path("/opt/exllamav3/exllamav3/exllamav3_ext")

# grouped_prefill_fp8_v2.cu V2Flags / V2Stages.
SHARED_UP_SUH, EVICT_FIRST, BLOCK_K64, BALANCED = 1, 2, 4, 8
STAGE_PREP, STAGE_ROT, STAGE_UP, STAGE_DOWN, STAGE_ALL = 1, 2, 4, 8, 15
V1_SEGMENT_ROWS = 128
THREADS = 256
BLOCK_N = 128
SMEM_PER_SM = 100 * 1024  # GB10: 100 KiB shared per SM, 1 KiB reserved per CTA
WORKSPACE_REGIONS = ("sorted_tok", "sorted_slot", "slot_pos", "seg_expert", "seg_start", "seg_len", "counters",
                     "rot_fp8", "rot_scales", "act_fp8", "down_scales")

# name -> (flags without SHARED_UP_SUH, max_rows). SHARED_UP_SUH is added when the layer's up_suh is shared.
VARIANTS = {
    "v2_base": (0, 128),
    "evict": (EVICT_FIRST, 128),
    "evict_k64": (EVICT_FIRST | BLOCK_K64, 128),
    "evict_bal": (EVICT_FIRST | BALANCED, 128),
    "evict_m160": (EVICT_FIRST, 160),
    "evict_m160_bal": (EVICT_FIRST | BALANCED, 160),
    "evict_k64_m160_bal": (EVICT_FIRST | BLOCK_K64 | BALANCED, 160),
}

_P, _I32, _I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
V1_SIGNATURES = {
    "spark_ergo_grouped_prefill_fp8_scatter_b128": ([_P] * 7 + [_I32] * 8 + [_P] * 14 + [_I32] + [_P], ctypes.c_char_p),
}
V2_SIGNATURES = {
    **V1_SIGNATURES,
    "spark_ergo_grouped_prefill_fp8": ([_P] * 5 + [_I32] * 5 + [_P] * 14 + [_I32] * 2 + [_P], ctypes.c_char_p),
    "spark_ergo_pack_bf16_to_fp8_b128": ([_P, _P, _I32, _I32, _I32, _I32, _P], ctypes.c_char_p),
    "spark_ergo_fp8_b128_add_inplace": ([_P, _P, _I32, _I32, _P], ctypes.c_char_p),
    "spark_ergo_fp8_b128_add_to_bf16": ([_P, _P, _P, _I32, _I32, _P], ctypes.c_char_p),
    "spark_ergo_fp8_b128_final_rmsnorm_combine": ([_P] * 7 + [_I32] * 4 + [ctypes.c_float, _P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags": ([_I32], ctypes.c_int),
    "spark_ergo_grouped_prefill_fp8_v2_suh_all_equal": ([_P, _I32, _I32, _P, _P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v2_workspace_bytes": ([_I32] * 7, ctypes.c_int64),
    "spark_ergo_grouped_prefill_fp8_v2_workspace_offsets": ([_I32] * 7 + [_P], None),
    "spark_ergo_grouped_prefill_fp8_tp4_v2": (
        [_P] * 2 + [_I32] * 6 + [_P] * 9 + [_P, _I64] + [_P] + [_I32] * 4 + [_P], ctypes.c_char_p),
    "spark_ergo_grouped_prefill_fp8_v2_kernel_info": ([_I32] * 6 + [_P], ctypes.c_char_p),
}


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def segment_capacity(routes: int, experts: int, max_rows: int) -> int:
    """Grid z bound: one segment per active expert, plus one per further `max_rows` routes (v1 formula)."""
    active = min(routes, experts)
    return active + (routes - active) // max_rows


def segment_rows(count: int, max_rows: int, balanced: bool) -> int:
    """Rows per segment for an expert with `count` routes (mirror of route_prep_block)."""
    if not balanced or count <= 0:
        return max_rows
    return min(max_rows, (ceil_div(count, ceil_div(count, max_rows)) + 15) & ~15)


def segment_plan(counts, max_rows: int = V1_SEGMENT_ROWS, balanced: bool = False) -> list[tuple[int, int, int]]:
    """(expert, first sorted row, rows) per segment, expert-major: the device segment table."""
    plan, row = [], 0
    for expert, count in enumerate(counts):
        if count > 0:
            rows = segment_rows(count, max_rows, balanced)
            plan += [(expert, row + s * rows, min(rows, count - s * rows)) for s in range(ceil_div(count, rows))]
        row += count
    return plan


def stable_route_order(flat_ids, top_k: int, experts: int):
    """(sorted_tok, sorted_slot, slot_pos) of torch.argsort(ids, stable=True) over routes with 0 <= id < experts."""
    order = sorted((i for i, e in enumerate(flat_ids) if 0 <= e < experts), key=lambda i: flat_ids[i])
    slot_pos = [-1] * len(flat_ids)
    for pos, i in enumerate(order):
        slot_pos[i] = pos
    return [i // top_k for i in order], [i % top_k + 1 for i in order], slot_pos


def stages_for(block_k: int) -> int:
    return 3 if block_k == 64 else 5


def proj_smem_bytes(block_k: int, max_rows: int, kb_count: int) -> int:
    """Dynamic SMEM of one projection launch (mirror of proj_smem_bytes in the .cu)."""
    pipe = stages_for(block_k) * (max_rows * block_k + (block_k // 16) * (BLOCK_N // 16) * 64 * 2)
    return pipe + max_rows * (kb_count + 1) * 4


def workspace_layout(rows: int, top_k: int, experts: int, hidden: int, inter: int, max_rows: int, shared: bool):
    """(region byte offsets in WORKSPACE_REGIONS order, total bytes): mirror of carve_workspace."""
    routes = rows * top_k
    cap = segment_capacity(routes, experts, max_rows)
    rot_rows = rows if shared else routes
    sizes = (routes * 4, routes * 4, routes * 4, cap * 4, cap * 4, cap * 4, 64,
             rot_rows * hidden, rot_rows * 4, routes * inter, routes * (inter // 128) * 4)
    offsets, off = [], 0
    for size in sizes:
        offsets.append(off)
        off += (size + 255) & ~255
    return offsets, off


def nvcc_command(src: Path, out: Path, headers: Path, torch_include: Path, verbose: bool = True) -> list[str]:
    """The docker/Dockerfile.exl3-offline nvcc line for grouped_prefill_fp8*.cu, plus ptxas -v (no codegen change)."""
    cmd = ["nvcc", "-O3", "-std=c++17", "-arch=sm_121a", "--expt-relaxed-constexpr", "-Xcompiler=-fPIC", "-shared",
           f"-I{headers}", f"-I{torch_include}", str(src), "-o", str(out)]
    return cmd + ["-Xptxas=-v"] if verbose else cmd


_PTXAS_FUNC = re.compile(r"(?:Compiling entry function|Function properties for) '?([^'\s]+)'?")
_PTXAS_SPILL = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_PTXAS_REGS = re.compile(r"Used (\d+) registers")


def parse_ptxas(text: str) -> dict[str, dict[str, int]]:
    """ptxas -v output -> {mangled function: {stack, spill_stores, spill_loads, regs (entries only)}}."""
    funcs: dict[str, dict[str, int]] = {}
    current = None
    for line in text.splitlines():
        if m := _PTXAS_FUNC.search(line):
            current = m.group(1)
            funcs.setdefault(current, {})
        elif current and (m := _PTXAS_SPILL.search(line)):
            funcs[current].update(stack=int(m.group(1)), spill_stores=int(m.group(2)), spill_loads=int(m.group(3)))
        elif current and (m := _PTXAS_REGS.search(line)):
            funcs[current]["regs"] = int(m.group(1))
    return funcs


def emit(row) -> None:
    print(json.dumps(row, allow_nan=False), flush=True)


def build(out: Path, exl3_ext: Path = EXL3_EXT) -> dict[str, dict[str, int]]:
    """Compile V2_SRC exactly as the Dockerfile builds the v1 library; returns the parsed ptxas report."""
    torch_include = subprocess.run(
        [sys.executable, "-c", "from pathlib import Path; import torch; print(Path(torch.__file__).parent / 'include')"],
        check=True, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        headers = Path(tmp) / "ext"
        shutil.copytree(exl3_ext, headers)
        subprocess.run(["git", "-C", str(headers), "apply", str(CSRC / "exl3-tile-output.patch")], check=True)
        proc = subprocess.run(nvcc_command(V2_SRC, out, headers, Path(torch_include)), capture_output=True, text=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"nvcc failed ({proc.returncode})")
    report = parse_ptxas(proc.stdout + proc.stderr)
    demangle = shutil.which("c++filt")
    for name, info in sorted(report.items()):
        if "regs" in info or info.get("spill_stores") or info.get("spill_loads"):
            pretty = subprocess.run([demangle, name], capture_output=True, text=True).stdout.strip() if demangle else name
            emit({"ptxas": pretty[:200], **info})
    spills = {n: i for n, i in report.items() if i.get("spill_stores") or i.get("spill_loads")}
    emit({"build": str(out), "functions": len(report), "functions_with_spills": len(spills)})
    return report


def load_lib(path: Path, signatures: dict):
    lib = ctypes.CDLL(str(path))
    for name, (argtypes, restype) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = argtypes, restype
    return lib


def check_error(error, what: str) -> None:
    if error is not None:
        raise RuntimeError(f"{what} failed: {error.decode()}")


# ---- GPU ----

def _ptr(t):
    return t.data_ptr() if t is not None else None


def _ptr_table(torch, t):
    return torch.tensor([t[i].data_ptr() for i in range(t.shape[0])], dtype=torch.int64, device=t.device)


def make_weights(torch, args, device, shared_suh: bool) -> dict:
    """Stacked [E, ...] EXL3 projections: a TP4 rank-local layer file, or random trellis like the v1 tests."""
    if args.layer_file:
        from safetensors import safe_open

        prefix = f"layers.{args.layer}.feed_forward"
        with safe_open(args.layer_file, framework="pt", device="cpu") as f:
            experts = sum(1 for k in f.keys() if k.startswith(f"{prefix}.up_proj.") and k.endswith(".trellis"))
            get = lambda proj, part: torch.stack(  # noqa: E731
                [f.get_tensor(f"{prefix}.{proj}.{e}.{part}") for e in range(experts)]).to(device)
            up_tr, up_suh, up_svh = (get("up_proj", p) for p in ("trellis", "suh", "svh"))
            dn_tr, dn_suh, dn_svh = (get("down_proj", p) for p in ("trellis", "suh", "svh"))
        k_up, k_dn = up_tr.shape[-1] // 16, dn_tr.shape[-1] // 16
    else:
        experts, hidden, inter, k_up, k_dn = args.experts, args.hidden, args.inter, 2, 3
        g = torch.Generator(device=device).manual_seed(args.seed)
        up_tr = torch.randint(-32768, 32767, (experts, hidden // 16, inter // 16, 16 * k_up), dtype=torch.int16, device=device, generator=g)
        dn_tr = torch.randint(-32768, 32767, (experts, inter // 16, hidden // 16, 16 * k_dn), dtype=torch.int16, device=device, generator=g)
        up_suh = torch.randn((experts, hidden), dtype=torch.float16, device=device, generator=g) * 0.1
        if shared_suh:
            up_suh = up_suh[:1].expand(experts, hidden).contiguous()
        up_svh = torch.randn((experts, inter), dtype=torch.float16, device=device, generator=g) * 0.1
        dn_suh = torch.randn((experts, inter), dtype=torch.float16, device=device, generator=g) * 0.1
        dn_svh = torch.randn((experts, hidden), dtype=torch.float16, device=device, generator=g) * 0.1
    try:
        from spark_ergo.vllm_plugin.kernels import prepare_safe_moe_up_svh

        up_svh, inv_s2 = prepare_safe_moe_up_svh(up_svh, dn_suh)
    except ImportError:
        inv_s2 = None
    tensors = dict(up_tr=up_tr, up_suh=up_suh, up_svh=up_svh, dn_tr=dn_tr, dn_suh=dn_suh, dn_svh=dn_svh)
    ptrs = [_ptr_table(torch, tensors[k]) for k in ("up_tr", "up_suh", "up_svh")]
    ptrs.insert(3, torch.full((experts,), 2 * k_up, dtype=torch.int32, device=device))
    ptrs += [_ptr_table(torch, tensors[k]) for k in ("dn_tr", "dn_suh", "dn_svh")]
    ptrs.append(torch.full((experts,), 2 * k_dn, dtype=torch.int32, device=device))
    return dict(tensors, inv_s2=inv_s2, ptrs=ptrs, experts=experts, hidden=up_suh.shape[1], inter=up_svh.shape[1],
                k_up=k_up, k_dn=k_dn)


def zipf_topk_ids(torch, rows: int, top_k: int, experts: int, s: float, seed: int, device):
    """Distinct top_k experts per token, expert popularity ~ 1 / rank^s over a random expert order."""
    g = torch.Generator().manual_seed(seed)
    weights = torch.arange(1, experts + 1, dtype=torch.float64).pow(-s)
    probs = torch.empty(experts, dtype=torch.float64)
    probs[torch.randperm(experts, generator=g)] = weights / weights.sum()
    ids = torch.multinomial(probs.float().repeat(rows, 1), top_k, replacement=False, generator=g)
    return ids.to(device=device, dtype=torch.int32)


def suh_shared(torch, lib, w, device) -> bool:
    mismatch = torch.zeros(1, dtype=torch.int32, device=device)
    stream = torch.cuda.current_stream(device).cuda_stream
    check_error(lib.spark_ergo_grouped_prefill_fp8_v2_suh_all_equal(
        w["ptrs"][1].data_ptr(), w["experts"], w["hidden"], mismatch.data_ptr(), stream), "suh_all_equal")
    return int(mismatch.item()) == 0


def v1_route_prep(torch, ids, experts: int):
    """grouped_prefill_fp8_tp4_pack's PyTorch route prep (all_valid=True), verbatim."""
    rows, top_k = ids.shape
    flat = ids.view(-1)
    n = flat.numel()
    order = torch.argsort(flat, stable=True)
    slot_pos = torch.empty_like(flat)
    sorted_eids = flat.index_select(0, order)
    slot_pos.index_copy_(0, order, torch.arange(n, dtype=torch.int32, device=ids.device))
    sorted_tokens = torch.div(order, top_k, rounding_mode="floor").to(torch.int32)
    sorted_slots = ((order % top_k) + 1).to(torch.int32)
    row_ends = torch.searchsorted(sorted_eids, torch.arange(experts, dtype=torch.int32, device=ids.device), right=True)
    counts = torch.diff(row_ends, prepend=row_ends.new_zeros(1))
    segment_ends = ((counts + V1_SEGMENT_ROWS - 1) // V1_SEGMENT_ROWS).cumsum(0)
    return dict(slot_pos=slot_pos, sorted_tokens=sorted_tokens, sorted_slots=sorted_slots, row_ends=row_ends,
                segment_ends=segment_ends, counts=counts, n=n, capacity=segment_capacity(n, experts, V1_SEGMENT_ROWS))


class V1Path:
    """v1 (or the v2 drop-in ABI): PyTorch route prep + spark_ergo_grouped_prefill_fp8_scatter_b128."""

    def __init__(self, torch, lib, w, rows: int, top_k: int):
        n, device = rows * top_k, w["up_tr"].device
        self.torch, self.lib, self.w = torch, lib, w
        self.rot = torch.empty((n, w["hidden"]), dtype=torch.uint8, device=device)
        self.up_scales = torch.empty((n,), dtype=torch.float32, device=device)
        self.act = torch.empty((n, w["inter"]), dtype=torch.uint8, device=device)
        self.down_scales = torch.empty((n, w["inter"] // 128), dtype=torch.float32, device=device)

    def __call__(self, x_bf16, ids, out_pack, mul1: bool = False):
        torch, w = self.torch, self.w
        rows, top_k = ids.shape
        p = v1_route_prep(torch, ids, w["experts"])
        check_error(self.lib.spark_ergo_grouped_prefill_fp8_scatter_b128(
            x_bf16.data_ptr(), ids.data_ptr(), p["slot_pos"].data_ptr(), p["sorted_tokens"].data_ptr(),
            p["sorted_slots"].data_ptr(), p["row_ends"].data_ptr(), p["segment_ends"].data_ptr(),
            rows, top_k, p["n"], p["capacity"], w["experts"], w["hidden"], w["inter"], int(out_pack.shape[1]),
            *(t.data_ptr() for t in w["ptrs"]), _ptr(w["inv_s2"]),
            self.rot.data_ptr(), self.up_scales.data_ptr(), self.act.data_ptr(), self.down_scales.data_ptr(),
            out_pack.data_ptr(), int(mul1), torch.cuda.current_stream().cuda_stream), "v1 scatter_b128")


class V2Path:
    """spark_ergo_grouped_prefill_fp8_tp4_v2 with one workspace per (flags, max_rows)."""

    def __init__(self, torch, lib, w, rows: int, top_k: int, flags: int, max_rows: int):
        self.torch, self.lib, self.w, self.flags, self.max_rows = torch, lib, w, flags, max_rows
        dims = (rows, top_k, w["experts"], w["hidden"], w["inter"], max_rows, flags)
        need = lib.spark_ergo_grouped_prefill_fp8_v2_workspace_bytes(*dims)
        offsets = (ctypes.c_int64 * len(WORKSPACE_REGIONS))()
        lib.spark_ergo_grouped_prefill_fp8_v2_workspace_offsets(*dims, offsets)
        mirror = workspace_layout(*dims[:6], bool(flags & SHARED_UP_SUH))
        if (list(offsets), need) != mirror:
            raise RuntimeError(f"workspace layout mismatch: C {list(offsets)}, {need} vs Python {mirror}")
        self.ws = torch.empty(need, dtype=torch.uint8, device=w["up_tr"].device)
        self.offsets = dict(zip(WORKSPACE_REGIONS, offsets))

    def region(self, name: str, count: int):
        start = self.offsets[name]
        return self.ws[start:start + 4 * count].view(self.torch.int32)

    def __call__(self, x_bf16, ids, out_pack, stage_mask: int = STAGE_ALL, mul1: bool = False):
        torch, w = self.torch, self.w
        rows, top_k = ids.shape
        check_error(self.lib.spark_ergo_grouped_prefill_fp8_tp4_v2(
            x_bf16.data_ptr(), ids.data_ptr(), rows, top_k, w["experts"], w["hidden"], w["inter"],
            int(out_pack.shape[1]), *(t.data_ptr() for t in w["ptrs"]), _ptr(w["inv_s2"]),
            self.ws.data_ptr(), self.ws.numel(), out_pack.data_ptr(), int(mul1), self.flags, self.max_rows,
            stage_mask, torch.cuda.current_stream().cuda_stream), "tp4_v2")


def dequant_pack(torch, pack, hidden: int):
    flat = pack.reshape(-1, pack.shape[-1])
    q = flat[:, :hidden].contiguous().view(torch.float8_e4m3fn).float().view(-1, hidden // 128, 128)
    sc = flat[:, hidden:].contiguous().view(torch.float32).view(-1, hidden // 128, 1)
    return (q * sc).view(*pack.shape[:-1], hidden)


def pack_parity(torch, ref, got, hidden: int, chunk: int = 256) -> dict:
    """Routed slots 1..top_k: bitwise equality, then dequantized max/mean |diff| and cosine (row-chunked)."""
    max_abs, abs_sum, dot, na, nb, count, finite = 0.0, 0.0, 0.0, 0.0, 0.0, 0, True
    for lo in range(0, ref.shape[0], chunk):
        a = dequant_pack(torch, ref[lo:lo + chunk, 1:], hidden).double()
        b = dequant_pack(torch, got[lo:lo + chunk, 1:], hidden).double()
        diff = (a - b).abs()
        finite &= bool(torch.isfinite(b).all())
        max_abs = max(max_abs, float(diff.max()))
        abs_sum += float(diff.sum())
        dot, na, nb = dot + float((a * b).sum()), na + float((a * a).sum()), nb + float((b * b).sum())
        count += diff.numel()
    return {"bit_exact": bool(torch.equal(ref[:, 1:], got[:, 1:])), "max_abs": max_abs,
            "mean_abs": abs_sum / max(count, 1), "cos": dot / max((na * nb) ** 0.5, 1e-30), "finite": finite}


def route_prep_parity(torch, v2: V2Path, ids, experts: int) -> dict:
    """v2 device route prep vs torch.argsort(stable=True) + the Python segment plan: all exact."""
    n = ids.numel()
    ref = v1_route_prep(torch, ids, experts)
    counts = ref["counts"].tolist()
    plan = segment_plan(counts, v2.max_rows, bool(v2.flags & BALANCED))
    segs = len(plan)
    got = {k: v2.region(k, n) for k in ("sorted_tok", "sorted_slot", "slot_pos")}
    table = [v2.region(k, max(segs, 1))[:segs].tolist() for k in ("seg_expert", "seg_start", "seg_len")]
    counters = v2.region("counters", 2).tolist()
    return {
        "sorted_tok": bool(torch.equal(got["sorted_tok"], ref["sorted_tokens"])),
        "sorted_slot": bool(torch.equal(got["sorted_slot"], ref["sorted_slots"])),
        "slot_pos": bool(torch.equal(got["slot_pos"], ref["slot_pos"])),
        "segments": list(zip(*table)) == plan,
        "counters": counters == [segs, n],
        "num_segments": segs,
        "v1_segments": len(segment_plan(counts)),
    }


def time_ms(torch, op, iterations: int) -> float:
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        op()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


def interleaved(torch, ops: dict, iterations: int, repeats: int) -> dict:
    """0/1/0/1: every repeat runs each candidate once, alternating the order. Returns per-candidate median ms."""
    names = list(ops)
    for op in ops.values():
        op()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for r in range(repeats):
        for name in names if r % 2 == 0 else names[::-1]:
            samples[name].append(time_ms(torch, ops[name], iterations))
    return {name: round(median(v), 4) for name, v in samples.items()}


def kernel_report(lib, w) -> list[dict]:
    rows = []
    out = (ctypes.c_int * 6)()
    for max_rows in (128, 160):
        for block_k in (32, 64):
            for is_up in (1, 0):
                check_error(lib.spark_ergo_grouped_prefill_fp8_v2_kernel_info(
                    0, max_rows, block_k, is_up, w["hidden"], w["inter"], out), "kernel_info")
                regs, local, static_smem, max_threads, ctas, smem = list(out)
                rows.append({"kernel": "up" if is_up else "down_scatter", "max_rows": max_rows, "block_k": block_k,
                             "regs": regs, "local_bytes": local, "ctas_per_sm": ctas, "dyn_smem": smem,
                             "ok": local == 0 and ctas >= 2})
    return rows


def bench_rows(torch, args, v1_lib, v2_lib, w, shared: bool, rows: int) -> bool:
    device, top_k, passed = w["up_tr"].device, args.top_k, True
    x = (torch.randn((rows, w["hidden"]), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    ids = zipf_topk_ids(torch, rows, top_k, w["experts"], args.zipf, args.seed + rows, device)
    counts = torch.bincount(ids.view(-1).long(), minlength=w["experts"]).tolist()
    emit({"rows": rows, "routes": rows * top_k, "zipf": args.zipf, "max_count": max(counts),
          "experts_129_160": sum(128 < c <= 160 for c in counts), "experts_161_256": sum(160 < c <= 256 for c in counts),
          "segments": {f"{m}{'_bal' if b else ''}": len(segment_plan(counts, m, b)) for m in (128, 160) for b in (0, 1)}})
    row_bytes = w["hidden"] + w["hidden"] // 32
    new_pack = lambda: torch.zeros((rows, top_k + 1, row_bytes), dtype=torch.uint8, device=device)  # noqa: E731
    variants = {name: (flags | (SHARED_UP_SUH if shared else 0), max_rows) for name, (flags, max_rows) in VARIANTS.items()}
    if shared:
        variants["v2_base_noshare"] = (0, 128)
    v1 = V1Path(torch, v1_lib, w, rows, top_k)
    ref = new_pack()
    v1(x, ids, ref)
    paths = {name: V2Path(torch, v2_lib, w, rows, top_k, f, m) for name, (f, m) in variants.items()}

    # Parity against the v1 pack: device route prep, every v2 variant, and the drop-in ABI.
    for name, path in paths.items():
        got = new_pack()
        path(x, ids, got)
        result = {"rows": rows, "variant": name, "flags": path.flags, "max_rows": path.max_rows,
                  "route_prep": route_prep_parity(torch, path, ids, w["experts"]),
                  "pack": pack_parity(torch, ref, got, w["hidden"])}
        result["pass"] = result["pack"]["bit_exact"] and all(
            v for v in result["route_prep"].values() if isinstance(v, bool))
        passed &= result["pass"]
        emit({"parity": result})
    dropin = V1Path(torch, v2_lib, w, rows, top_k)
    dropin_flags = {"dropin_plain": 0, "dropin_evict": EVICT_FIRST, "dropin_evict_k64": EVICT_FIRST | BLOCK_K64}
    for name, flags in dropin_flags.items():
        v2_lib.spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags(flags)
        got = new_pack()
        dropin(x, ids, got)
        parity = pack_parity(torch, ref, got, w["hidden"])
        passed &= parity["bit_exact"]
        emit({"parity": {"rows": rows, "variant": name, "pack": parity, "pass": parity["bit_exact"]}})
    del got
    if not passed and not args.time_on_failure:
        return passed

    # Timing (stage-only calls reuse the workspace each variant's parity call filled).
    pack, it, rep = new_pack(), args.iterations, args.repeats
    base = paths["v2_base_noshare" if shared else "v2_base"]
    emit({"rows": rows, "timing_ms": "route_prep", **interleaved(torch, {
        "v1_torch": lambda: v1_route_prep(torch, ids, w["experts"]),
        "v2_device": lambda: base(x, ids, pack, STAGE_PREP)}, it, rep)})
    rot = {"v1_per_route": lambda: base(x, ids, pack, STAGE_ROT)}
    if shared:
        rot["v2_shared_suh"] = lambda: paths["v2_base"](x, ids, pack, STAGE_ROT)
        rot["v2_shared_suh_plus_prep"] = lambda: paths["v2_base"](x, ids, pack, STAGE_PREP | STAGE_ROT)
    emit({"rows": rows, "timing_ms": "moe.rot", **interleaved(torch, rot, it, rep)})
    for stage, label in ((STAGE_UP, "moe.up"), (STAGE_DOWN, "moe.down")):
        ops = {name: (lambda p=p, s=stage: p(x, ids, pack, s)) for name, p in paths.items()}
        emit({"rows": rows, "timing_ms": label, **interleaved(torch, ops, it, rep)})

    def run_dropin(flags):
        v2_lib.spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags(flags)
        dropin(x, ids, pack)

    ops = {"v1_total": lambda: v1(x, ids, pack)}
    ops.update({name: (lambda f=f: run_dropin(f)) for name, f in dropin_flags.items()})
    ops.update({name: (lambda p=p: p(x, ids, pack)) for name, p in paths.items()})
    emit({"rows": rows, "timing_ms": "total_moe", **interleaved(torch, ops, it, rep)})
    v2_lib.spark_ergo_grouped_prefill_fp8_v2_set_dropin_flags(EVICT_FIRST)
    return passed


def run(args) -> int:
    import torch

    if torch.cuda.get_device_capability() != (12, 1):
        raise SystemExit("requires an SM121 GPU")
    device = torch.device("cuda")
    v1_lib = load_lib(next(p for p in [args.v1_lib, *V1_LIB_CANDIDATES] if p and p.exists()), V1_SIGNATURES)
    v2_lib = load_lib(args.v2_lib, V2_SIGNATURES)
    passed = True
    for shared_weights in ((True,) if args.layer_file else (True, False)):
        w = make_weights(torch, args, device, shared_weights)
        shared = suh_shared(torch, v2_lib, w, device)
        emit({"weights": str(args.layer_file or "random"), "shared_up_suh": shared, "experts": w["experts"],
              "hidden": w["hidden"], "inter": w["inter"], "k_up": w["k_up"], "k_dn": w["k_dn"],
              "inv_scale_sq": w["inv_s2"] is not None})
        if not args.layer_file and shared != shared_weights:
            raise SystemExit("suh_all_equal disagrees with the generated weights")
        for info in kernel_report(v2_lib, w):
            emit({"kernel_info": info})
            # The v1-tiling kernels must stay spill-free at 2 CTAs/SM; the opt-in variants are reported only.
            if info["max_rows"] == 128 and info["block_k"] == 32:
                passed &= info["ok"]
        for rows in args.rows:
            passed &= bench_rows(torch, args, v1_lib, v2_lib, w, shared, rows)
            torch.cuda.empty_cache()
        del w
    emit({"pass": bool(passed)})
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-only", action="store_true", help="compile + ptxas report, no GPU run")
    parser.add_argument("--no-build", action="store_true", help="reuse an existing --v2-lib")
    parser.add_argument("--v2-lib", type=Path, default=DEFAULT_V2_LIB)
    parser.add_argument("--v1-lib", type=Path, help="default: spark_ergo/csrc or /opt/spark-ergo build")
    parser.add_argument("--exl3-ext", type=Path, default=EXL3_EXT)
    parser.add_argument("--layer-file", type=Path, help="TP4 rank-local layer safetensors (default: random weights)")
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--rows", type=int, nargs="+", default=(2048, 4096), help="tokens per micro-chunk")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--inter", type=int, default=1024, help="TP4 rank-local intermediate size")
    parser.add_argument("--zipf", type=float, default=0.5, help="expert popularity skew exponent")
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--time-on-failure", action="store_true")
    args = parser.parse_args(argv)
    if not args.no_build:
        build(args.v2_lib, args.exl3_ext)
    if args.build_only:
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
