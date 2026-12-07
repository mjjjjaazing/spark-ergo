#!/usr/bin/env python3
"""Stream-shard an ergoq-1 or Mia EXL3 checkpoint into TP-balanced rank directories.

Each rank receives ALL 256 routed experts sliced on exact 128-element Hadamard block
boundaries (`up_proj` column-parallel `[512, 64, 16*k_up]`, `down_proj` row-parallel
`[64, 512, 16*k_down]`), plus non-expert weights, `top.safetensors`, `config.json`,
and tokenizer metadata. Mia stores non-experts in separate model-dense shards.
Eliminates EP4 straggler variance and routes 100% of MoE
collectives over the single TP group (`SparknetOneShotAllReduce`).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Any, BinaryIO

import torch

from spark_ergo.vllm_plugin.ergoq_loader import (
    ErgoqSliceSpec,
    column_parallel_slice,
    parse_ergoq_checkpoint_key,
    row_parallel_slice,
    slice_tensor_for_spec,
)
from spark_ergo.vllm_plugin.kernels import HAD_BLOCK

_ST_TO_TORCH: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_TORCH_TO_ST: dict[torch.dtype, str] = {v: k for k, v in _ST_TO_TORCH.items()}


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    advise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is not None and flag is not None:
        try:
            advise(fd, offset, length, flag)
        except OSError:
            pass


def _pread_exact(fd: int, size: int, offset: int) -> bytearray:
    buf = bytearray(size)
    mv = memoryview(buf)
    done = 0
    while done < size:
        n = os.preadv(fd, [mv[done : min(done + (64 << 20), size)]], offset + done)
        if n <= 0:
            raise EOFError(f"Unexpected EOF at offset {offset + done}")
        done += n
    return buf


def _write_header(out: BinaryIO, header: dict[str, Any]) -> None:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    out.write(struct.pack("<Q", len(raw)))
    out.write(raw)


def _tensor_bytes(tensor: torch.Tensor) -> memoryview:
    return memoryview(tensor.contiguous().cpu().reshape(-1).view(torch.uint8).numpy())


def _write_safetensors(path: Path, tensors: list[tuple[str, torch.Tensor]], metadata: dict[str, Any] | None) -> None:
    header: dict[str, Any] = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for name, tensor in tensors:
        end = offset + tensor.numel() * tensor.element_size()
        header[name] = {
            "dtype": _TORCH_TO_ST[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        offset = end
    tmp_path = path.with_suffix(".safetensors.tmp")
    with tmp_path.open("wb") as out:
        _write_header(out, header)
        for _, tensor in tensors:
            out.write(_tensor_bytes(tensor))
    tmp_path.replace(path)


def _slice_shape(field: str, spec: ErgoqSliceSpec, shape: list[int]) -> list[int]:
    if field == "trellis":
        return [
            spec.in_tile_end - spec.in_tile_start,
            spec.out_tile_end - spec.out_tile_start,
            shape[2],
        ]
    if field == "suh":
        return [spec.in_end - spec.in_start]
    return [spec.out_end - spec.out_start]


def shard_layer_file(
    src_path: Path,
    dst_path: Path,
    *,
    rank: int,
    tp_size: int,
    hidden_size: int,
    moe_inter: int,
) -> tuple[int, int]:
    """Slice one expert file for TP rank `rank` of `tp_size`."""
    fd = os.open(str(src_path), os.O_RDONLY)
    try:
        hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hdr_len, 8).decode("utf-8"))
        data_base = 8 + hdr_len
        metadata = hdr.get("__metadata__")

        up_spec = column_parallel_slice(hidden_size, moe_inter, rank, tp_size)
        down_spec = row_parallel_slice(moe_inter, hidden_size, rank, tp_size)

        entries = sorted(
            (
                (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]), name, meta)
                for name, meta in hdr.items()
                if name != "__metadata__"
            ),
            key=lambda x: x[0],
        )

        out_header: dict[str, Any] = {"__metadata__": metadata} if metadata else {}
        slices: dict[str, tuple[str, ErgoqSliceSpec]] = {}
        in_bytes = out_bytes = 0
        for start, end, name, meta in entries:
            parsed = parse_ergoq_checkpoint_key(name)
            nbytes = end - start
            shape = meta["shape"]
            in_bytes += nbytes
            if parsed.kind == "exl3_expert":
                assert parsed.field is not None
                spec = up_spec if parsed.proj == "up_proj" else down_spec
                slices[name] = (parsed.field, spec)
                shape = _slice_shape(parsed.field, spec, shape)
                dtype = _ST_TO_TORCH[meta["dtype"]]
                nbytes = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
            out_header[name] = {
                "dtype": meta["dtype"],
                "shape": shape,
                "data_offsets": [out_bytes, out_bytes + nbytes],
            }
            out_bytes += nbytes

        tmp_path = dst_path.with_suffix(".safetensors.tmp")
        with tmp_path.open("wb") as out:
            _write_header(out, out_header)
            i = 0
            slab_cap = 64 << 20
            while i < len(entries):
                slab_start, slab_end = entries[i][:2]
                j = i + 1
                while j < len(entries) and entries[j][1] - slab_start <= slab_cap:
                    slab_end = entries[j][1]
                    j += 1
                span = slab_end - slab_start
                offset = data_base + slab_start
                buf = memoryview(_pread_exact(fd, span, offset)) if span else memoryview(b"")
                if span:
                    _fadvise_dontneed(fd, offset, span)

                for start, end, name, meta in entries[i:j]:
                    raw = buf[start - slab_start : end - slab_start]
                    if name in slices:
                        field, spec = slices[name]
                        tensor = torch.frombuffer(raw, dtype=_ST_TO_TORCH[meta["dtype"]]).view(meta["shape"])
                        raw = _tensor_bytes(slice_tensor_for_spec(tensor, field, spec))
                    out.write(raw)
                i = j

            out.flush()
            os.fdatasync(out.fileno())
            _fadvise_dontneed(out.fileno())
        tmp_path.replace(dst_path)
    finally:
        _fadvise_dontneed(fd)
        os.close(fd)

    return in_bytes, out_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a TP-sharded Ergo EXL3 rank directory.")
    parser.add_argument("--src", required=True, help="Unsharded Ergo EXL3 checkpoint directory")
    parser.add_argument("--dst", required=True, help="Output directory for this TP rank")
    parser.add_argument("--rank", required=True, type=int, help="TP rank (0..tp_size-1)")
    parser.add_argument("--tp-size", type=int, default=4, help="TP world size (default: 4)")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    hidden_size = int(cfg["hidden_size"])
    moe_inter = int(cfg["moe_intermediate_size"])
    if not 0 <= args.rank < args.tp_size:
        parser.error("--rank must be within the TP world size")
    if moe_inter % (args.tp_size * HAD_BLOCK):
        parser.error(f"moe_inter={moe_inter} / tp={args.tp_size} not Hadamard-aligned")
    marker = "spark_ergo_tp_shard.json"
    if (src / marker).exists():
        parser.error("--src must be an unsharded checkpoint")

    dense_files = set(src.glob("model-dense-*.safetensors"))
    layer_files = sorted(src.glob("model-experts-*.safetensors" if dense_files else "layer-*.safetensors"))
    if not layer_files:
        parser.error("--src has no Ergo EXL3 expert shards")
    layer_file_set = set(layer_files)
    dst.mkdir(parents=True, exist_ok=True)
    shard_meta = {
        "mode": "tp_moe",
        "tp_rank": args.rank,
        "tp_size": args.tp_size,
        "moe_intermediate_size_local": moe_inter // args.tp_size,
    }
    if (dst / marker).is_file() and json.loads((dst / marker).read_text()) != shard_meta:
        parser.error("--dst already belongs to a different TP shard")

    # Keep dense tensors byte-identical and share disk blocks where possible.
    for item in sorted(src.iterdir()):
        if item.is_dir() or item in layer_file_set:
            continue
        target = dst / item.name
        if target.is_file() and target.stat().st_size == item.stat().st_size:
            continue
        if item in dense_files and not target.exists():
            try:
                os.link(item, target)
                continue
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
        pending = target.with_name(target.name + ".tmp")
        shutil.copy2(item, pending)
        pending.replace(target)

    t0 = time.perf_counter()
    total_in = 0
    total_out = 0
    for idx, lf in enumerate(layer_files, 1):
        out_file = dst / lf.name
        if out_file.is_file() and out_file.stat().st_size > 0:
            continue
        ib, ob = shard_layer_file(
            lf,
            out_file,
            rank=args.rank,
            tp_size=args.tp_size,
            hidden_size=hidden_size,
            moe_inter=moe_inter,
        )
        total_in += ib
        total_out += ob
        if idx % 8 == 0 or idx == len(layer_files):
            dt = time.perf_counter() - t0
            print(
                f"[shard-tp4 rank={args.rank}] {idx}/{len(layer_files)} shards "
                f"({total_out / (1 << 30):.1f} GiB written in {dt:.1f}s)",
                flush=True,
            )

    pending = dst / (marker + ".tmp")
    pending.write_text(json.dumps(shard_meta, indent=2) + "\n", encoding="utf-8")
    pending.replace(dst / marker)
    print(
        f"[shard-tp4 rank={args.rank}] DONE in {time.perf_counter() - t0:.1f}s "
        f"(in={total_in / (1 << 30):.1f} GiB -> out={total_out / (1 << 30):.1f} GiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
