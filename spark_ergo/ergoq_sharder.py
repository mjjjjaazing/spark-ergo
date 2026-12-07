"""Zero-copy streaming EP4 safetensors shard splitter for `ergoq-1` EXL3 checkpoints.

Splits `layer-NNN.safetensors` (256 routed experts per MoE layer) into 4 disjoint rank
directories (`rank-0`..`rank-3`) holding 64 local experts per rank plus shared/dense/attention
tensors and `top.safetensors`, using pure-Python raw byte slicing (zero PyTorch/RAM bloat).
"""

from __future__ import annotations

import json
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPERT_TENSOR_RE = re.compile(
    r"^(?:layers\.\d+\.)?feed_forward\.(?:up_proj|down_proj)\.(\d+)\."
)
COPY_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming buffer


@dataclass(frozen=True)
class ShardStats:
    source_files: int
    total_input_bytes: int
    per_rank_bytes: list[int]
    experts_per_rank: list[int]


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return (header_dict, data_start_offset) for a safetensors file."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header: {path}")
        header = json.loads(header_bytes.decode("utf-8"))
    return header, 8 + header_len


def classify_tensor_ranks(tensor_name: str, tp_size: int, num_experts: int) -> list[int]:
    """Return which ranks should receive `tensor_name` under EP=tp_size."""
    m = EXPERT_TENSOR_RE.match(tensor_name)
    if not m:
        return list(range(tp_size))
    expert_id = int(m.group(1))
    if not (0 <= expert_id < num_experts):
        raise ValueError(f"Expert id {expert_id} out of range [0, {num_experts}) in {tensor_name}")
    per_rank = num_experts // tp_size
    return [expert_id // per_rank]


def split_safetensors_file(
    src_path: Path,
    rank_out_paths: list[Path],
    tp_size: int = 4,
    num_experts: int = 256,
) -> list[int]:
    """Stream-split one `layer-NNN.safetensors` file into `tp_size` rank files.

    Returns list of output byte sizes per rank.
    """
    if len(rank_out_paths) != tp_size:
        raise ValueError(f"Expected {tp_size} output paths, got {len(rank_out_paths)}")

    header, data_start = read_safetensors_header(src_path)
    metadata = header.get("__metadata__")

    # Partition tensor keys per rank preserving deterministic sorted order.
    per_rank_keys: list[list[str]] = [[] for _ in range(tp_size)]
    for key in sorted(k for k in header if k != "__metadata__"):
        for r in classify_tensor_ranks(key, tp_size=tp_size, num_experts=num_experts):
            per_rank_keys[r].append(key)

    out_sizes: list[int] = []
    with src_path.open("rb") as src_fh:
        for r in range(tp_size):
            out_path = rank_out_paths[r]
            out_path.parent.mkdir(parents=True, exist_ok=True)

            new_header: dict[str, Any] = {}
            if metadata is not None:
                new_header["__metadata__"] = dict(metadata)
            new_header.setdefault("__metadata__", {})
            new_header["__metadata__"]["spark_ergo_ep_rank"] = str(r)
            new_header["__metadata__"]["spark_ergo_ep_world"] = str(tp_size)

            cursor = 0
            copy_spans: list[tuple[int, int]] = []
            for key in per_rank_keys[r]:
                meta = header[key]
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                length = end - start
                new_header[key] = {
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "data_offsets": [cursor, cursor + length],
                }
                copy_spans.append((data_start + start, length))
                cursor += length

            header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
            with out_path.open("wb") as out_fh:
                out_fh.write(struct.pack("<Q", len(header_bytes)))
                out_fh.write(header_bytes)
                for src_offset, length in copy_spans:
                    src_fh.seek(src_offset)
                    remaining = length
                    while remaining > 0:
                        chunk = src_fh.read(min(COPY_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise IOError(f"Unexpected EOF reading {src_path} at offset {src_offset}")
                        out_fh.write(chunk)
                        remaining -= len(chunk)
            out_sizes.append(8 + len(header_bytes) + cursor)

    return out_sizes


def shard_ergoq_checkpoint(
    src_dir: Path,
    out_root: Path,
    tp_size: int = 4,
    num_experts: int = 256,
) -> ShardStats:
    """Shard a complete `ergoq-1` checkpoint directory into `out_root/rank-{0..tp_size-1}`."""
    rank_dirs = [out_root / f"rank-{r}" for r in range(tp_size)]
    for d in rank_dirs:
        d.mkdir(parents=True, exist_ok=True)

    per_rank_bytes = [0] * tp_size
    total_in = 0
    file_count = 0

    for entry in sorted(src_dir.iterdir()):
        if entry.is_dir():
            continue
        file_count += 1
        total_in += entry.stat().st_size

        if entry.name.startswith("layer-") and entry.name.endswith(".safetensors"):
            out_paths = [d / entry.name for d in rank_dirs]
            sizes = split_safetensors_file(entry, out_paths, tp_size=tp_size, num_experts=num_experts)
            for r, sz in enumerate(sizes):
                per_rank_bytes[r] += sz
        else:
            # Replicate top.safetensors, config.json, tokenizer/chat_template, etc.
            for r, d in enumerate(rank_dirs):
                dst = d / entry.name
                shutil.copy2(entry, dst)
                per_rank_bytes[r] += dst.stat().st_size

    per_rank_experts = [num_experts // tp_size] * tp_size
    return ShardStats(
        source_files=file_count,
        total_input_bytes=total_in,
        per_rank_bytes=per_rank_bytes,
        experts_per_rank=per_rank_experts,
    )
