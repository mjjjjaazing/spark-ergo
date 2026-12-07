"""Unit tests for the zero-copy streaming `ergoq-1` EP4 safetensors shard splitter."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from spark_ergo.ergoq_sharder import (
    classify_tensor_ranks,
    read_safetensors_header,
    shard_ergoq_checkpoint,
)


def _write_mock_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    cursor = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + len(payload)],
        }
        cursor += len(payload)
        chunks.append(payload)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for c in chunks:
            fh.write(c)


def _read_tensor_bytes(path: Path, name: str) -> bytes:
    header, data_start = read_safetensors_header(path)
    start, end = header[name]["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + start)
        return fh.read(end - start)


class TestErgoqSharder(unittest.TestCase):
    def test_classify_tensor_ranks_ep4(self) -> None:
        self.assertEqual(classify_tensor_ranks("attention.wqkv.trellis", 4, 256), [0, 1, 2, 3])
        self.assertEqual(classify_tensor_ranks("feed_forward.up_proj.0.trellis", 4, 256), [0])
        self.assertEqual(classify_tensor_ranks("feed_forward.down_proj.63.svh", 4, 256), [0])
        self.assertEqual(classify_tensor_ranks("feed_forward.up_proj.64.trellis", 4, 256), [1])
        self.assertEqual(classify_tensor_ranks("feed_forward.down_proj.255.trellis", 4, 256), [3])

    def test_shard_ergoq_checkpoint_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            out = Path(tmp) / "out"
            src.mkdir()

            (src / "config.json").write_text('{"model_type":"ergo","num_experts":8}\n', encoding="utf-8")
            _write_mock_safetensors(
                src / "top.safetensors",
                {"embed_tokens.weight": ("F32", [4], b"\x01\x02\x03\x04" * 4)},
            )
            layer_tensors: dict[str, tuple[str, list[int], bytes]] = {
                "attention.wqkv.trellis": ("I16", [8], b"\xaa\xbb" * 8),
                "feed_forward.shared_up_proj.trellis": ("I16", [8], b"\xcc\xdd" * 8),
            }
            for e in range(8):
                layer_tensors[f"feed_forward.up_proj.{e}.trellis"] = ("I16", [4], bytes([e] * 8))
                layer_tensors[f"feed_forward.down_proj.{e}.suh"] = ("F16", [2], bytes([100 + e] * 4))
            _write_mock_safetensors(src / "layer-001.safetensors", layer_tensors)

            stats = shard_ergoq_checkpoint(src, out, tp_size=4, num_experts=8)
            self.assertEqual(stats.source_files, 3)
            self.assertEqual(stats.experts_per_rank, [2, 2, 2, 2])

            for r in range(4):
                r_layer = out / f"rank-{r}" / "layer-001.safetensors"
                header, _ = read_safetensors_header(r_layer)
                self.assertIn("attention.wqkv.trellis", header)
                self.assertEqual(_read_tensor_bytes(r_layer, "attention.wqkv.trellis"), b"\xaa\xbb" * 8)
                for e in range(8):
                    key = f"feed_forward.up_proj.{e}.trellis"
                    if r * 2 <= e < (r + 1) * 2:
                        self.assertIn(key, header)
                        self.assertEqual(_read_tensor_bytes(r_layer, key), bytes([e] * 8))
                    else:
                        self.assertNotIn(key, header)


if __name__ == "__main__":
    unittest.main()
