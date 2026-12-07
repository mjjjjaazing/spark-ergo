"""Exact TP4/EP4 Hadamard-aligned slicing and `ergoq-1` EXL3 quantization config/methods for Amazon Ergo."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from spark_ergo.vllm_plugin.kernels import HAD_BLOCK, TILE

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_ERGOQ_EXPERT_KEY_RE = re.compile(
    r"^layers\.(\d+)\.feed_forward\.(up_proj|down_proj)\.(\d+)\.(trellis|suh|svh|mul1|mcg)$"
)
_MIA_EXPERT_KEY_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(up_proj|down_proj)\.(trellis|suh|svh|mul1|mcg)$"
)
_ERGOQ_LINEAR_KEY_RE = re.compile(
    r"^(output|layers\.\d+\.(?:attention\.(?:wqkv|wo)|feed_forward\.(?:up|down|shared_up_proj|shared_down_proj)))\.(trellis|suh|svh|mul1)$"
)


@dataclass(frozen=True)
class ErgoqSliceSpec:
    """Slice ranges along trellis `(in_tiles, out_tiles, 16*K)` and `suh`/`svh` vectors."""

    in_tile_start: int
    in_tile_end: int
    out_tile_start: int
    out_tile_end: int
    in_start: int
    in_end: int
    out_start: int
    out_end: int


@dataclass(frozen=True)
class ErgoqCheckpointKey:
    """Parsed representation of one tensor key inside an `ergoq-1` safetensors file."""

    kind: str
    checkpoint_name: str
    module_prefix: str | None = None
    field: str | None = None  # "trellis" | "suh" | "svh" | "mul1" | "mcg"
    layer_id: int | None = None
    proj: str | None = None  # "up_proj" | "down_proj"
    expert_id: int | None = None


def _check_had_aligned(dim: int, tp_size: int, label: str) -> int:
    if dim % tp_size != 0:
        raise ValueError(f"{label}={dim} not divisible by tp_size={tp_size}")
    shard = dim // tp_size
    if shard % HAD_BLOCK != 0:
        raise ValueError(f"{label} shard={shard} not a multiple of HAD_BLOCK={HAD_BLOCK}")
    return shard


def column_parallel_slice(in_features: int, out_features: int, tp_rank: int, tp_size: int) -> ErgoqSliceSpec:
    """Slice output columns across TP ranks on exact 128-element Hadamard block boundaries."""
    shard = _check_had_aligned(out_features, tp_size, "out_features")
    out_s = tp_rank * shard
    out_e = out_s + shard
    return ErgoqSliceSpec(
        in_tile_start=0,
        in_tile_end=in_features // TILE,
        out_tile_start=out_s // TILE,
        out_tile_end=out_e // TILE,
        in_start=0,
        in_end=in_features,
        out_start=out_s,
        out_end=out_e,
    )


def row_parallel_slice(in_features: int, out_features: int, tp_rank: int, tp_size: int) -> ErgoqSliceSpec:
    """Slice input rows across TP ranks on exact 128-element Hadamard block boundaries."""
    shard = _check_had_aligned(in_features, tp_size, "in_features")
    in_s = tp_rank * shard
    in_e = in_s + shard
    return ErgoqSliceSpec(
        in_tile_start=in_s // TILE,
        in_tile_end=in_e // TILE,
        out_tile_start=0,
        out_tile_end=out_features // TILE,
        in_start=in_s,
        in_end=in_e,
        out_start=0,
        out_end=out_features,
    )


def qkv_parallel_slices(
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[ErgoqSliceSpec, ErgoqSliceSpec, ErgoqSliceSpec]:
    """Return exact (Q, K, V) column-parallel slices inside Ergo's fused `wqkv` EXL3 matrix.

    For Ergo (64Q / 8KV / head_dim=128) on TP4:
      Q = 8192 -> 2048/rank (16 Hadamard blocks)
      K = 1024 ->  256/rank ( 2 Hadamard blocks)
      V = 1024 ->  256/rank ( 2 Hadamard blocks)
    Every partition lands cleanly on a 128-point Hadamard boundary, so slicing the
    packed trellis and `svh` preserves the exact quantized linear map.
    """
    q_total = num_heads * head_dim
    kv_total = num_kv_heads * head_dim
    q_shard = _check_had_aligned(q_total, tp_size, "q_total")
    kv_shard = _check_had_aligned(kv_total, tp_size, "kv_total")

    q_s = tp_rank * q_shard
    k_s = q_total + tp_rank * kv_shard
    v_s = q_total + kv_total + tp_rank * kv_shard

    def _mk(s: int, width: int) -> ErgoqSliceSpec:
        return ErgoqSliceSpec(
            in_tile_start=0,
            in_tile_end=hidden_size // TILE,
            out_tile_start=s // TILE,
            out_tile_end=(s + width) // TILE,
            in_start=0,
            in_end=hidden_size,
            out_start=s,
            out_end=s + width,
        )

    return _mk(q_s, q_shard), _mk(k_s, kv_shard), _mk(v_s, kv_shard)


def slice_tensor_for_spec(tensor: Any, field: str, spec: ErgoqSliceSpec) -> Any:
    """Slice a single EXL3 tensor (`trellis`, `suh`, or `svh`) according to `spec`."""
    if field == "trellis":
        return tensor[
            spec.in_tile_start : spec.in_tile_end,
            spec.out_tile_start : spec.out_tile_end,
            :,
        ].contiguous()
    if field == "suh":
        return tensor[spec.in_start : spec.in_end].contiguous()
    if field == "svh":
        return tensor[spec.out_start : spec.out_end].contiguous()
    raise ValueError(f"Unsupported EXL3 field for slicing: {field!r}")


def slice_qkv_tensor_for_specs(
    tensor: Any,
    field: str,
    specs: tuple[ErgoqSliceSpec, ErgoqSliceSpec, ErgoqSliceSpec],
) -> Any:
    """Slice and concatenate Q/K/V partitions of an EXL3 `wqkv` tensor."""
    import torch

    if field == "suh":
        return tensor[specs[0].in_start : specs[0].in_end].contiguous()
    if field == "svh":
        parts = [tensor[s.out_start : s.out_end] for s in specs]
        return torch.cat(parts, dim=0).contiguous()
    if field == "trellis":
        parts = [
            tensor[s.in_tile_start : s.in_tile_end, s.out_tile_start : s.out_tile_end, :]
            for s in specs
        ]
        return torch.cat(parts, dim=1).contiguous()
    raise ValueError(f"Unsupported EXL3 QKV field: {field!r}")


def extract_layer_index(prefix: str) -> int | None:
    m = _LAYER_IDX_RE.search(prefix)
    return int(m.group(1)) if m else None


def resolve_bits_for_prefix(parsed_cfg: dict[str, Any], prefix: str) -> int:
    """Resolve EXL3 bit-width `K` for a linear/LM-head module prefix from `ergoq-1` widths."""
    widths = parsed_cfg.get("widths", {})
    if prefix == "lm_head" or prefix.endswith(".lm_head") or prefix == "output":
        return int(widths.get("head", parsed_cfg.get("head_bits", 6)))
    layer_id = extract_layer_index(prefix)
    dense_widths = widths.get("dense")
    if layer_id is not None and isinstance(dense_widths, list) and layer_id < len(dense_widths):
        return int(dense_widths[layer_id])
    return int(round(float(parsed_cfg.get("bits_per_weight", 5))))


def resolve_moe_bits_for_prefix(parsed_cfg: dict[str, Any], prefix: str) -> tuple[int, int]:
    """Resolve `(k_up, k_down)` EXL3 bit-widths for a routed MoE layer."""
    widths = parsed_cfg.get("widths", {})
    layer_id = extract_layer_index(prefix)
    up_list = widths.get("expert_up")
    down_list = widths.get("expert_down")
    if (
        layer_id is not None
        and isinstance(up_list, list)
        and isinstance(down_list, list)
        and layer_id < len(up_list)
        and layer_id < len(down_list)
    ):
        return int(up_list[layer_id]), int(down_list[layer_id])
    default_k = int(round(float(parsed_cfg.get("expert_bpw", parsed_cfg.get("bits_per_weight", 3)))))
    projection_bits = parsed_cfg.get("bits_per_projection", {})
    return int(projection_bits.get("up_proj", default_k)), int(projection_bits.get("down_proj", default_k))


def parse_ergoq_checkpoint_key(checkpoint_name: str) -> ErgoqCheckpointKey:
    """Classify one tensor name from an ergoq-1 or Mia EXL3 checkpoint."""
    legacy = _ERGOQ_EXPERT_KEY_RE.fullmatch(checkpoint_name)
    mia = _MIA_EXPERT_KEY_RE.fullmatch(checkpoint_name) if legacy is None else None
    if legacy is not None or mia is not None:
        if legacy is not None:
            layer, proj, expert, field = legacy.groups()
        else:
            assert mia is not None
            layer, expert, proj, field = mia.groups()
        layer_id = int(layer)
        metadata = field in ("mcg", "mul1")
        return ErgoqCheckpointKey(
            kind=f"exl3_meta_{field}" if metadata else "exl3_expert",
            checkpoint_name=checkpoint_name,
            module_prefix=None if metadata else f"model.layers.{layer_id}.feed_forward.experts.routed_experts",
            field=field,
            layer_id=layer_id,
            proj=proj,
            expert_id=int(expert),
        )

    m_lin = _ERGOQ_LINEAR_KEY_RE.fullmatch(checkpoint_name)
    if m_lin is not None:
        stem = m_lin.group(1)
        field = m_lin.group(2)
        if field == "mul1":
            return ErgoqCheckpointKey(
                kind="exl3_meta_mul1",
                checkpoint_name=checkpoint_name,
                module_prefix="lm_head" if stem == "output" else f"model.{stem}",
                field=field,
            )
        if stem == "output":
            return ErgoqCheckpointKey(
                kind="exl3_lm_head",
                checkpoint_name=checkpoint_name,
                module_prefix="lm_head",
                field=field,
            )
        return ErgoqCheckpointKey(
            kind="exl3_linear",
            checkpoint_name=checkpoint_name,
            module_prefix=f"model.{stem}",
            field=field,
            layer_id=extract_layer_index(stem),
        )

    return ErgoqCheckpointKey(kind="unquantized", checkpoint_name=checkpoint_name)


def parse_ergoq_quant_config(quant_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an EXL3 quantization_config from config.json."""
    if quant_cfg.get("quant_method") != "exl3":
        raise ValueError(f"Expected quant_method='exl3', got {quant_cfg.get('quant_method')!r}")
    codebook = quant_cfg.get("codebook", "mul1")
    if codebook not in ("mul1", "mcg"):
        raise ValueError(f"Unsupported EXL3 codebook: {codebook!r}")
    scope = quant_cfg.get("quantized_scope", "all")
    if scope not in ("all", "routed_experts_only"):
        raise ValueError(f"Unsupported EXL3 quantized_scope: {scope!r}")
    bpw = float(quant_cfg.get("bits_per_weight", 3.0))
    return {
        "layout": quant_cfg.get("layout", "ergoq-1"),
        "codebook": codebook,
        "mul1": codebook == "mul1",
        "mcg": codebook == "mcg",
        "bits_per_weight": bpw,
        "quantized_scope": scope,
        "expert_bpw": float(quant_cfg.get("expert_bpw", bpw)),
        "bits_per_projection": {
            projection: int(bits)
            for projection, bits in quant_cfg.get("bits_per_projection", {}).items()
        },
        "head_bits": int(quant_cfg.get("head_bits", 6)),
        "widths": dict(quant_cfg.get("widths", {})),
    }


def resolve_dspark_exl3_bits(exl3_cfg: dict[str, Any], prefix: str) -> int | None:
    """Map a DSpark module prefix to its EXL3 bit-width (or None if BF16 unquantized)."""
    if prefix.endswith("qkv_proj"):
        return int(exl3_cfg["qkv"]) if "qkv" in exl3_cfg else None
    if prefix.endswith("o_proj"):
        return int(exl3_cfg["o"]) if "o" in exl3_cfg else None
    if prefix.endswith("gate_proj"):
        return int(exl3_cfg["gate"]) if "gate" in exl3_cfg else None
    if prefix.endswith("up_proj"):
        return int(exl3_cfg["up"]) if "up" in exl3_cfg else None
    if prefix.endswith("down_proj"):
        return int(exl3_cfg["down"]) if "down" in exl3_cfg else None
    if prefix == "fc" or prefix.endswith(".fc"):
        return int(exl3_cfg["fc"]) if "fc" in exl3_cfg else None
    if prefix == "lm_head" or prefix.endswith(".lm_head"):
        return int(exl3_cfg["head"]) if "head" in exl3_cfg else None
    return None


def d2t_to_offsets(values: list[int]) -> list[int]:
    """Convert strictly ascending absolute target IDs (`d2t[i] = target_id`) to vLLM offsets."""
    if len(values) >= 2 and all(values[i + 1] > values[i] for i in range(len(values) - 1)):
        return [v - i for i, v in enumerate(values)]
    return list(values)


def register_ergo_exl3_quant() -> None:
    """Register top-level picklable `exl3` quantization config and methods with vLLM."""
    try:
        from spark_ergo.vllm_plugin.ergo_exl3_quant import ensure_registered
    except Exception:
        return
    ensure_registered()
