"""`ErgoDSparkExl3ForCausalLM`: EXL3 DSpark draft model loader for Amazon Ergo in vLLM.

Supports `HawkBearPig/Ergo-dspark-EXL3-4bit-english-code` and
`HawkBearPig/Ergo-dspark-EXL3-4bit` (`mul1` EXL3 4-bit layers + 6-bit `fc` tap
projection + optional 4-bit pruned 152,064-token `draft_head` with `d2t` remap,
BF16 Markov head, and BF16 confidence head).
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
import os
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
from vllm.model_executor.models.utils import maybe_prefix

from spark_ergo.vllm_plugin.ergo_exl3_quant import ErgoExl3LinearMethod
from spark_ergo.vllm_plugin.ergoq_loader import (
    column_parallel_slice,
    qkv_parallel_slices,
    row_parallel_slice,
    slice_qkv_tensor_for_specs,
    slice_tensor_for_spec,
)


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


def convert_absolute_d2t_to_offsets(d2t: torch.Tensor) -> torch.Tensor:
    """Convert absolute ascending target IDs (`d2t[i] = target_id`) to vLLM offsets.

    vLLM's `Qwen3DSparkForCausalLM` and `DSparkSpeculator` follow the EAGLE3
    offset convention: `target_id = draft_id + draft_id_to_target_id[draft_id]`.
    `HawkBearPig/Ergo-dspark-EXL3-4bit-english-code` stores absolute target IDs
    in `d2t` (e.g. `[0, 1, 2, ..., 261924]`, strictly increasing). If `d2t` is
    already offsets (e.g. starts with zeros `[0, 0, ...]` or non-increasing),
    return it unchanged as `torch.long`.
    """
    t = d2t.to(torch.long)
    if t.numel() >= 2 and bool((t[1:] > t[:-1]).all()):
        return t - torch.arange(t.shape[0], dtype=torch.long, device=t.device)
    return t


class _DSparkExl3QuantConfig(QuantizationConfig):
    """Internal per-layer EXL3 quantization config for DSpark draft checkpoints."""

    def __init__(
        self,
        exl3_cfg: dict[str, Any],
        input_shifts: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.exl3_cfg = dict(exl3_cfg)
        self.input_shifts = {str(k): int(v) for k, v in (input_shifts or {}).items()}
        self.parsed = {"mul1": True, "mcg": False}
        self._force_dynamic_scale = os.environ.get("SPARK_ERGO_DSPARK_DYNAMIC_SCALE", "0") == "1"

    def get_name(self) -> str:
        return "exl3"

    def get_supported_act_dtypes(self) -> list[Any]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "_DSparkExl3QuantConfig":
        return cls(config)

    def _needs_dynamic_fp16_scale(self, prefix: str) -> bool:
        # DSpark's 5-layer Qwen3 draft has large RMSNorm weights (up to ~50x) and
        # suh scales (up to ~22x) across qkv/gate/up/o/down/fc, which can overflow
        # FP16 inside had_r_128 unless inputs are dynamically row-scaled.
        if os.environ.get("SPARK_ERGO_DSPARK_DYNAMIC_SCALE", "1") == "0":
            if prefix == "fc" or prefix.endswith(".fc"):
                return True
            norm_prefix = prefix.removeprefix("model.")
            if norm_prefix in self.input_shifts:
                return True
            return prefix.endswith((".o_proj", ".down_proj"))
        return True

    def get_quant_method(self, layer: Any, prefix: str) -> Any:
        bits = resolve_dspark_exl3_bits(self.exl3_cfg, prefix)
        if bits is None:
            return None
        if isinstance(layer, (ParallelLMHead, LinearBase)):
            return ErgoExl3LinearMethod(
                self,  # type: ignore[arg-type]
                bits=bits,
                dynamic_fp16_scale=self._needs_dynamic_fp16_scale(prefix),
                # The FP16 kernel output can overflow even when its input is
                # in range. Leave extra headroom for the draft projections.
                fp16_input_limit=1.0,
            )
        return None


class _DSparkFP8LinearMethod(LinearMethodBase):
    """CUTLASS FP8 projection with per-channel weights and per-token activations."""

    def __init__(
        self,
        w_fp8_t: torch.Tensor,
        w_scale_t: torch.Tensor,
        out_dtype: Any = None,
        w8a16_only: bool = False,
        is_int8: bool = False,
    ) -> None:
        self.w_fp8_t = w_fp8_t
        self.w_scale_t = w_scale_t
        self.out_dtype = out_dtype
        self.w8a16_only = w8a16_only
        self.is_int8 = is_int8

    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        return None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        target_dtype = self.out_dtype if self.out_dtype is not None else x.dtype
        if self.is_int8:
            from spark_ergo.vllm_plugin.fp8_gemv_sm121 import (
                MAX_M as FP8_GEMV_MAX_M,
                int8_gemv_sm121,
            )

            m_total = x_2d.shape[0]
            if m_total <= FP8_GEMV_MAX_M:
                out = int8_gemv_sm121(
                    x_2d.contiguous(), self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
                )
                return out.reshape(*orig_shape[:-1], out.shape[-1])
            if os.environ.get("SPARK_ERGO_SM121_INT8_MM", "0") == "1":
                # Single pass over the INT8 weight for M > 16 (64-row slices past 64).
                from spark_ergo.vllm_plugin.int8_mm_sm121 import (
                    int8_mm_sm121,
                    supports as int8_mm_supports,
                )

                x_c = x_2d.contiguous()
                if int8_mm_supports(x_c, self.w_fp8_t, self.w_scale_t, bias):
                    out = int8_mm_sm121(
                        x_c, self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
                    )
                    return out.reshape(*orig_shape[:-1], out.shape[-1])
            n_out = self.w_fp8_t.shape[1]
            out = x_2d.new_empty((m_total, n_out), dtype=target_dtype)
            for i in range(0, m_total, FP8_GEMV_MAX_M):
                j = min(i + FP8_GEMV_MAX_M, m_total)
                int8_gemv_sm121(
                    x_2d[i:j].contiguous(),
                    self.w_fp8_t,
                    self.w_scale_t,
                    bias=bias,
                    out=out[i:j],
                )
            return out.reshape(*orig_shape[:-1], out.shape[-1])
        if os.environ.get("SPARK_ERGO_SM121_FP8_GEMV", "0") == "1":
            from spark_ergo.vllm_plugin.fp8_gemv_sm121 import (
                MAX_M as FP8_GEMV_MAX_M,
                fp8_gemv_sm121,
                supports as fp8_gemv_supports,
            )

            if self.w8a16_only:
                m_total = x_2d.shape[0]
                if m_total <= FP8_GEMV_MAX_M and fp8_gemv_supports(
                    x_2d, self.w_fp8_t, self.w_scale_t, bias, FP8_GEMV_MAX_M
                ):
                    out = fp8_gemv_sm121(
                        x_2d, self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
                    )
                    return out.reshape(*orig_shape[:-1], out.shape[-1])
                if m_total > FP8_GEMV_MAX_M and fp8_gemv_supports(
                    x_2d[:FP8_GEMV_MAX_M], self.w_fp8_t, self.w_scale_t, bias, FP8_GEMV_MAX_M
                ):
                    n_out = self.w_fp8_t.shape[1]
                    out = x_2d.new_empty((m_total, n_out), dtype=target_dtype)
                    for i in range(0, m_total, FP8_GEMV_MAX_M):
                        j = min(i + FP8_GEMV_MAX_M, m_total)
                        fp8_gemv_sm121(
                            x_2d[i:j].contiguous(),
                            self.w_fp8_t,
                            self.w_scale_t,
                            bias=bias,
                            out=out[i:j],
                        )
                    return out.reshape(*orig_shape[:-1], out.shape[-1])
            else:
                max_m = min(int(os.environ.get("SPARK_ERGO_SM121_FP8_GEMV_MAX_M", "16")), 16)
                if fp8_gemv_supports(x_2d, self.w_fp8_t, self.w_scale_t, bias, max_m):
                    out = fp8_gemv_sm121(
                        x_2d, self.w_fp8_t, self.w_scale_t, bias=bias, out_dtype=target_dtype
                    )
                    return out.reshape(*orig_shape[:-1], out.shape[-1])

        from vllm import _custom_ops as ops

        q_x, s_x = ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
        fp32_dtype = getattr(torch, "float32", None)
        mm_dtype = (
            torch.float16
            if fp32_dtype is not None and target_dtype == fp32_dtype
            else target_dtype
        )
        out = ops.cutlass_scaled_mm(
            q_x,
            self.w_fp8_t,
            s_x,
            self.w_scale_t,
            out_dtype=mm_dtype,
            bias=bias,
        )
        if target_dtype != mm_dtype:
            out = out.to(target_dtype)
        return out.reshape(*orig_shape[:-1], out.shape[-1])


class ErgoDSparkExl3MLP(nn.Module):
    """SwiGLU MLP with separate EXL3 `gate_proj` and `up_proj` (distinct `suh` vectors)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_proj",
        )
        self.up_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, _ = self.gate_proj(x)
        up, _ = self.up_proj(x)
        out, _ = self.down_proj(F.silu(gate) * up)
        return out


class ErgoDSparkExl3ForCausalLM(Qwen3DSparkForCausalLM):
    """Extends vLLM's `Qwen3DSparkForCausalLM` with native EXL3 (`mul1`) draft packs.

    `SPARK_ERGO_DSPARK_FP8_LM_HEAD=1` quantizes the shared BF16 head for the draft.
    A 65,536 x 8,192 shard adds 512 MiB of FP8 weights and 256 KiB of FP32
    scales per rank.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        exl3_cfg = getattr(self.config, "exl3", None)
        self._is_dspark_exl3 = isinstance(exl3_cfg, dict) and bool(exl3_cfg)
        if not self._is_dspark_exl3:
            return

        input_shifts = getattr(self.config, "exl3_input_shift", None) or {}
        self._exl3_input_shifts = {str(k): int(v) for k, v in input_shifts.items()}
        dspark_quant = _DSparkExl3QuantConfig(exl3_cfg, input_shifts=self._exl3_input_shifts)
        model_dtype = vllm_config.model_config.dtype

        # Shard the quantized tap projection and gather before the draft layers.
        if hasattr(self.model, "fc") and resolve_dspark_exl3_bits(exl3_cfg, "fc") is not None:
            in_size = self.model.fc.input_size
            out_size = self.model.fc.output_size
            del self.model.fc
            self.model.fc = ColumnParallelLinear(
                input_size=in_size,
                output_size=out_size,
                bias=False,
                gather_output=True,
                params_dtype=model_dtype,
                quant_config=dspark_quant,
                prefix=maybe_prefix(prefix, "model.fc"),
                return_bias=False,
            )

        # Replace each decoder layer's qkv_proj, o_proj, and MLP with EXL3 linears.
        for idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            del attn.qkv_proj
            attn.qkv_proj = QKVParallelLinear(
                self.config.hidden_size,
                attn.head_dim,
                attn.total_num_heads,
                attn.total_num_kv_heads,
                bias=False,
                quant_config=dspark_quant,
                prefix=maybe_prefix(prefix, f"model.layers.{idx}.self_attn.qkv_proj"),
            )
            del attn.o_proj
            attn.o_proj = RowParallelLinear(
                attn.total_num_heads * attn.head_dim,
                self.config.hidden_size,
                bias=False,
                quant_config=dspark_quant,
                prefix=maybe_prefix(prefix, f"model.layers.{idx}.self_attn.o_proj"),
            )
            del layer.mlp
            layer.mlp = ErgoDSparkExl3MLP(
                hidden_size=self.config.hidden_size,
                intermediate_size=self.config.intermediate_size,
                quant_config=dspark_quant,
                prefix=maybe_prefix(prefix, f"model.layers.{idx}.mlp"),
            )

        # Replace draft lm_head with 4-bit EXL3 ParallelLMHead when the pack carries `head`.
        if resolve_dspark_exl3_bits(exl3_cfg, "lm_head") is not None:
            del self.lm_head
            self.lm_head = ParallelLMHead(
                self.config.draft_vocab_size,
                self.config.hidden_size,
                quant_config=dspark_quant,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if hasattr(self.logits_processor, "head_dtype"):
                self.logits_processor.head_dtype = None

        self._draft_fp8_logits_dtype: Any = None

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = super().compute_draft_logits(hidden_states)
        target_dtype = getattr(self, "_draft_fp8_logits_dtype", None)
        if target_dtype is not None and logits.dtype != target_dtype:
            logits = logits.to(target_dtype)
        return logits

    def apply_markov_bias_gathered(
        self,
        markov_embed: torch.Tensor,
        logits: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        if values.dtype == markov_embed.dtype:
            return super().apply_markov_bias_gathered(markov_embed, logits, values, index)
        # Upstream `apply_bias_gathered` calls `baddbmm_` directly on `values`
        # (float32 when `head_dtype=float32`), which rejects BF16 `markov_w2`.
        mh = self.model.markov_head
        weight = mh.markov_w2.weight[index]
        delta = torch.bmm(weight, markov_embed.unsqueeze(-1)).squeeze(-1).to(values.dtype)
        scale = self.logits_processor.scale
        corrected = values + (delta * scale if scale != 1.0 else delta)
        return logits.scatter_(1, index, corrected)

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if os.environ.get("SPARK_ERGO_DSPARK_FP8_LM_HEAD", "0") != "1":
            return
        if self.has_own_lm_head or self.config.draft_vocab_size != self.target_vocab_size:
            raise ValueError(
                "DSpark FP8 LM head requires a full-vocabulary draft that shares the target head"
            )
        self._draft_fp8_lm_head_pending = True

    def __setattr__(self, name: str, value: Any) -> None:
        # vLLM's share_target_lm_head assigns the loaded target head after
        # process_weights_after_loading, before profiling or CUDA capture.
        if name == "lm_head" and getattr(self, "_draft_fp8_lm_head_pending", False):
            super().__setattr__(name, self._copy_fp8_lm_head(value))
            self._draft_fp8_lm_head_pending = False
            return
        super().__setattr__(name, value)

    @torch.inference_mode()
    def _copy_fp8_lm_head(self, head: ParallelLMHead) -> ParallelLMHead:
        from vllm import _custom_ops as ops

        existing = getattr(head, "_spark_ergo_fp8_method", None)
        weight = getattr(head, "weight", None)
        if existing is None and (
            not isinstance(head, ParallelLMHead)
            or getattr(weight, "dtype", None) != torch.bfloat16
            or not weight.is_cuda
        ):
            raise ValueError("DSpark FP8 LM head requires a BF16 CUDA ParallelLMHead")
        head_dtype = getattr(self.logits_processor, "head_dtype", None)
        fp32_dtype = getattr(torch, "float32", None)
        if head_dtype not in (None, torch.bfloat16, fp32_dtype):
            raise ValueError(f"DSpark FP8 LM head unsupported head_dtype={head_dtype!r}")
        if (
            hasattr(self.logits_processor, "head_dtype")
            and fp32_dtype is not None
            and head_dtype == fp32_dtype
        ):
            # Quantized draft heads emit BF16 logits through `apply()`, halving
            # the draft vocab AllGather payload; `compute_draft_logits` casts
            # the gathered logits back to `head_dtype` (float32) to match
            # `DSparkSpeculator.draft_logits.values` (target head stays FP32).
            self._draft_fp8_logits_dtype = head_dtype
            self.logits_processor.head_dtype = None
        draft_head = copy(head)
        if existing is not None:
            # Share the GPU 8-bit weight/scale tensors directly (0 extra MiB) while
            # keeping draft logits in native BF16 unless the shared method already uses None.
            draft_head.quant_method = (
                existing
                if getattr(existing, "out_dtype", None) is None
                else _DSparkFP8LinearMethod(
                    existing.w_fp8_t,
                    existing.w_scale_t,
                    out_dtype=None,
                    w8a16_only=getattr(existing, "w8a16_only", False),
                    is_int8=getattr(existing, "is_int8", False),
                )
            )
            print(
                "[spark-ergo] draft FP8 LM head reusing shared target 8-bit LM head (0 extra MiB)",
                flush=True,
            )
            return draft_head
        q_weight, scale = ops.scaled_fp8_quant(weight.contiguous(), use_per_token_if_dynamic=True)
        # The transpose is a column-major CUTLASS view of the contiguous FP8
        # codes. Keep the shard metadata so LogitsProcessor still performs
        # the configured TP collective, vocabulary slicing, and logit scaling.
        fp8_method = _DSparkFP8LinearMethod(q_weight.t(), scale.reshape(1, -1))
        draft_head.quant_method = fp8_method
        head._spark_ergo_fp8_method = fp8_method
        numel_fn = getattr(q_weight, "numel", None)
        n_elems = numel_fn() if callable(numel_fn) else None
        if isinstance(n_elems, int):
            shape = getattr(q_weight, "shape", ())
            print(
                f"[spark-ergo] installed draft-only FP8 LM head: "
                f"shape={shape} ({n_elems / (1024 ** 2):.1f} MiB FP8, target BF16 untouched)",
                flush=True,
            )
        return draft_head

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not self._is_dspark_exl3:
            return super().load_weights(weights)

        params = dict(self.named_parameters())
        loaded: set[str] = set()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        fc = getattr(self.model, "fc", None)
        fc_svh_max = None

        self.has_own_embed_tokens = False
        self.has_own_lm_head = False

        for name, weight in weights:
            if name == "t2d" or name.endswith(".mul1"):
                continue

            if name == "d2t":
                if self.draft_id_to_target_id is not None:
                    offsets = convert_absolute_d2t_to_offsets(weight)
                    self.draft_id_to_target_id.data.copy_(offsets)
                    loaded.add("draft_id_to_target_id")
                continue

            if name.startswith("draft_head."):
                field = name.split(".", 1)[1]
                if field not in ("trellis", "suh", "svh"):
                    continue
                spec = column_parallel_slice(
                    self.config.hidden_size,
                    self.lm_head.num_embeddings_padded,
                    tp_rank,
                    tp_size,
                )
                sliced = slice_tensor_for_spec(weight, field, spec)
                param_name = f"lm_head.{field}"
                params[param_name].data.copy_(sliced)
                loaded.add(param_name)
                self.has_own_lm_head = True
                continue

            if name.startswith("fc."):
                field = name.split(".", 1)[1]
                if field in ("trellis", "suh", "svh"):
                    spec = column_parallel_slice(fc.input_size, fc.output_size, tp_rank, tp_size)
                    param_name = f"model.fc.{field}"
                    param = params[param_name]
                    if field == "svh":
                        # Use the replicated projection's normalization constant.
                        # Per-shard maxima change FP16 rounding before rescaling.
                        fc_svh_max = float(weight.to(param.dtype).float().abs().max().item())
                    param.data.copy_(slice_tensor_for_spec(weight, field, spec))
                    loaded.add(param_name)
                continue

            # Layer EXL3 weights: layers.{i}.{self_attn,mlp}.{proj}.{trellis,suh,svh}
            parts = name.split(".")
            if len(parts) == 5 and parts[0] == "layers" and parts[4] in ("trellis", "suh", "svh"):
                layer_idx, submod, proj, field = int(parts[1]), parts[2], parts[3], parts[4]
                mod_prefix = f"model.layers.{layer_idx}.{submod}.{proj}"
                module = self.get_submodule(mod_prefix)
                if isinstance(module, QKVParallelLinear):
                    specs = qkv_parallel_slices(
                        self.config.hidden_size,
                        self.config.num_attention_heads,
                        self.config.num_key_value_heads,
                        self.config.head_dim,
                        tp_rank,
                        tp_size,
                    )
                    sliced = slice_qkv_tensor_for_specs(weight, field, specs)
                elif isinstance(module, ColumnParallelLinear):
                    spec = column_parallel_slice(
                        module.input_size, module.output_size, tp_rank, tp_size
                    )
                    sliced = slice_tensor_for_spec(weight, field, spec)
                elif isinstance(module, RowParallelLinear):
                    spec = row_parallel_slice(
                        module.input_size, module.output_size, tp_rank, tp_size
                    )
                    sliced = slice_tensor_for_spec(weight, field, spec)
                else:
                    raise TypeError(f"Unexpected DSpark EXL3 module {type(module)} for {mod_prefix}")
                param_name = f"{mod_prefix}.{field}"
                params[param_name].data.copy_(sliced)
                loaded.add(param_name)
                continue

            # Unquantized BF16 parameters: norms, markov_head, confidence_head.
            vllm_name = "model." + name
            if vllm_name not in params:
                continue
            param = params[vllm_name]
            weight_loader = getattr(param, "weight_loader", None)
            if weight_loader is not None:
                weight_loader(param, weight)
            else:
                default_weight_loader(param, weight)
            loaded.add(vllm_name)

        # Unit-normalize suh & svh across every EXL3 DSpark projection into [-1, 1]
        # and fold their max magnitudes into FP32 `exl3_output_scale = s_in * s_out`.
        # Combined with `dynamic_fp16_scale=True` and `fp16_input_limit=1.0`, every
        # intermediate and output inside FP16 `exl3_gemm` stays well below 65,504 on
        # all 5 draft layers (even layer 4 down_proj with raw svh up to 36,190).
        for mod in self.modules():
            if hasattr(mod, "trellis") and hasattr(mod, "suh") and hasattr(mod, "svh"):
                suh_f = mod.suh.data.float()
                svh_f = mod.svh.data.float()
                s_in = float(suh_f.abs().max().item())
                if mod is fc and fc_svh_max is not None:
                    s_out = fc_svh_max
                else:
                    s_out = float(svh_f.abs().max().item())
                if s_in > 0.0 and s_out > 0.0:
                    mod.suh.data.copy_((suh_f / s_in).to(torch.float16))
                    mod.svh.data.copy_((svh_f / s_out).to(torch.float16))
                    mod.exl3_output_scale = s_in * s_out

        # Shared/placeholder tensors intentionally left for load_dspark_model aliasing.
        for optional in ("model.mask_embedding", "model.embed_tokens.weight"):
            if optional in params and optional not in loaded:
                loaded.add(optional)

        # Hook `_build_context_kv_buffers` so after vLLM builds context-KV helpers,
        # we materialize fused BF16 K/V-only weights (~40 MiB/rank, 22.7x faster
        # prefill than running 5x EXL3 qkv_proj and discarding 80% Q outputs) and
        # optionally promote `model.fc` from 6-bit EXL3 to per-channel FP8 (~+20 MiB
        # net, 4.0x faster T=8192 prefill).
        self._install_fast_prefill_hooks()
        return loaded

    def _install_fast_prefill_hooks(self) -> None:
        if getattr(self.model, "_spark_ergo_fast_kv_hooked", False):
            return
        orig_build = getattr(self.model, "_build_context_kv_buffers", None)
        if not callable(orig_build):
            return

        def _wrapped_build(layers_attn: list[nn.Module], has_bias: bool) -> None:
            orig_build(layers_attn, has_bias)
            self._build_fused_exl3_kv_and_fp8_fc(layers_attn)

        self.model._build_context_kv_buffers = _wrapped_build  # type: ignore[method-assign]
        self.model._spark_ergo_fast_kv_hooked = True  # type: ignore[attr-defined]

    @torch.inference_mode()
    def _build_fused_exl3_kv_and_fp8_fc(self, layers_attn: list[nn.Module]) -> None:
        if not torch.cuda.is_available():
            return
        from spark_ergo.vllm_plugin.kernels import exl3_linear_op

        if (
            os.environ.get("SPARK_ERGO_DSPARK_FUSED_KV", "1") == "1"
            and getattr(self.model, "_fused_kv_weight", None) is None
            and layers_attn
            and all(hasattr(a.qkv_proj, "trellis") for a in layers_attn)
        ):
            dev = layers_attn[0].qkv_proj.trellis.device
            if dev.type == "cuda":
                h = int(self.config.hidden_size)
                eye = torch.eye(h, dtype=torch.bfloat16, device=dev)
                kv_rows = []
                for attn in layers_attn:
                    proj = attn.qkv_proj
                    out_scale = float(getattr(proj, "exl3_output_scale", 1.0))
                    w_t = exl3_linear_op(
                        eye,
                        proj.trellis,
                        proj.suh,
                        proj.svh,
                        mul1=True,
                        mcg=False,
                        dynamic_fp16_scale=False,
                        output_scale=out_scale,
                    )
                    kv_rows.append(w_t[:, attn.q_size :].t().contiguous())
                del eye
                self.model._fused_kv_weight = torch.cat(kv_rows, dim=0).contiguous()
                self.model._fused_kv_bias = None
                print(
                    f"[spark-ergo] dspark fused KV weight materialized: "
                    f"{tuple(self.model._fused_kv_weight.shape)} {self.model._fused_kv_weight.dtype}",
                    flush=True,
                )

        fc = getattr(self.model, "fc", None)
        if (
            os.environ.get("SPARK_ERGO_DSPARK_FP8_FC", "1") == "1"
            and fc is not None
            and hasattr(fc, "trellis")
            and fc.trellis.device.type == "cuda"
        ):
            dev = fc.trellis.device
            in_dim = int(fc.input_size)
            chunk = 8192 if in_dim % 8192 == 0 else in_dim
            eye = torch.eye(chunk, dtype=torch.bfloat16, device=dev)
            out_scale = float(getattr(fc, "exl3_output_scale", 1.0))
            parts = []
            for start in range(0, in_dim, chunk):
                x_c = torch.zeros((chunk, in_dim), dtype=torch.bfloat16, device=dev)
                x_c[:, start : start + chunk] = eye
                parts.append(
                    exl3_linear_op(
                        x_c,
                        fc.trellis,
                        fc.suh,
                        fc.svh,
                        mul1=True,
                        mcg=False,
                        dynamic_fp16_scale=False,
                        output_scale=out_scale,
                    )
                )
            del eye
            w_bf16 = torch.cat(parts, dim=0).t().contiguous()
            del parts
            w_amax = w_bf16.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
            w_scale = (w_amax / 448.0).contiguous()
            w_fp8_t = (w_bf16.float() / w_scale).to(torch.float8_e4m3fn).t()
            del w_bf16
            fc.quant_method = _DSparkFP8LinearMethod(w_fp8_t, w_scale.t().contiguous())
            # Release EXL3 trellis/suh/svh so net VRAM overhead is only ~+20 MiB/rank.
            for attr in ("trellis", "suh", "svh"):
                if hasattr(fc, attr):
                    delattr(fc, attr)
            print(
                f"[spark-ergo] dspark fc promoted to FP8: {tuple(w_fp8_t.shape)}",
                flush=True,
            )
