"""Top-level picklable vLLM quantization config and methods for `ergoq-1` EXL3."""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    QuantizationConfig,
    register_quantization_config,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from spark_ergo.vllm_plugin import fp8_gemv_sm121
from spark_ergo.vllm_plugin.ergoq_loader import (
    parse_ergoq_quant_config,
    resolve_bits_for_prefix,
    resolve_moe_bits_for_prefix,
)
from spark_ergo.vllm_plugin.kernels import (
    TILE,
    build_mgemm_ptr_tables,
    exl3_ergo_local_moe_op,
    exl3_linear_op,
    register_exl3_custom_ops,
)

_FP8_DENSE_SUFFIXES = (
    ".attention.wqkv",
    ".attention.wo",
    ".feed_forward.up",
    ".feed_forward.down",
    ".feed_forward.shared_up_proj",
    ".feed_forward.shared_down_proj",
)


# Tiny prefill-only cache mapping (data_ptr, shape) -> (src_tensor_ref, q_fp8, scale)
# so fused_residual_norm_fp8 can pass pre-quantized FP8 activations straight into wqkv / shared_up
# without modifying upstream vLLM Attention.forward. Holding src_tensor_ref prevents allocator reuse.
_PREQUANT_FP8_CACHE: dict[tuple[int, tuple[int, int]], tuple[Any, Any, Any]] = {}


def register_prequant_fp8(src_bf16: torch.Tensor, q_fp8: torch.Tensor, scale: torch.Tensor) -> None:
    if len(_PREQUANT_FP8_CACHE) >= 4:
        _PREQUANT_FP8_CACHE.clear()
    _PREQUANT_FP8_CACHE[(int(src_bf16.data_ptr()), tuple(src_bf16.shape))] = (
        src_bf16,
        q_fp8,
        scale,
    )


def lookup_prequant_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _PREQUANT_FP8_CACHE:
        return None
    entry = _PREQUANT_FP8_CACHE.get((int(x_2d.data_ptr()), tuple(x_2d.shape)))
    if entry is None:
        return None
    ref, q_fp8, scale = entry
    if ref.device != x_2d.device:
        return None
    return q_fp8, scale


def clear_prequant_fp8_cache() -> None:
    _PREQUANT_FP8_CACHE.clear()


def use_torch_scaled_mm(mode: str, m: int, k: int, n: int) -> bool:
    """GEMM choice for `SPARK_ERGO_FP8_DENSE_TORCH_SCALED_MM`.

    "0" (default): CUTLASS only. "1": `torch._scaled_mm` for prefill batches
    (M >= 1024). "auto": `torch._scaled_mm` only for the TP4 `wqkv` shape
    (K >= 8192, N == 2560) at M >= 1024. Decode batches always use CUTLASS.
    """
    # Note: Python shape dispatch assumes eager mode (compilation mode 0);
    # move it into a custom op if the model is ever run under torch.compile.
    if mode not in ("1", "auto") or m < 1024:
        return False
    return mode == "1" or (k >= 8192 and n == 2560)


@functools.cache
def fp8_per_token_linear_method_cls() -> type:
    """Build `ErgoFp8PerTokenLinearMethod` on first use.

    vLLM's online FP8 module is imported lazily because plugin registration
    swallows import errors: a failing top-level import would silently drop `exl3`.
    """
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PerTensorOnlineLinearMethod,
    )

    class ErgoFp8PerTokenLinearMethod(Fp8PerTensorOnlineLinearMethod):
        """W8A8 FP8 dense linear: per-output-channel weight scales, dynamic per-token activations.

        Weight creation and loading are inherited from the online per-tensor method
        (meta device, quantized as soon as each layer finishes loading), so peak load
        memory is unchanged. Activations are quantized in a single pass and the GEMM
        applies row-wise (M, 1) x column-wise (1, N) scales.
        """

        # Largest M routed to the SM121 W8A16 GEMV; 0 disables it.
        gemv_max_m = 0

        def __init__(self, scaled_mm_mode: str = "0", gemv_max_m: int = 0) -> None:
            super().__init__()
            self.scaled_mm_mode = scaled_mm_mode
            self.gemv_max_m = gemv_max_m

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            # Dynamic per-row quant of the [N, K] weight gives one scale per output channel.
            q_w, w_scale = ops.scaled_fp8_quant(layer.weight, use_per_token_if_dynamic=True)
            # Column-major [K, N] FP8 and contiguous [1, N] FP32 scales, as both GEMMs expect.
            layer.weight = nn.Parameter(q_w.t(), requires_grad=False)
            layer.weight_scale = nn.Parameter(w_scale.reshape(1, -1), requires_grad=False)
            layer._already_called_process_weights_after_loading = True

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """`out`, when given, has the shape of the result and receives it; `out` is returned.

            A contiguous 2D `[M, N]` `out` of the input dtype on the CUTLASS path gets the GEMM
            written straight into it (e.g. a row slice of a persistent buffer): no temporary and
            no device-to-device copy. Any other `out` gets the normal result copied in.

            With `gemv_max_m > 0`, BF16 batches of at most that many rows take the SM121
            W8A16 GEMV instead: BF16 activations, no activation quantization.
            """
            w_t, w_scale = layer.weight, layer.weight_scale
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            m, k = x_2d.shape
            n = w_t.shape[1]
            if m <= self.gemv_max_m and fp8_gemv_sm121.supports(
                x_2d, w_t, w_scale, bias, self.gemv_max_m
            ):
                if (
                    out is not None
                    and out.dtype == x.dtype
                    and out.is_contiguous()
                    and out.numel() == m * n
                    and out.device == x.device
                ):
                    fp8_gemv_sm121.fp8_gemv_sm121(x_2d, w_t, w_scale, bias, out=out.view(m, n))
                    return out
                y = fp8_gemv_sm121.fp8_gemv_sm121(x_2d, w_t, w_scale, bias)
                y = y.reshape(*x.shape[:-1], n)
                if out is None:
                    return y
                out.copy_(y)
                return out
            pre = (
                lookup_prequant_fp8(x_2d)
                if m >= 256 and os.environ.get("SPARK_ERGO_FUSED_NORM_QUANT_CHAIN", "0") == "1"
                else None
            )
            if pre is not None:
                q_x, x_scale = pre
            else:
                q_x, x_scale = ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
            dense_opt = (
                os.environ.get("SPARK_ERGO_DENSE_M2736_OPT", "0") == "1"
                and m >= 1024
                and x.dtype in (torch.bfloat16, torch.float16)
                and k % 16 == 0
                and n % 16 == 0
                and hasattr(getattr(torch.ops, "_C", None), "cutlass_scaled_mm")
            )
            split_m = int(os.environ.get("SPARK_ERGO_CUTLASS_SPLIT_M", "0") or 0)
            want_tsm = use_torch_scaled_mm(self.scaled_mm_mode, m, k, n)
            split_bounds: list[tuple[int, int]] | None = None
            if dense_opt:
                if k >= 8192 and n >= 2560:
                    if m > 2048:
                        n_parts = (m + 2047) // 2048
                        step = (((m + n_parts - 1) // n_parts) + 15) // 16 * 16
                        split_bounds = [(s_i, min(s_i + step, m)) for s_i in range(0, m, step)]
                        want_tsm = False
                    else:
                        want_tsm = True
                elif k == 2048 and n == 8192 and m >= 2048:
                    want_tsm = True
                elif k == 8192 and n == 2048:
                    if 2400 <= m <= 2900:
                        split_bounds = [(s_i, min(s_i + 2048, m)) for s_i in range(0, m, 2048)]
                        want_tsm = False
                    elif m >= 3600:
                        # M26: full cutlass_scaled_mm (sm_120) beats torch._scaled_mm by -20ms/step live
                        # on M=4096 shared_up (8192->2048) while keeping wo/shared_down (2048->8192) on tsm.
                        want_tsm = os.environ.get("SPARK_ERGO_DENSE_M4096_OPT", "0") != "1"
            elif (
                split_m >= 512
                and m > split_m
                and k >= 8192
                and n >= 2560
                and x.dtype in (torch.bfloat16, torch.float16)
                and k % 16 == 0
                and n % 16 == 0
                and hasattr(getattr(torch.ops, "_C", None), "cutlass_scaled_mm")
            ):
                split_bounds = [(s_i, min(s_i + split_m, m)) for s_i in range(0, m, split_m)]
            if want_tsm:
                if (
                    dense_opt
                    and bias is None
                    and out is not None
                    and out.shape == (m, n)
                    and out.is_contiguous()
                    and out.dtype == x.dtype
                ):
                    torch._scaled_mm(
                        q_x, w_t, scale_a=x_scale, scale_b=w_scale, out_dtype=x.dtype, out=out
                    )
                    return out
                y = torch._scaled_mm(
                    q_x, w_t, scale_a=x_scale, scale_b=w_scale, out_dtype=x.dtype
                )
                if bias is not None:
                    y = y + bias
            elif split_bounds is not None:
                dest = (
                    out
                    if (
                        out is not None
                        and out.shape == (m, n)
                        and out.is_contiguous()
                        and out.dtype == x.dtype
                    )
                    else torch.empty((m, n), dtype=x.dtype, device=x.device)
                )
                for s_i, e_i in split_bounds:
                    torch.ops._C.cutlass_scaled_mm(
                        dest[s_i:e_i], q_x[s_i:e_i], w_t, x_scale[s_i:e_i], w_scale, bias
                    )
                if out is not None and dest.data_ptr() == out.data_ptr():
                    return out
                y = dest
            elif (
                out is not None
                and out.shape == (m, n)
                and out.is_contiguous()
                and out.dtype == x.dtype
                and x.dtype in (torch.bfloat16, torch.float16)
                and k % 16 == 0
                and n % 16 == 0
                and hasattr(getattr(torch.ops, "_C", None), "cutlass_scaled_mm")
            ):
                # The kernel ops.cutlass_scaled_mm launches into its own fresh [M, N] tensor.
                torch.ops._C.cutlass_scaled_mm(out, q_x, w_t, x_scale, w_scale, bias)
                return out
            else:
                y = ops.cutlass_scaled_mm(
                    q_x, w_t, x_scale, w_scale, out_dtype=x.dtype, bias=bias
                )
            y = y.reshape(*x.shape[:-1], n)
            if out is None:
                return y
            out.copy_(y)
            return out

    return ErgoFp8PerTokenLinearMethod


class ErgoExl3LinearMethod(LinearMethodBase):
    """vLLM linear method executing EXL3 (`mul1`) via `exllamav3_ext`."""

    def __init__(
        self,
        quant_config: "ErgoExl3Config",
        bits: int,
        dynamic_fp16_scale: bool = False,
        fp16_input_limit: float = 16.0,
    ) -> None:
        self.quant_config = quant_config
        self.bits = int(bits)
        self.mul1 = bool(quant_config.parsed["mul1"])
        self.mcg = bool(quant_config.parsed["mcg"])
        self.dynamic_fp16_scale = bool(dynamic_fp16_scale)
        self.fp16_input_limit = fp16_input_limit

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        out_per_partition = sum(output_partition_sizes)
        if input_size_per_partition % TILE != 0 or out_per_partition % TILE != 0:
            raise ValueError(
                f"EXL3 dimensions must be multiples of {TILE}, got "
                f"({input_size_per_partition}, {out_per_partition})"
            )
        layer.register_parameter(
            "trellis",
            nn.Parameter(
                torch.empty(
                    (input_size_per_partition // TILE, out_per_partition // TILE, TILE * self.bits),
                    dtype=torch.int16,
                ),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "suh",
            nn.Parameter(
                torch.empty((input_size_per_partition,), dtype=torch.float16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "svh",
            nn.Parameter(
                torch.empty((out_per_partition,), dtype=torch.float16),
                requires_grad=False,
            ),
        )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_scale = float(getattr(layer, "exl3_output_scale", 1.0))
        out = exl3_linear_op(
            x,
            layer.trellis,
            layer.suh,
            layer.svh,
            mul1=self.mul1,
            mcg=self.mcg,
            dynamic_fp16_scale=self.dynamic_fp16_scale,
            fp16_input_limit=self.fp16_input_limit,
            output_scale=output_scale,
        )
        if bias is not None:
            out = out + bias
        return out


class ErgoExl3MoEMethod(FusedMoEMethodBase):
    """vLLM FusedMoE method for Ergo's 2-matrix ReLU^2 EXL3 experts + per-expert fp32 RMSNorm."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        quant_config: "ErgoExl3Config",
        k_up: int,
        k_down: int,
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.k_up = int(k_up)
        self.k_down = int(k_down)
        self.mul1 = bool(quant_config.parsed["mul1"])
        self.mcg = bool(quant_config.parsed["mcg"])

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del params_dtype, extra_weight_attrs
        h_tiles = hidden_size // TILE
        i_tiles = intermediate_size_per_partition // TILE
        layer.register_parameter(
            "up_trellis",
            nn.Parameter(
                torch.empty((num_experts, h_tiles, i_tiles, TILE * self.k_up), dtype=torch.int16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "up_suh",
            nn.Parameter(
                torch.empty((num_experts, hidden_size), dtype=torch.float16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "up_svh",
            nn.Parameter(
                torch.empty((num_experts, intermediate_size_per_partition), dtype=torch.float16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "down_trellis",
            nn.Parameter(
                torch.empty((num_experts, i_tiles, h_tiles, TILE * self.k_down), dtype=torch.int16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "down_suh",
            nn.Parameter(
                torch.empty((num_experts, intermediate_size_per_partition), dtype=torch.float16),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "down_svh",
            nn.Parameter(
                torch.empty((num_experts, hidden_size), dtype=torch.float16),
                requires_grad=False,
            ),
        )
        layer._exl3_up_ptrs = None
        layer._exl3_down_ptrs = None

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> Any:
        del layer
        return None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        layer._exl3_up_ptrs = build_mgemm_ptr_tables(
            layer.up_trellis, layer.up_suh, layer.up_svh
        )
        layer._exl3_down_ptrs = build_mgemm_ptr_tables(
            layer.down_trellis, layer.down_suh, layer.down_svh
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        up_ptrs = getattr(layer, "_exl3_up_ptrs", None)
        down_ptrs = getattr(layer, "_exl3_down_ptrs", None)
        if up_ptrs is None or up_ptrs[0].device != layer.up_trellis.device:
            up_ptrs = build_mgemm_ptr_tables(layer.up_trellis, layer.up_suh, layer.up_svh)
            down_ptrs = build_mgemm_ptr_tables(
                layer.down_trellis, layer.down_suh, layer.down_svh
            )
            layer._exl3_up_ptrs = up_ptrs
            layer._exl3_down_ptrs = down_ptrs
        eps = float(getattr(layer, "ergo_rms_norm_eps", 1e-12))
        return exl3_ergo_local_moe_op(
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            up_trellis=layer.up_trellis,
            up_suh=layer.up_suh,
            up_svh=layer.up_svh,
            down_trellis=layer.down_trellis,
            down_suh=layer.down_suh,
            down_svh=layer.down_svh,
            expert_norm_scale=layer.expert_output_norm_scale,
            eps=eps,
            expert_map=layer.expert_map,
            up_ptrs=up_ptrs,
            down_ptrs=down_ptrs,
            mul1=self.mul1,
            mcg=self.mcg,
        )


class ErgoExl3Config(QuantizationConfig):
    """Picklable top-level vLLM QuantizationConfig for `ergoq-1` EXL3 checkpoints."""

    def __init__(self, raw_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.raw_cfg = dict(raw_cfg)
        self.parsed = parse_ergoq_quant_config(raw_cfg)
        self.routed_only = self.parsed["quantized_scope"] == "routed_experts_only"
        self.fp8_dense = self.routed_only and os.environ.get("SPARK_ERGO_FP8_DENSE") == "1"
        self.fp8_dense_per_token = os.environ.get("SPARK_ERGO_FP8_DENSE_PER_TOKEN", "1") == "1"
        self.fp8_dense_scaled_mm = os.environ.get("SPARK_ERGO_FP8_DENSE_TORCH_SCALED_MM", "0")
        # Opt-in SM121 W8A16 GEMV for decode-sized batches (M <= ..._MAX_M, at most 16).
        self.fp8_dense_gemv_max_m = (
            min(int(os.environ.get("SPARK_ERGO_SM121_FP8_GEMV_MAX_M", "16")), fp8_gemv_sm121.MAX_M)
            if os.environ.get("SPARK_ERGO_SM121_FP8_GEMV", "0") == "1"
            else 0
        )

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
    def from_config(cls, config: dict[str, Any]) -> "ErgoExl3Config":
        return cls(config)

    def get_quant_method(self, layer: Any, prefix: str) -> Any:
        if isinstance(layer, ParallelLMHead):
            if self.routed_only:
                return None
            bits = resolve_bits_for_prefix(self.parsed, prefix or "lm_head")
            return ErgoExl3LinearMethod(self, bits=bits)
        if isinstance(layer, VocabParallelEmbedding):
            return None
        if isinstance(layer, LinearBase):
            if self.routed_only:
                # LinearBase requires a method whenever quant_config is present.
                if not self.fp8_dense or not prefix.endswith(_FP8_DENSE_SUFFIXES):
                    return UnquantizedLinearMethod()
                if self.fp8_dense_per_token:
                    return fp8_per_token_linear_method_cls()(
                        self.fp8_dense_scaled_mm, self.fp8_dense_gemv_max_m
                    )
                from vllm.model_executor.layers.quantization.online.fp8 import (
                    Fp8PerTensorOnlineLinearMethod,
                )

                return Fp8PerTensorOnlineLinearMethod()
            bits = resolve_bits_for_prefix(self.parsed, prefix)
            # Only post-ReLU^2 down projections can exceed FP16 max (65504);
            # RMS-normalized attention/up/LM-head inputs stay O(1) and skip scaling overhead.
            needs_scale = prefix.endswith((".feed_forward.down", ".shared_down_proj"))
            return ErgoExl3LinearMethod(self, bits=bits, dynamic_fp16_scale=needs_scale)
        if isinstance(layer, RoutedExperts):
            k_up, k_down = resolve_moe_bits_for_prefix(self.parsed, prefix)
            return ErgoExl3MoEMethod(layer.moe_config, self, k_up=k_up, k_down=k_down)
        return None


def ensure_registered() -> None:
    register_exl3_custom_ops()
    if "exl3" not in QUANTIZATION_METHODS:
        register_quantization_config("exl3")(ErgoExl3Config)
