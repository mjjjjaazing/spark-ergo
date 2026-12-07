"""`ErgoExl3ForCausalLM`: vLLM model subclass adding native `ergoq-1` EXL3 loading & EP4 execution."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
import contextlib
import copy
import dataclasses
import functools
import gc
import inspect
import json
import os
from pathlib import Path
import struct
import time
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
import vllm.models.ergo.model as _ergo_model_mod
from vllm.models.ergo.model import (
    ErgoForCausalLM,
    ErgoMoEFeedForward,
    ErgoNormScale,
    _non_expert_linear_quant_config,
    _relu2,
    ergo_route,
)

from spark_ergo.vllm_plugin.ergoq_loader import (
    column_parallel_slice,
    parse_ergoq_checkpoint_key,
    qkv_parallel_slices,
    resolve_moe_bits_for_prefix,
    row_parallel_slice,
    slice_qkv_tensor_for_specs,
    slice_tensor_for_spec,
)
from spark_ergo.vllm_plugin.kernels import (
    TILE,
    build_mgemm_ptr_tables,
    build_mixedk_bit_tables,
    ergo_ep_rmsnorm_combine_compact,
    ergo_expert_rmsnorm_combine,
    exl3_ergo_tp_moe_partial_op,
    prepare_safe_moe_up_svh,
)


_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _pread_exact(fd: int, buf: memoryview, file_offset: int) -> None:
    """Read `len(buf)` bytes sequentially from `fd` starting at `file_offset`."""
    total = len(buf)
    done = 0
    while done < total:
        chunk_end = min(done + (64 << 20), total)
        if hasattr(os, "preadv"):
            n = os.preadv(fd, [buf[done:chunk_end]], file_offset + done)
        else:
            data = os.pread(fd, chunk_end - done, file_offset + done)
            n = len(data)
            buf[done : done + n] = data
        if n <= 0:
            raise EOFError(f"Unexpected EOF reading fd={fd} at offset {file_offset + done}")
        done += n


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    advise_fn = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise_fn is not None and dontneed is not None:
        try:
            advise_fn(fd, offset, length, dontneed)
        except OSError:
            pass


def _read_safetensors_header(fd: int) -> tuple[dict[str, Any], int]:
    hdr_len_bytes = os.pread(fd, 8, 0)
    if len(hdr_len_bytes) != 8:
        raise EOFError("Truncated safetensors header length")
    hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
    hdr_bytes = os.pread(fd, hdr_len, 8)
    if len(hdr_bytes) != hdr_len:
        raise EOFError("Truncated safetensors JSON header")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


class _TPMoEExpertsProxy:
    """Non-Module proxy exposing `.routed_experts` without creating an nn.Module cycle."""

    def __init__(self, owner: "ErgoExl3TPMoEFeedForward") -> None:
        self.routed_experts = owner

    def update_expert_map(self) -> None:
        return None


class ErgoExl3TPMoEFeedForward(ErgoMoEFeedForward):
    """TP-sharded (`I = moe_intermediate_size / tp_size`) EXL3 Ergo MoE layer.

    Every TP rank holds all `num_experts` (256) sliced on exact 128-element Hadamard
    boundaries (`I_local = 1024` on TP4). Shared + routed partial outputs `[T, K+1, H]`
    are reduced in one `tensor_model_parallel_all_reduce` per chunk (144 KiB
    per BF16 token for Ergo), followed by exact local Ergo per-expert fp32 RMSNorm
    and routing weight combine. Large prefill collectives use PyNCCL.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Any,
        prefix: str = "",
        sequence_parallel: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        if sequence_parallel:
            raise NotImplementedError("ErgoExl3TPMoEFeedForward does not use sequence_parallel")
        quant_cfg = vllm_config.quant_config
        assert quant_cfg is not None
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        hidden_size = int(config.hidden_size)
        num_experts = int(config.num_experts)
        moe_inter = int(config.moe_intermediate_size)
        self.ep4_mode = os.environ.get("SPARK_ERGO_EP4_MOE", "0") == "1" and tp_size > 1
        if self.ep4_mode:
            if num_experts % tp_size != 0 or moe_inter % 128 != 0:
                raise ValueError(
                    f"EP4 MoE requires num_experts={num_experts} divisible by tp_size={tp_size} "
                    f"and moe_intermediate_size={moe_inter} divisible by 128"
                )
            local_experts = num_experts // tp_size
            inter_local = moe_inter
            self.expert_start = tp_rank * local_experts
            self.expert_end = self.expert_start + local_experts
        else:
            if moe_inter % tp_size != 0 or (moe_inter // tp_size) % 128 != 0:
                raise ValueError(
                    f"TP MoE requires moe_intermediate_size={moe_inter} / tp_size={tp_size} "
                    "to be a multiple of 128 (Hadamard block)"
                )
            local_experts = num_experts
            inter_local = moe_inter // tp_size
            self.expert_start = 0
            self.expert_end = num_experts

        self.eps = float(config.rms_norm_eps)
        self.n_logical_experts = num_experts
        self.n_redundant_experts = 0
        self.n_physical_experts = local_experts
        self.n_local_physical_experts = local_experts
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(config.moe_routed_scaling_factor or 1.0)
        self.prefix = prefix
        self.fuses_shared_expert = False
        self.is_sequence_parallel = False
        self.experts = _TPMoEExpertsProxy(self)  # type: ignore[assignment]
        self.expert_map = None

        self.gate_kernel = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.expert_output_norm_scale = nn.Parameter(
            torch.empty(local_experts, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )

        k_up, k_down = resolve_moe_bits_for_prefix(quant_cfg.parsed, prefix)
        self.k_up = int(k_up)
        self.k_down = int(k_down)
        self.mul1 = bool(quant_cfg.parsed["mul1"])
        self.mcg = bool(quant_cfg.parsed["mcg"])
        self.inter_local = inter_local

        h_tiles = hidden_size // TILE
        i_tiles = inter_local // TILE
        self.register_parameter(
            "up_trellis",
            nn.Parameter(
                torch.empty((local_experts, h_tiles, i_tiles, TILE * self.k_up), dtype=torch.int16),
                requires_grad=False,
            ),
        )
        self.register_parameter(
            "up_suh",
            nn.Parameter(torch.empty((local_experts, hidden_size), dtype=torch.float16), requires_grad=False),
        )
        self.register_parameter(
            "up_svh",
            nn.Parameter(torch.empty((local_experts, inter_local), dtype=torch.float16), requires_grad=False),
        )
        self.register_parameter(
            "down_trellis",
            nn.Parameter(
                torch.empty((local_experts, i_tiles, h_tiles, TILE * self.k_down), dtype=torch.int16),
                requires_grad=False,
            ),
        )
        self.register_parameter(
            "down_suh",
            nn.Parameter(torch.empty((local_experts, inter_local), dtype=torch.float16), requires_grad=False),
        )
        self.register_parameter(
            "down_svh",
            nn.Parameter(torch.empty((local_experts, hidden_size), dtype=torch.float16), requires_grad=False),
        )
        self._exl3_up_ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._exl3_down_ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._exl3_mixedk_bits: tuple[torch.Tensor, torch.Tensor] | None = None
        self._exl3_safe_up_svh: torch.Tensor | None = None
        self._exl3_up_inv_scale_sq: torch.Tensor | None = None

        linear_quant_config = _non_expert_linear_quant_config(quant_cfg)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        # Reduce shared_down_proj together with the 8 routed experts in ONE TP AllReduce.
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            quant_config=linear_quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def physical_to_local_slot(self) -> list[int]:
        return list(range(self.n_physical_experts))

    def process_weights_after_loading(self) -> None:
        safe_up_svh, up_inv_scale_sq = prepare_safe_moe_up_svh(self.up_svh, self.down_suh)
        self._exl3_safe_up_svh = safe_up_svh if up_inv_scale_sq is not None else None
        self._exl3_up_inv_scale_sq = up_inv_scale_sq
        self._exl3_up_ptrs = build_mgemm_ptr_tables(self.up_trellis, self.up_suh, safe_up_svh)
        self._exl3_down_ptrs = build_mgemm_ptr_tables(
            self.down_trellis, self.down_suh, self.down_svh
        )
        self._exl3_mixedk_bits = build_mixedk_bit_tables(self.up_trellis, self.k_up, self.k_down)

    def _ensure_ptr_tables(self) -> None:
        if self._exl3_up_ptrs is None or self._exl3_up_ptrs[0].device != self.up_trellis.device:
            self.process_weights_after_loading()

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """TP-sharded shared expert before its output norm, fusing ReLU^2 + FP8 quant on prefill."""
        up, _ = self.shared_up_proj(x)
        min_tokens = int(os.environ.get("SPARK_ERGO_FUSED_SHARED_ACT_MIN_TOKENS", "256"))
        if (
            os.environ.get("SPARK_ERGO_FUSED_SHARED_ACT", "1") == "1"
            and up.is_cuda
            and up.shape[0] >= min_tokens
            and not torch.cuda.is_current_stream_capturing()
        ):
            from spark_ergo.vllm_plugin.fused_prefill_ops import (
                shared_down_proj_from_preact,
            )

            return shared_down_proj_from_preact(self.shared_down_proj, up)
        shared, _ = self.shared_down_proj(torch.relu(up).square())
        return shared

    def _combine_shared_and_routed(
        self, routed: torch.Tensor, shared: torch.Tensor
    ) -> torch.Tensor:
        """Apply Ergo's exact FP32 shared output RMSNorm + BF16 sum to routed output.

        Matches `vllm.models.ergo.ops.residual_norm`:
        `bf16(routed + bf16(shared / rms(shared) * shared_scale))`.
        """
        s = shared.float()
        s = (
            s
            * torch.rsqrt(s.square().mean(-1, keepdim=True) + self.eps)
            * self.shared_expert_output_norm.scale.float()
        ).to(routed.dtype)
        return (routed.float() + s.float()).to(routed.dtype)

    def _forward_chunk_ep4(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Replicated-input EP4 MoE: 0-byte dispatch, local per-expert RMSNorm, 2-row AllReduce/RS."""
        self._ensure_ptr_tables()
        assert self._exl3_up_ptrs is not None and self._exl3_down_ptrs is not None
        num_tokens = x.shape[0]
        tp_size = get_tensor_model_parallel_world_size()
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        prof = (
            not capturing
            and num_tokens >= 1024
            and os.environ.get("SPARK_ERGO_PROFILE_PREFILL") == "1"
            and x.is_cuda
        )
        if prof:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev3 = torch.cuda.Event(enable_timing=True)
            ev4 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        shared_partial = self._shared_expert(x)
        router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
        topk_weights, topk_ids = ergo_route(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )
        in_range = (topk_ids >= self.expert_start) & (topk_ids < self.expert_end)
        local_ids = torch.where(
            in_range, topk_ids - self.expert_start, torch.full_like(topk_ids, -1)
        )
        if prof:
            ev1.record()

        fp8_min_tokens = int(os.environ.get("SPARK_ERGO_FP8_PREFILL_MIN_TOKENS", "64"))
        use_fp8_prefill = (
            not capturing
            and num_tokens >= fp8_min_tokens
            and os.environ.get("SPARK_ERGO_FP8_PREFILL", "1") == "1"
            and x.is_cuda
            and torch.cuda.get_device_capability(x.device) == (12, 1)
            and self.mcg != self.mul1
            and 2 <= self.k_up <= 4
            and 2 <= self.k_down <= 4
            and self._exl3_mixedk_bits is not None
        )
        num_valid_prof = 0
        if use_fp8_prefill:
            from spark_ergo.vllm_plugin.grouped_prefill import grouped_prefill_fp8_compact

            compact_out, slot_pos = grouped_prefill_fp8_compact(
                x,
                local_ids,
                self._exl3_up_ptrs,
                self._exl3_down_ptrs,
                self._exl3_mixedk_bits,
                self.inter_local,
                self.mul1,
                self._exl3_up_inv_scale_sq,
            )
            if prof:
                num_valid_prof = int(compact_out.shape[0])
                ev2.record()
            routed_local = ergo_ep_rmsnorm_combine_compact(
                compact_out,
                self.expert_output_norm_scale,
                slot_pos,
                local_ids,
                topk_weights,
                eps=self.eps,
                out_dtype=x.dtype,
            )
            del compact_out, slot_pos
        else:
            routed_slots = exl3_ergo_tp_moe_partial_op(
                x=x,
                topk_ids=local_ids,
                up_trellis=self.up_trellis,
                up_suh=self.up_suh,
                up_svh=self.up_svh,
                down_trellis=self.down_trellis,
                down_suh=self.down_suh,
                down_svh=self.down_svh,
                up_ptrs=self._exl3_up_ptrs,
                down_ptrs=self._exl3_down_ptrs,
                mixedk_bits=self._exl3_mixedk_bits,
                up_inv_scale_sq=self._exl3_up_inv_scale_sq,
                mul1=self.mul1,
                mcg=self.mcg,
            )
            if prof:
                ev2.record()
            routed_local = ergo_expert_rmsnorm_combine(
                routed_slots,
                self.expert_output_norm_scale,
                local_ids,
                topk_weights,
                eps=self.eps,
                out_dtype=x.dtype,
                mask_negative=True,
            )
            del routed_slots
        if prof:
            ev3.record()

        # Pack ONLY [shared_partial, routed_local] ([T, 2, H]) -> 4.5x smaller than TP4 [T, 9, H]!
        pair = torch.stack([shared_partial, routed_local], dim=1)
        del shared_partial, routed_local

        rs_min_tokens = int(os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS_MIN_TOKENS", "64"))
        if (
            os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS", "1") == "1"
            and tp_size > 1
            and not capturing
            and num_tokens >= rs_min_tokens
        ):
            rem = num_tokens % tp_size
            if rem != 0:
                pad = torch.zeros(
                    (tp_size - rem, 2, x.shape[1]), dtype=pair.dtype, device=pair.device
                )
                pair = torch.cat([pair, pad], dim=0)
            local_pair = tensor_model_parallel_reduce_scatter(pair, dim=0)
            del pair
            combined_local = self._combine_shared_and_routed(
                local_pair[:, 1, :], local_pair[:, 0, :]
            )
            del local_pair
            combined = tensor_model_parallel_all_gather(combined_local, dim=0)
            if rem != 0:
                combined = combined[:num_tokens]
            out_pair = (combined, None)
        else:
            pair = tensor_model_parallel_all_reduce(pair)
            out_pair = (pair[:, 1, :], pair[:, 0, :])

        if prof:
            ev4.record()
            ev4.synchronize()
            acc = getattr(type(self), "_prof_acc", None)
            if acc is None or self.prefix.endswith(".layers.1.feed_forward"):
                acc = {
                    "layers": 0, "tokens": num_tokens, "between": 0.0,
                    "shared": 0.0, "moe": 0.0, "norm": 0.0, "comm": 0.0,
                    "valid_sum": 0, "valid_max": 0, "last_ev": None,
                }
                type(self)._prof_acc = acc
            if acc["last_ev"] is not None:
                acc["between"] += acc["last_ev"].elapsed_time(ev0)
            acc["layers"] += 1
            acc["shared"] += ev0.elapsed_time(ev1)
            acc["moe"] += ev1.elapsed_time(ev2)
            acc["norm"] += ev2.elapsed_time(ev3)
            acc["comm"] += ev3.elapsed_time(ev4)
            acc["valid_sum"] += num_valid_prof
            acc["valid_max"] = max(acc["valid_max"], num_valid_prof)
            acc["last_ev"] = ev4
            if self.prefix.endswith(".layers.63.feed_forward"):
                r = get_tensor_model_parallel_rank()
                tot = acc["between"] + acc["shared"] + acc["moe"] + acc["norm"] + acc["comm"]
                print(
                    f"[spark-ergo-prof] rank={r} T={acc['tokens']} L={acc['layers']} "
                    f"total={tot:.1f}ms between={acc['between']:.1f}ms shared={acc['shared']:.1f}ms "
                    f"moe={acc['moe']:.1f}ms norm={acc['norm']:.1f}ms comm={acc['comm']:.1f}ms "
                    f"valid_mean={acc['valid_sum']/max(1,acc['layers']):.0f} valid_max={acc['valid_max']}",
                    flush=True,
                )
        return out_pair

    def _forward_chunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if getattr(self, "ep4_mode", False):
            return self._forward_chunk_ep4(x)
        self._ensure_ptr_tables()
        assert self._exl3_up_ptrs is not None and self._exl3_down_ptrs is not None
        num_tokens, hidden = x.shape
        tp_size = get_tensor_model_parallel_world_size()
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()

        fp8_min_tokens = int(os.environ.get("SPARK_ERGO_FP8_PREFILL_MIN_TOKENS", "64"))
        rs_min_tokens = int(os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS_MIN_TOKENS", "64"))
        use_fp8_ring_rs = (
            not capturing
            and tp_size == 4
            and num_tokens >= max(fp8_min_tokens, rs_min_tokens)
            and os.environ.get("SPARK_ERGO_FP8_PREFILL", "0") == "1"
            and os.environ.get("SPARK_ERGO_FP8_RING_RS", "0") == "1"
            and os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS", "1") == "1"
            and x.is_cuda
            and torch.cuda.get_device_capability(x.device) == (12, 1)
            and self.mcg != self.mul1
            and 2 <= self.k_up <= 4
            and 2 <= self.k_down <= 4
            and self._exl3_mixedk_bits is not None
        )
        if use_fp8_ring_rs:
            from spark_ergo.vllm_plugin.grouped_prefill import (
                _workspace,
                fp8_b128_row_bytes,
                grouped_prefill_fp8_tp4_pack,
                pack_bf16_to_fp8_b128,
                ring_fp8_b128_reduce_scatter_fused,
            )

            prof = (
                num_tokens >= 1024
                and os.environ.get("SPARK_ERGO_PROFILE_PREFILL") == "1"
            )
            if prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            shared_partial = self._shared_expert(x)
            router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
            topk_weights, topk_ids = ergo_route(
                router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
            )
            if prof:
                ev1.record()

            # Pad to a multiple of 2 * tp_size = 8 for balanced CW/CCW ring halves.
            pad_mult = 2 * tp_size
            rem = num_tokens % pad_mult
            t_pad = num_tokens if rem == 0 else num_tokens + (pad_mult - rem)
            row_bytes = fp8_b128_row_bytes(hidden)
            pack_buf = _workspace(
                "pack_buf", (t_pad, self.top_k + 1, row_bytes), torch.uint8, x.device
            )
            if rem != 0:
                pack_buf[num_tokens:].zero_()
            pack_bf16_to_fp8_b128(shared_partial, pack_buf, slot_idx=0)
            del shared_partial
            grouped_prefill_fp8_tp4_pack(
                x,
                topk_ids,
                self._exl3_up_ptrs,
                self._exl3_down_ptrs,
                self._exl3_mixedk_bits,
                self.inter_local,
                self.mul1,
                self._exl3_up_inv_scale_sq,
                pack_buf,
            )
            if prof:
                ev2.record()

            chunk = t_pad // tp_size
            tp_rank = get_tensor_model_parallel_rank()
            start = tp_rank * chunk
            valid_n = max(0, min(chunk, num_tokens - start))
            ids_slice = topk_ids[start : start + valid_n] if valid_n > 0 else topk_ids[:0]
            weights_slice = (
                topk_weights[start : start + valid_n] if valid_n > 0 else topk_weights[:0]
            )
            combined_local = ring_fp8_b128_reduce_scatter_fused(
                pack_buf.view(tp_size, chunk, self.top_k + 1, row_bytes),
                hidden,
                self.expert_output_norm_scale,
                self.shared_expert_output_norm.scale,
                ids_slice,
                weights_slice,
                valid_n,
                self.eps,
            )
            del pack_buf
            if prof:
                ev3.record()

            combined = tensor_model_parallel_all_gather(combined_local, dim=0)
            if rem != 0:
                combined = combined[:num_tokens]
            if prof:
                ev4.record()
                ev4.synchronize()
                acc = getattr(type(self), "_prof_acc", None)
                if acc is None or self.prefix.endswith(".layers.1.feed_forward"):
                    acc = {
                        "layers": 0, "tokens": num_tokens, "between": 0.0,
                        "shared": 0.0, "moe": 0.0, "rs": 0.0, "norm_ag": 0.0,
                        "last_ev": None,
                    }
                    type(self)._prof_acc = acc
                if acc["last_ev"] is not None:
                    acc["between"] += acc["last_ev"].elapsed_time(ev0)
                acc["layers"] += 1
                acc["shared"] += ev0.elapsed_time(ev1)
                acc["moe"] += ev1.elapsed_time(ev2)
                acc["rs"] += ev2.elapsed_time(ev3)
                acc["norm_ag"] += ev3.elapsed_time(ev4)
                acc["last_ev"] = ev4
                if self.prefix.endswith(".layers.63.feed_forward"):
                    tot = acc["between"] + acc["shared"] + acc["moe"] + acc["rs"] + acc["norm_ag"]
                    print(
                        f"[spark-ergo-prof] rank={tp_rank} T={acc['tokens']} L={acc['layers']} "
                        f"total={tot:.1f}ms between={acc['between']:.1f}ms shared={acc['shared']:.1f}ms "
                        f"moe={acc['moe']:.1f}ms fp8_rs={acc['rs']:.1f}ms norm_ag={acc['norm_ag']:.1f}ms",
                        flush=True,
                    )
            return combined, None

        shared_partial = self._shared_expert(x)
        router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
        topk_weights, topk_ids = ergo_route(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )
        use_decode_sm121 = (
            os.environ.get("SPARK_ERGO_DECODE_MOE_SM121", "0") == "1"
            and 1 <= num_tokens <= 64
            and x.is_cuda
            and torch.cuda.get_device_capability(x.device) == (12, 1)
            and self.mcg != self.mul1
            and 2 <= self.k_up <= 4
            and 2 <= self.k_down <= 4
            and self._exl3_mixedk_bits is not None
        )
        if use_decode_sm121:
            from spark_ergo.vllm_plugin.decode_moe_sm121 import decode_moe_sm121_into

            routes = torch.empty(
                (num_tokens, self.top_k + 1, hidden), dtype=x.dtype, device=x.device
            )
            decode_moe_sm121_into(
                x,
                topk_ids,
                self._exl3_up_ptrs,
                self._exl3_down_ptrs,
                self._exl3_mixedk_bits,
                self.inter_local,
                self.mul1,
                self._exl3_up_inv_scale_sq,
                routes,
                slot_offset=1,
                shared_partial=shared_partial.contiguous(),
            )
            del shared_partial
        else:
            routed_partial = exl3_ergo_tp_moe_partial_op(
                x=x,
                topk_ids=topk_ids,
                up_trellis=self.up_trellis,
                up_suh=self.up_suh,
                up_svh=self.up_svh,
                down_trellis=self.down_trellis,
                down_suh=self.down_suh,
                down_svh=self.down_svh,
                up_ptrs=self._exl3_up_ptrs,
                down_ptrs=self._exl3_down_ptrs,
                mixedk_bits=self._exl3_mixedk_bits,
                up_inv_scale_sq=self._exl3_up_inv_scale_sq,
                mul1=self.mul1,
                mcg=self.mcg,
            )
            routes = torch.cat([shared_partial.unsqueeze(1), routed_partial], dim=1)
            # The collective may allocate an output as large as the packed routes.
            del shared_partial, routed_partial

        decode_rs_min_tokens = int(os.environ.get("SPARK_ERGO_DECODE_RS_MIN_TOKENS", "0"))
        use_rs = (
            os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS", "1") == "1"
            and tp_size > 1
            and (
                (not capturing and num_tokens >= rs_min_tokens)
                or (
                    decode_rs_min_tokens > 0
                    and num_tokens >= decode_rs_min_tokens
                    and num_tokens % tp_size == 0
                )
            )
        )
        if use_rs:
            # Row-sharded ReduceScatter(dim=0) cuts ring traffic by 44.4%
            # (reduce_scatter [T, K+1, H] + all_gather [T/TP, H] vs all_reduce [T, K+1, H])
            # and runs expert + shared RMSNorm on 1/TP of the rows per rank.
            # For tp_size-aligned decode/verify batches (e.g. T=16, 32, 48, 64), both
            # PyNCCL reduce_scatter and Sparknet/PyNCCL all_gather are CUDAGraph-safe.
            rem = num_tokens % tp_size
            if rem != 0:
                pad_rows = tp_size - rem
                pad = torch.zeros(
                    (pad_rows, routes.shape[1], routes.shape[2]),
                    dtype=routes.dtype,
                    device=routes.device,
                )
                routes = torch.cat([routes, pad], dim=0)
            local_routes = tensor_model_parallel_reduce_scatter(routes, dim=0)
            del routes
            chunk = local_routes.shape[0]
            tp_rank = get_tensor_model_parallel_rank()
            start = tp_rank * chunk
            valid_n = max(0, min(chunk, num_tokens - start))
            if valid_n == chunk:
                routed_local = ergo_expert_rmsnorm_combine(
                    local_routes[:, 1:, :],
                    self.expert_output_norm_scale,
                    topk_ids[start : start + chunk],
                    topk_weights[start : start + chunk],
                    eps=self.eps,
                    out_dtype=x.dtype,
                )
                combined_local = self._combine_shared_and_routed(
                    routed_local, local_routes[:, 0, :]
                )
            elif valid_n > 0:
                combined_local = torch.zeros(
                    (chunk, x.shape[1]), dtype=x.dtype, device=x.device
                )
                routed_valid = ergo_expert_rmsnorm_combine(
                    local_routes[:valid_n, 1:, :],
                    self.expert_output_norm_scale,
                    topk_ids[start : start + valid_n],
                    topk_weights[start : start + valid_n],
                    eps=self.eps,
                    out_dtype=x.dtype,
                )
                combined_local[:valid_n] = self._combine_shared_and_routed(
                    routed_valid, local_routes[:valid_n, 0, :]
                )
            else:
                combined_local = torch.zeros(
                    (chunk, x.shape[1]), dtype=x.dtype, device=x.device
                )
            del local_routes
            combined = tensor_model_parallel_all_gather(combined_local, dim=0)
            if rem != 0:
                combined = combined[:num_tokens]
            return combined, None

        routes = tensor_model_parallel_all_reduce(routes)
        shared = routes[:, 0, :]
        routed_full = routes[:, 1:, :]
        routed = ergo_expert_rmsnorm_combine(
            routed_full,
            self.expert_output_norm_scale,
            topk_ids,
            topk_weights,
            eps=self.eps,
            out_dtype=x.dtype,
        )
        return routed, shared

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = torch.mm(x, self.gate_kernel.t(), out_dtype=torch.float32)
        return ergo_route(
            router_logits, self.router_bias, self.top_k, self.routed_scaling_factor
        )

    def _use_pipelined_prefill(self, x: torch.Tensor) -> bool:
        """True when `forward(x)` runs the pipelined TP4 FP8 ring prefill (`_pipelined_prefill`)."""
        if not (
            x.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and not getattr(self, "ep4_mode", False)
            and get_tensor_model_parallel_world_size() == 4
            and x.shape[0] >= int(os.environ.get("SPARK_ERGO_FP8_PREFILL_PIPELINED_MIN_TOKENS", "1024"))
            and os.environ.get("SPARK_ERGO_FP8_PREFILL_PIPELINED", "1") == "1"
            and os.environ.get("SPARK_ERGO_FP8_PREFILL", "0") == "1"
            and os.environ.get("SPARK_ERGO_FP8_RING_RS", "0") == "1"
            and os.environ.get("SPARK_ERGO_TP_MOE_PREFILL_RS", "1") == "1"
            and torch.cuda.get_device_capability(x.device) == (12, 1)
            and self.mcg != self.mul1
            and 2 <= self.k_up <= 4
            and 2 <= self.k_down <= 4
        ):
            return False
        self._ensure_ptr_tables()
        return self._exl3_mixedk_bits is not None

    def _pipelined_prefill(self, x: torch.Tensor, x_chunks_fn: Any = None, defer_tail_wait: bool = False) -> Any:
        from spark_ergo.vllm_plugin.grouped_prefill import grouped_prefill_fp8_tp4_pipelined

        return grouped_prefill_fp8_tp4_pipelined(
            x,
            self._shared_expert,
            self._route,
            self._exl3_up_ptrs,
            self._exl3_down_ptrs,
            self._exl3_mixedk_bits,
            self.inter_local,
            self.mul1,
            self._exl3_up_inv_scale_sq,
            self.expert_output_norm_scale,
            self.shared_expert_output_norm.scale,
            self.eps,
            x_chunks_fn=x_chunks_fn,
            defer_tail_wait=defer_tail_wait,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._use_pipelined_prefill(x):
            return self._pipelined_prefill(x), None
        num_tokens = x.shape[0]
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        chunk_tokens = int(os.environ.get("SPARK_ERGO_TP_MOE_CHUNK_TOKENS", "256"))
        if num_tokens <= chunk_tokens or capturing:
            return self._forward_chunk(x)
        routed_out = torch.empty_like(x)
        shared_out: torch.Tensor | None = None
        fused_shared = False
        for s in range(0, num_tokens, chunk_tokens):
            e = min(s + chunk_tokens, num_tokens)
            r_c, sh_c = self._forward_chunk(x[s:e])
            if sh_c is None:
                if not fused_shared and shared_out is not None:
                    # Merge any prior unfused chunks so the whole batch uses one contract.
                    routed_out[:s].copy_(
                        self._combine_shared_and_routed(routed_out[:s], shared_out[:s])
                    )
                    shared_out = None
                fused_shared = True
                routed_out[s:e].copy_(r_c)
            elif fused_shared:
                routed_out[s:e].copy_(self._combine_shared_and_routed(r_c, sh_c))
            else:
                if shared_out is None:
                    shared_out = torch.empty_like(x)
                routed_out[s:e].copy_(r_c)
                shared_out[s:e].copy_(sh_c)
        return routed_out, shared_out


_WO_OVERLAP_PARAMS = ["positions", "residual", "attention_input", "next_norm"]
_WO_OVERLAP_ATTRS = (
    "attention", "post_attention_norm", "post_attention_residual", "ffn_norm", "post_ffn_norm", "post_ffn_residual",
)
_RESIDUAL_NORM_OUT_ARGS = (
    "branch", "shared", "shared_scale", "post_weight", "branch_coef", "residual_coef", "residual", "next_weight",
    "eps", "residual_out", "next_input",
)


def _residual_norm_out_op() -> Any:
    """Upstream's out-param `residual_norm` kernel op when its schema is the expected one, else None."""
    try:
        op = torch.ops.vllm.ergo_residual_norm
        names = tuple(arg.name for arg in op.default._schema.arguments)
    except (AttributeError, RuntimeError):
        return None
    return op if names == _RESIDUAL_NORM_OUT_ARGS else None


def _norm_eps(norm: Any) -> float:
    eps = getattr(norm, "variance_epsilon", None)
    return norm.eps if eps is None else eps


def _residual_norm_rows(
    op: Any, residual_out: torch.Tensor, branch: torch.Tensor, residual: torch.Tensor,
    post_weight: torch.Tensor, branch_coef: torch.Tensor, residual_coef: torch.Tensor,
    next_weight: torch.Tensor, eps: float, next_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ergo `residual_norm` (per-row kernel) on a row block: writes the new residual into the `residual_out` view,
    returns the next projection's input (written into `next_out` when given). With `op` the kernel writes both in
    place; otherwise they are copied."""
    if op is None:
        new_residual, next_input = _ergo_model_mod.residual_norm(
            branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps
        )
        residual_out.copy_(new_residual)
        if next_out is None:
            return next_input
        next_out.copy_(next_input)
        return next_out
    next_input = torch.empty_like(branch) if next_out is None else next_out
    op(branch, None, None, post_weight, branch_coef, residual_coef, residual, next_weight, eps, residual_out, next_input)
    return next_input


def _wo_overlap_bounds(block: nn.Module, x: torch.Tensor) -> list[tuple[int, int]] | None:
    """Row bounds of the MoE's 2 pipelined prefill micro-chunks when the wo/MoE overlap applies, else None."""
    wo = block.attention.wo
    if (
        os.environ.get("SPARK_ERGO_PREFILL_WO_OVERLAP", "1") != "1"
        or wo.bias is not None
        or not getattr(wo, "reduce_results", True)
        or not getattr(wo, "input_is_parallel", True)
        or not block.feed_forward._use_pipelined_prefill(x)
    ):
        return None
    from spark_ergo.vllm_plugin.grouped_prefill import _micro_chunk_plan

    plan = _micro_chunk_plan(x.shape[0], None, 0)
    return [(lo, hi) for lo, hi, _, _ in plan] if len(plan) == 2 else None


@contextlib.contextmanager
def _forward_replaced(module: nn.Module, fn: Any) -> Iterator[None]:
    """Route `module(...)` to `fn` inside the block, then restore whatever instance `forward` was there before."""
    prev = module.__dict__.get("forward")
    module.forward = fn
    try:
        yield
    finally:
        if prev is None:
            del module.forward
        else:
            module.forward = prev


def _attention_with_split_wo(
    block: nn.Module, positions: torch.Tensor, attention_input: torch.Tensor, wo_forward: Any
) -> None:
    """Run upstream attention with only `wo`'s call replaced by `wo_forward` (input -> reduced output view), and
    check that attention returns that view untouched."""
    wo = block.attention.wo
    seen: list[Any] = []

    def call(x: torch.Tensor) -> Any:
        branch = wo_forward(x)
        seen.append(branch)
        return (branch, None) if getattr(wo, "return_bias", True) else branch

    with _forward_replaced(wo, call):
        branch = block.attention(positions, attention_input)
    if len(seen) != 1 or branch is not seen[0]:
        raise RuntimeError(
            f"{type(block.attention).__name__}.forward post-processes wo's output; set SPARK_ERGO_PREFILL_WO_OVERLAP=0"
        )


@dataclasses.dataclass
class _PendingTail:
    """A block's MoE output whose second micro-chunk is still on the comm stream, and the post-FFN norm owed on it.

    `residual` / `next_input` are the (unfilled) outputs the block returned; the next block fills them per
    micro-chunk once `done[h]` (comm stream) has fired."""

    residual: torch.Tensor
    next_input: torch.Tensor
    ffn_out: torch.Tensor
    mid_residual: torch.Tensor
    norm: Any
    mix: Any
    next_weight: torch.Tensor
    done: list[Any]
    bounds: list[tuple[int, int]]


def _finish_pending_rows(rn_op: Any, pend: _PendingTail, h: int) -> None:
    lo, hi = pend.bounds[h]
    torch.cuda.current_stream(pend.ffn_out.device).wait_event(pend.done[h])
    _residual_norm_rows(
        rn_op, pend.residual[lo:hi], pend.ffn_out[lo:hi], pend.mid_residual[lo:hi], pend.norm.weight,
        pend.mix.branch_coefficient, pend.mix.residual_coefficient, pend.next_weight, _norm_eps(pend.norm),
        next_out=pend.next_input[lo:hi],
    )


def _moe_and_post_ffn_norm(
    block: nn.Module, rn_op: Any, residual: torch.Tensor, attention_input: torch.Tensor, wo_out: torch.Tensor,
    wo_done: list[Any], bounds: list[tuple[int, int]], next_norm: nn.Module, defer: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, _PendingTail | None]:
    """Post-attention norm per micro-chunk (once its wo AllReduce is done), the pipelined MoE, then the post-FFN norm.

    With `defer`, the MoE's last micro-chunk is left on the comm stream: the returned outputs are unfilled and the
    `_PendingTail` says how to fill them."""
    new_residual = torch.empty_like(residual)
    norm, mix = block.post_attention_norm, block.post_attention_residual

    def ffn_input(idx: int, lo: int, hi: int) -> torch.Tensor:
        assert (lo, hi) == bounds[idx]
        torch.cuda.current_stream(wo_out.device).wait_event(wo_done[idx])
        return _residual_norm_rows(
            rn_op, new_residual[lo:hi], wo_out[lo:hi], residual[lo:hi], norm.weight,
            mix.branch_coefficient, mix.residual_coefficient, block.ffn_norm.weight, _norm_eps(norm),
        )

    result = block.feed_forward._pipelined_prefill(attention_input, x_chunks_fn=ffn_input, defer_tail_wait=defer)
    norm, mix = block.post_ffn_norm, block.post_ffn_residual
    if not defer:
        new, next_input = _ergo_model_mod.residual_norm(
            result, new_residual, norm.weight, mix.branch_coefficient, mix.residual_coefficient,
            next_norm.weight, _norm_eps(norm),
        )
        return new, next_input, None
    ffn_out, done = result
    pend = _PendingTail(
        torch.empty_like(residual), torch.empty_like(ffn_out), ffn_out, new_residual, norm, mix, next_norm.weight,
        done, bounds,
    )
    return pend.residual, pend.next_input, pend


def _wo_overlap_forward(
    block: nn.Module, forward: Any, rn_op: Any,
    positions: torch.Tensor, residual: torch.Tensor, attention_input: torch.Tensor, next_norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MoE block forward for 2-micro-chunk prefill: attention `wo` runs per MoE micro-chunk and its AllReduce for
    chunk 1 overlaps the post-attention norm and MoE compute of chunk 0.

    Upstream attention code runs unchanged; only `wo`'s call is replaced, by a per-chunk local GEMM whose AllReduce
    goes on the ring comm stream right ahead of the MoE ring. Every later op is per row, so each row sees the
    upstream math. Falls back to `forward` whenever the MoE would not take the 2-chunk pipelined prefill.
    """
    bounds = _wo_overlap_bounds(block, attention_input)
    if bounds is None:
        return forward(positions, residual, attention_input, next_norm)
    from spark_ergo.vllm_plugin.grouped_prefill import tp4_allreduce_chunks_async

    reduced: list[Any] = []

    def wo_forward(x: torch.Tensor) -> torch.Tensor:
        # RowParallelLinear.forward with bias None and a TP-sharded input, AllReduce split by row chunk.
        reduced[:] = tp4_allreduce_chunks_async(block.attention.wo, x, bounds)
        return reduced[0]

    _attention_with_split_wo(block, positions, attention_input, wo_forward)
    out, done = reduced
    new, next_input, _ = _moe_and_post_ffn_norm(block, rn_op, residual, attention_input, out, done, bounds, next_norm)
    return new, next_input


_STAGE_C_UNSPLITTABLE = (
    "mm_prefix_range",
    "mm_prefix_range_tensor",
    "rswa_prefix_lens",
    "scheduler_metadata",
    "prefix_scheduler_metadata",
)


def _forward_context() -> Any:
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context()
    except (ImportError, AssertionError):
        return None


def _split_one_metadata(m: Any, num_tokens: int, mc: int) -> tuple[Any, Any] | None:
    """Triton attention metadata of a single-request causal prefill of `num_tokens` new tokens, split into the rows
    `[0, mc)` and `[mc, num_tokens)` run one after the other; None unless it is exactly that. No GPU sync.

    Half 0 writes KV slots `slot_mapping[:mc]` and attends to `[0, ctx + mc)`. Half 1 runs later on the same stream,
    writes `slot_mapping[mc:num_tokens]` and attends to `[0, ctx + num_tokens)`, half 0's KV included: per query row
    the same causal attention as the unsplit call."""
    n1 = num_tokens - mc
    try:
        qsl, seq_lens = m.query_start_loc, m.seq_lens
        slots = m.slot_mapping
        slots_ok = slots is None or (
            isinstance(slots, torch.Tensor) and slots.ndim == 1 and slots.shape[0] >= num_tokens
        )
        ok = (
            dataclasses.is_dataclass(m) and not isinstance(m, type)
            and type(m.num_actual_tokens) is int and m.num_actual_tokens == num_tokens
            and type(m.max_query_len) is int and m.max_query_len == num_tokens
            and type(m.max_seq_len) is int and m.max_seq_len >= num_tokens
            and tuple(qsl.shape) == (2,) and tuple(seq_lens.shape) == (1,) and slots_ok
            and getattr(m, "causal", True) is True
            and getattr(m, "use_cascade", False) is False
            and all(getattr(m, name, None) is None for name in _STAGE_C_UNSPLITTABLE)
        )
    except AttributeError:
        return None
    if not ok or not 0 < mc < num_tokens:
        return None
    m0, m1 = copy.copy(m), copy.copy(m)
    m0.num_actual_tokens = m0.max_query_len = mc
    m0.query_start_loc = qsl.clamp(max=mc)  # [0, T] -> [0, mc]
    m0.max_seq_len = m.max_seq_len - n1
    m0.seq_lens = seq_lens - n1  # ctx + mc
    m1.num_actual_tokens = m1.max_query_len = n1
    m1.query_start_loc = (qsl - mc).clamp(min=0)  # [0, T] -> [0, n1]
    if slots is not None:
        m0.slot_mapping = slots[:mc]
        m1.slot_mapping = slots[mc:num_tokens]
    return m0, m1


def _split_attn_metadata(meta: Any, num_tokens: int, mc: int) -> tuple[Any, Any] | None:
    """`forward_context.attn_metadata` (one metadata object, or a dict of them per layer) for each half, or None
    unless every metadata object is a splittable single-request causal prefill."""
    values = list(meta.values()) if isinstance(meta, dict) else [meta]
    halves: dict[int, tuple[Any, Any]] = {}
    for m in values:
        if id(m) not in halves:
            split = _split_one_metadata(m, num_tokens, mc)
            if split is None:
                return None
            halves[id(m)] = split
    if not halves:
        return None
    if isinstance(meta, dict):
        half0, half1 = ({name: halves[id(m)][h] for name, m in meta.items()} for h in range(2))
        return half0, half1
    return halves[id(meta)]


def _split_slot_mapping(slot_mapping: Any, num_tokens: int, mc: int) -> tuple[Any, Any] | None:
    """Split `forward_context.slot_mapping` (`dict[str, Tensor | None]` or `None`) into zero-copy row views for
    `[0, mc)` and `[mc, num_tokens)`. Returns `(None, None)` when `slot_mapping` is `None`, or `None` if unsupported."""
    if slot_mapping is None:
        return None, None
    if not isinstance(slot_mapping, dict):
        return None
    halves: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for v in slot_mapping.values():
        if v is None:
            continue
        if id(v) not in halves:
            if not isinstance(v, torch.Tensor) or v.ndim != 1 or v.shape[0] < num_tokens:
                return None
            halves[id(v)] = (v[:mc], v[mc:num_tokens])
    half0 = {k: (None if v is None else halves[id(v)][0]) for k, v in slot_mapping.items()}
    half1 = {k: (None if v is None else halves[id(v)][1]) for k, v in slot_mapping.items()}
    return half0, half1


def _stage_c_plan(block: nn.Module, x: torch.Tensor, state: dict) -> Any:
    """`(bounds, forward_context, attn_metadata, half_metadata, slot_mapping, half_slots)` when Stage C applies
    to `block` on `x`, else None.

    Needs the Stage B conditions (eager TP4 2-micro-chunk pipelined prefill, wo without bias) plus a forward context
    whose attention metadata (and optional per-layer `slot_mapping` dict) is one causal prefill request. The split
    is made once per forward context."""
    if os.environ.get("SPARK_ERGO_PREFILL_STAGE_C", "1") != "1":
        return None
    bounds = _wo_overlap_bounds(block, x)
    if bounds is None:
        return None
    fc = _forward_context()
    meta = getattr(fc, "attn_metadata", None)
    if meta is None:
        return None
    slot_mapping = getattr(fc, "slot_mapping", None)
    shape = (x.shape[0], bounds[0][1])
    cached = state["split"]
    if (
        cached is None
        or cached[0] is not fc
        or cached[1] is not meta
        or cached[2] is not slot_mapping
        or cached[3] != shape
    ):
        half_meta = _split_attn_metadata(meta, *shape)
        half_slots = _split_slot_mapping(slot_mapping, *shape) if half_meta is not None else None
        if half_meta is not None and half_slots is None and not state.get("slot_mapping_noted"):
            state["slot_mapping_noted"] = True
            print(
                f"[spark-ergo] prefill Stage C off: unsupported forward_context.slot_mapping "
                f"({type(slot_mapping).__name__})",
                flush=True,
            )
        cached = state["split"] = (fc, meta, slot_mapping, shape, half_meta, half_slots)
    if cached[4] is None or cached[5] is None:
        return None
    return bounds, fc, meta, cached[4], slot_mapping, cached[5]


def _stage_c_forward(
    block: nn.Module, forward: Any, rn_op: Any, state: dict, index: int,
    positions: torch.Tensor, residual: torch.Tensor, attention_input: torch.Tensor, next_norm: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MoE block forward with cross-layer two-micro-batch overlap (Stage C) on a single-request 2-chunk prefill.

    Attention runs once per micro-chunk with that half's attention metadata. The previous block left its last MoE
    micro-chunk (Ring-FP8-RS + AllGather) on the comm stream and returned unfilled `residual` / `attention_input`:
    its post-FFN norm on half 0, then this block's half-0 attention and wo GEMM (whose AllReduce is queued right
    behind that tail) run while the tail is on the wire. Only then does main wait for it and do half 1.

    This block defers its own tail the same way when the next block takes this path too and is not an aux
    hidden-state layer (the model loop reads that layer's input before calling it). Otherwise, or when Stage C does
    not apply, outputs are complete on return; Stage B (`_wo_overlap_forward`) is the fallback.
    """
    device = attention_input.device
    main = torch.cuda.current_stream(device)
    pend: _PendingTail | None = state["pending"]
    if pend is not None and pend.residual is not residual:
        # Left behind by a forward that raised: let the comm stream finish with its buffers before dropping them.
        main.wait_event(pend.done[-1])
        pend = state["pending"] = None
    plan = _stage_c_plan(block, attention_input, state)
    if plan is None:
        if pend is not None:
            for h in range(2):
                _finish_pending_rows(rn_op, pend, h)
            state["pending"] = None
        return _wo_overlap_forward(block, forward, rn_op, positions, residual, attention_input, next_norm)
    from spark_ergo.vllm_plugin.grouped_prefill import (
        get_ring_comm_stream,
        linear_apply_into,
        tp4_allreduce_rows_async,
    )

    bounds, fc, meta, halves, slot_mapping, slot_halves = plan
    num_tokens = attention_input.shape[0]
    if not state.get("stage_c_active_logged"):
        state["stage_c_active_logged"] = True
        print(f"[spark-ergo] prefill Stage C active (T={num_tokens}, mc={bounds[0][1]})", flush=True)
    wo = block.attention.wo
    if pend is None:
        main.wait_stream(get_ring_comm_stream(device))  # earlier comm users of the wo workspace are done
    # With a pending tail the previous block's MoE already made main wait for its own wo AllReduces, the last comm
    # use of the wo workspace; the tail itself only touches the MoE workspaces and its own output buffer.
    ws: list[Any] = [None]
    done: list[Any] = []
    for h, (lo, hi) in enumerate(bounds):
        if pend is not None:
            _finish_pending_rows(rn_op, pend, h)

        def wo_forward(x: torch.Tensor, lo: int = lo, hi: int = hi) -> torch.Tensor:
            ws[0] = linear_apply_into(wo, x, num_tokens, lo, ws[0])
            done.append(tp4_allreduce_rows_async(ws[0], lo, hi))
            return ws[0][lo:hi]

        fc.attn_metadata = halves[h]
        if slot_mapping is not None:
            fc.slot_mapping = slot_halves[h]
        try:
            _attention_with_split_wo(block, positions[lo:hi], attention_input[lo:hi], wo_forward)
        finally:
            fc.attn_metadata = meta
            if slot_mapping is not None:
                fc.slot_mapping = slot_mapping
    state["pending"] = None
    nxt = index + 1
    defer = (
        nxt in state["wrapped"]
        and nxt not in tuple(getattr(state["model"], "aux_hidden_state_layers", None) or ())
        and _stage_c_plan(state["layers"][nxt], attention_input, state) is not None
    )
    new, next_input, state["pending"] = _moe_and_post_ffn_norm(
        block, rn_op, residual, attention_input, ws[0], done, bounds, next_norm, defer
    )
    return new, next_input


def _install_fused_nope_qk_norm(layers: Iterable[nn.Module]) -> int:
    """Replace the 8-kernel PyTorch NoPE Q/K RMSNorm chain with a single Triton launch."""
    if os.environ.get("SPARK_ERGO_FUSED_NOPE_QK_NORM", "1") != "1":
        return 0
    count = 0
    for block in layers:
        attn = getattr(block, "attention", None)
        if (
            attn is None
            or getattr(attn, "rotary_emb", object()) is not None
            or getattr(attn, "sequence_parallel", True)
            or getattr(attn, "fuses_all_gather", True)
            or getattr(attn, "fuses_reduce_scatter", True)
            or not all(
                hasattr(attn, a)
                for a in ("wqkv", "attn", "wo", "q_norm", "k_norm", "eps", "q_size", "kv_size", "head_dim")
            )
        ):
            continue
        orig_forward = attn.forward

        def _nope_forward(
            positions: torch.Tensor,
            x: torch.Tensor,
            _attn: Any = attn,
            _orig: Any = orig_forward,
        ) -> torch.Tensor:
            min_tokens = int(os.environ.get("SPARK_ERGO_FUSED_NOPE_QK_NORM_MIN_TOKENS", "256"))
            if not x.is_cuda or x.shape[0] < min_tokens or torch.cuda.is_current_stream_capturing():
                return _orig(positions, x)
            from spark_ergo.vllm_plugin.fused_prefill_ops import fused_nope_qk_norm

            qkv, _ = _attn.wqkv(x)
            q, k, v = fused_nope_qk_norm(
                qkv,
                _attn.q_norm.weight,
                _attn.k_norm.weight,
                _attn.eps,
                _attn.q_size,
                _attn.kv_size,
                _attn.head_dim,
            )
            output = _attn.attn(q, k, v)
            output, _ = _attn.wo(output)
            return output

        attn.forward = _nope_forward  # type: ignore[method-assign]
        count += 1
    return count


def _install_wo_overlap(layers: Iterable[nn.Module], model: Any = None) -> int:
    """Route every TP MoE block's forward through `_stage_c_forward` (which falls back to `_wo_overlap_forward`).

    `layers` is the model's full layer list, in order; `model` supplies `aux_hidden_state_layers`. Returns the
    number of blocks wrapped."""
    layers = list(layers)
    blocks = [
        (i, b) for i, b in enumerate(layers) if isinstance(getattr(b, "feed_forward", None), ErgoExl3TPMoEFeedForward)
    ]
    for _, block in blocks:
        if (
            list(inspect.signature(block.forward).parameters) != _WO_OVERLAP_PARAMS
            or not all(hasattr(block, name) for name in _WO_OVERLAP_ATTRS)
            or not hasattr(block.attention, "wo")
        ):
            print(f"[spark-ergo] wo/MoE prefill overlap off: unexpected {type(block).__name__} layout", flush=True)
            return 0
    rn_op = _residual_norm_out_op()
    state = {"layers": layers, "model": model, "wrapped": {i for i, _ in blocks}, "pending": None, "split": None}
    for i, block in blocks:
        block.forward = functools.partial(_stage_c_forward, block, block.forward, rn_op, state, i)
    return len(blocks)


class ErgoExl3ForCausalLM(ErgoForCausalLM):
    """Extends vLLM's native `ErgoForCausalLM` with `ergoq-1` EXL3 checkpoints.

    Supports both:
    - TP4-balanced MoE (default when `--enable-expert-parallel` is omitted): every rank
      holds all 256 experts sliced to `I = 1024`, eliminating EP4 straggler variance and
      routing 100% of collectives over the single TP group (`SparknetOneShotAllReduce`).
    - EP4 MoE (when `--enable-expert-parallel` is enabled): 64 whole experts per rank.

    When `vllm_config.quant_config` is not `exl3`, delegates identically to
    `ErgoForCausalLM`.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        quant_cfg = vllm_config.quant_config
        is_ergoq_exl3 = (
            quant_cfg is not None
            and getattr(quant_cfg, "get_name", lambda: None)() == "exl3"
        )
        use_tp_moe = (
            is_ergoq_exl3
            and not vllm_config.parallel_config.enable_expert_parallel
            and get_tensor_model_parallel_world_size() > 1
        )
        if use_tp_moe:
            orig_moe_cls = _ergo_model_mod.ErgoMoEFeedForward
            _ergo_model_mod.ErgoMoEFeedForward = ErgoExl3TPMoEFeedForward  # type: ignore[misc]
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                _ergo_model_mod.ErgoMoEFeedForward = orig_moe_cls  # type: ignore[misc]
        else:
            super().__init__(vllm_config=vllm_config, prefix=prefix)

        self._is_ergoq_exl3 = is_ergoq_exl3
        self._use_tp_moe = use_tp_moe
        self._use_ep4_moe = use_tp_moe and os.environ.get("SPARK_ERGO_EP4_MOE", "0") == "1"
        if not self._is_ergoq_exl3:
            return
        _install_fused_nope_qk_norm(getattr(self.model, "layers", ()))
        if use_tp_moe and not self._use_ep4_moe:
            _install_wo_overlap(getattr(self.model, "layers", ()), self.model)

        # Mia keeps the native BF16 head and FP32 embeddings.
        if not quant_cfg.routed_only:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_cfg,
                prefix=f"{prefix}lm_head",
            )
            if os.environ.get("SPARK_ERGO_EMBED_BF16", "1") != "0":
                self.model.embed_tokens = VocabParallelEmbedding(
                    self.config.vocab_size,
                    self.config.hidden_size,
                    params_dtype=torch.bfloat16,
                    prefix=f"{prefix}model.embed_tokens",
                )
            # LogitsProcessor permits a head dtype override only for unquantized heads.
            if hasattr(self.logits_processor, "head_dtype"):
                self.logits_processor.head_dtype = None
        self._routed_only = quant_cfg.routed_only
        self._model_dir = Path(vllm_config.model_config.model)

        # Configure each EP4 MoE layer for ErgoExl3MoEMethod (TP4 MoE layers implement
        # `process_weights_after_loading` directly on `ErgoExl3TPMoEFeedForward`).
        if not self._use_tp_moe:
            for module in self.modules():
                if isinstance(module, ErgoMoEFeedForward):
                    routed = module.experts.routed_experts
                    routed.ergo_rms_norm_eps = self.config.rms_norm_eps

                    def _exl3_post_load(r: Any = routed) -> None:
                        r.quant_method.process_weights_after_loading(r)

                    module.process_weights_after_loading = _exl3_post_load  # type: ignore[method-assign]

    def _logical_to_local_slot(self) -> dict[int, int]:
        if getattr(self, "_use_ep4_moe", False):
            tp_rank = get_tensor_model_parallel_rank()
            tp_size = get_tensor_model_parallel_world_size()
            per_rank = int(self.config.num_experts) // tp_size
            start = tp_rank * per_rank
            return {start + slot: slot for slot in range(per_rank)}
        if getattr(self, "_use_tp_moe", False):
            return {e: e for e in range(int(self.config.num_experts))}
        return {logical: slot for _, slot, logical in self._initial_local_slots()}

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        if not self._is_ergoq_exl3:
            return super().is_unused_checkpoint_weight(name)
        if getattr(self, "_use_tp_moe", False) and not getattr(self, "_use_ep4_moe", False):
            return False
        parsed = parse_ergoq_checkpoint_key(name)
        if parsed.kind == "exl3_expert" and parsed.expert_id is not None:
            return parsed.expert_id not in self._logical_to_local_slot()
        return False

    @staticmethod
    def _stream_vocab_weight(
        module: VocabParallelEmbedding,
        fd: int,
        file_offset: int,
        meta: dict[str, Any],
        reusable: bytearray,
    ) -> None:
        rows, width = meta["shape"]
        dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
        if rows != module.org_vocab_size or width != module.weight.shape[1]:
            raise ValueError(f"Unexpected vocabulary weight shape: {meta['shape']}")
        shard = module.shard_indices
        start = shard.org_vocab_start_index
        end = shard.org_vocab_end_index
        row_bytes = width * torch.empty((), dtype=dtype).element_size()
        chunk_rows = max(1, (32 << 20) // row_bytes)
        param = module.weight.data
        for cur in range(start, end, chunk_rows):
            n_rows = min(end - cur, chunk_rows)
            offset = file_offset + cur * row_bytes
            buf = memoryview(reusable)[: n_rows * row_bytes]
            _pread_exact(fd, buf, offset)
            _fadvise_dontneed(fd, offset, len(buf))
            chunk = torch.frombuffer(buf, dtype=dtype).view(n_rows, width)
            if chunk.dtype != param.dtype:
                chunk = chunk.to(param.dtype)
            param[cur - start : cur - start + n_rows].copy_(chunk, non_blocking=True)
            if param.is_cuda:
                torch.cuda.synchronize(param.device)
        param[end - start :].zero_()

    def _iter_direct_ergoq_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Low-RAM sequential `preadv` + `POSIX_FADV_DONTNEED` safetensors streamer.

        Read file-offset-ordered batches with a 64 MiB reusable buffer.
        Stream each rank's vocabulary slices in 32 MiB chunks. Non-vocabulary
        tensors larger than the buffer use one temporary allocation.
        """
        shard_files = sorted(self._model_dir.glob("*.safetensors"))
        top_file = self._model_dir / "top.safetensors"
        layer_files = [p for p in shard_files if p != top_file]
        vocab_weights = {
            "tok_embeddings.weight": (self.model.embed_tokens, "__spark_ergo_loaded_embed__"),
        }
        if isinstance(self.lm_head, ParallelLMHead) and hasattr(self.lm_head, "weight"):
            vocab_weights["output.weight"] = (self.lm_head, "__spark_ergo_loaded_lm_weight__")

        t_start = time.perf_counter()
        slab_cap = 64 << 20  # 64 MiB reusable staging slab
        reusable = bytearray(slab_cap)

        for idx, path in enumerate(layer_files, 1):
            fd = os.open(str(path), os.O_RDONLY)
            try:
                hdr, data_base = _read_safetensors_header(fd)
                # Sort tensors by starting byte offset for strictly sequential NVMe I/O.
                entries = sorted(
                    (
                        (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]), name, meta)
                        for name, meta in hdr.items()
                        if name != "__metadata__"
                    ),
                    key=lambda item: item[0],
                )

                i = 0
                n_entries = len(entries)
                while i < n_entries:
                    s0, e0, name, meta = entries[i]
                    if name in vocab_weights:
                        module, marker = vocab_weights[name]
                        self._stream_vocab_weight(module, fd, data_base + s0, meta, reusable)
                        yield marker, torch.empty(0)
                        i += 1
                        continue
                    group_start = s0
                    group_end = e0
                    j = i + 1
                    # Coalesce contiguous/nearby tensors up to 64 MiB per read.
                    while (
                        j < n_entries
                        and entries[j][2] not in vocab_weights
                        and (entries[j][1] - group_start) <= slab_cap
                    ):
                        group_end = entries[j][1]
                        j += 1

                    span = group_end - group_start
                    if span > len(reusable):
                        tmp_buf = bytearray(span)
                        mv = memoryview(tmp_buf)
                    else:
                        tmp_buf = None
                        mv = memoryview(reusable)[:span]

                    if span > 0:
                        _pread_exact(fd, mv, data_base + group_start)
                        _fadvise_dontneed(fd, data_base + group_start, span)

                    for k in range(i, j):
                        s, e, name, meta = entries[k]
                        dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
                        shape = tuple(meta["shape"])
                        if s == e:
                            tensor = torch.empty(shape, dtype=dtype)
                        else:
                            tensor = torch.frombuffer(
                                mv[s - group_start : e - group_start], dtype=dtype
                            ).view(shape)
                        yield name, tensor

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    if tmp_buf is not None:
                        del mv, tmp_buf
                    i = j

                _fadvise_dontneed(fd, 0, 0)
            finally:
                os.close(fd)

            if idx % 16 == 0 or idx == len(layer_files):
                elapsed = time.perf_counter() - t_start
                print(
                    f"[spark-ergo] fast-loaded {idx}/{len(layer_files)} weight shards "
                    f"in {elapsed:.1f}s",
                    flush=True,
                )

        if top_file.is_file():
            tp_rank = get_tensor_model_parallel_rank()
            tp_size = get_tensor_model_parallel_world_size()
            fd = os.open(str(top_file), os.O_RDONLY)
            try:
                hdr, data_base = _read_safetensors_header(fd)
                for name, meta in hdr.items():
                    if name == "__metadata__":
                        continue
                    s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
                    shape = tuple(meta["shape"])

                    if name in vocab_weights:
                        module, marker = vocab_weights[name]
                        self._stream_vocab_weight(module, fd, data_base + s, meta, reusable)
                        yield marker, torch.empty(0)
                        continue

                    # Stream output.trellis (1.6 GiB) in 16-tile chunks (~50 MiB) directly into lm_head.
                    if name == "output.trellis" and len(shape) == 3:
                        spec = column_parallel_slice(
                            self.config.hidden_size,
                            self.lm_head.num_embeddings_padded,
                            tp_rank,
                            tp_size,
                        )
                        elem_bytes = torch.empty((), dtype=dtype).element_size()
                        in_tile_bytes = shape[1] * shape[2] * elem_bytes
                        chunk_tiles = max(1, (32 << 20) // in_tile_bytes)
                        lm_param = self.lm_head.trellis
                        for t0 in range(0, shape[0], chunk_tiles):
                            t1 = min(t0 + chunk_tiles, shape[0])
                            n_tiles = t1 - t0
                            byte_off = data_base + s + t0 * in_tile_bytes
                            byte_len = n_tiles * in_tile_bytes
                            mv = memoryview(reusable)[:byte_len]
                            _pread_exact(fd, mv, byte_off)
                            _fadvise_dontneed(fd, byte_off, byte_len)
                            slab_t = torch.frombuffer(mv, dtype=dtype).view(
                                n_tiles, shape[1], shape[2]
                            )
                            sliced = slab_t[:, spec.out_tile_start : spec.out_tile_end, :].contiguous()
                            lm_param.data[t0:t1].copy_(sliced, non_blocking=True)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                        yield "__spark_ergo_loaded_lm_trellis__", torch.empty(0)
                        continue

                    byte_len = e - s
                    if byte_len == 0:
                        tensor = torch.empty(shape, dtype=dtype)
                        yield name, tensor
                    else:
                        mv = memoryview(reusable)[:byte_len]
                        _pread_exact(fd, mv, data_base + s)
                        _fadvise_dontneed(fd, data_base + s, byte_len)
                        tensor = torch.frombuffer(mv, dtype=dtype).view(shape)
                        yield name, tensor
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                _fadvise_dontneed(fd, 0, 0)
            finally:
                os.close(fd)
            print(
                f"[spark-ergo] fast-loaded top.safetensors; total={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not self._is_ergoq_exl3:
            return super().load_weights(weights)

        use_direct = (
            os.environ.get("SPARK_ERGO_FAST_LOADER", "1") != "0"
            and self._model_dir.is_dir()
            and (
                (self._model_dir / "top.safetensors").is_file()
                or (
                    any(self._model_dir.glob("model-dense-*.safetensors"))
                    and any(self._model_dir.glob("model-experts-*.safetensors"))
                )
            )
        )
        weight_stream = self._iter_direct_ergoq_weights() if use_direct else weights

        params = dict(self.named_parameters())
        loaded: set[str] = set()
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        # Guard against mounting the wrong rank's pre-sharded TP4 or EP4 directory.
        ep_marker = self._model_dir / "spark_ergo_ep_shard.json"
        tp_marker = self._model_dir / "spark_ergo_tp_shard.json"
        if getattr(self, "_use_ep4_moe", False) and ep_marker.is_file():
            meta = json.loads(ep_marker.read_text(encoding="utf-8"))
            if int(meta.get("ep_rank", -1)) != tp_rank or int(meta.get("ep_size", -1)) != tp_size:
                raise RuntimeError(
                    f"EP4 shard mismatch: mounted {meta} on tp_rank={tp_rank}, tp_size={tp_size}"
                )
        elif self._use_tp_moe and not getattr(self, "_use_ep4_moe", False) and tp_marker.is_file():
            meta = json.loads(tp_marker.read_text(encoding="utf-8"))
            if int(meta.get("tp_rank", -1)) != tp_rank or int(meta.get("tp_size", -1)) != tp_size:
                raise RuntimeError(
                    f"TP4 shard mismatch: mounted {meta} on tp_rank={tp_rank}, tp_size={tp_size}"
                )

        logical_to_slot = self._logical_to_local_slot()
        if getattr(self, "_use_ep4_moe", False):
            per_rank = int(self.config.num_experts) // tp_size
            logicals_ordered = list(range(tp_rank * per_rank, (tp_rank + 1) * per_rank))
            up_exp_spec = None
            down_exp_spec = None
        elif self._use_tp_moe:
            logicals_ordered = list(range(int(self.config.num_experts)))
            up_exp_spec = column_parallel_slice(
                int(self.config.hidden_size),
                int(self.config.moe_intermediate_size),
                tp_rank,
                tp_size,
            )
            down_exp_spec = row_parallel_slice(
                int(self.config.moe_intermediate_size),
                int(self.config.hidden_size),
                tp_rank,
                tp_size,
            )
        else:
            logicals_ordered = [logical for _, _, logical in self._initial_local_slots()]
            up_exp_spec = None
            down_exp_spec = None
        expected_local_experts = len(logicals_ordered)

        # Track (layer_id, proj_prefix, field) -> set of local slots populated.
        expert_slots_filled: dict[tuple[int, str, str], set[int]] = defaultdict(set)

        def native_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for checkpoint_name, weight in weight_stream:
                if checkpoint_name == "__spark_ergo_loaded_embed__":
                    loaded.add("model.embed_tokens.weight")
                    continue
                if checkpoint_name == "__spark_ergo_loaded_lm_weight__":
                    loaded.add("lm_head.weight")
                    continue
                if checkpoint_name == "__spark_ergo_loaded_lm_trellis__":
                    loaded.add("lm_head.trellis")
                    continue

                parsed = parse_ergoq_checkpoint_key(checkpoint_name)

                if parsed.kind in ("exl3_meta_mul1", "exl3_meta_mcg"):
                    # The compiled kernel selects the codebook from the model config.
                    continue

                if parsed.kind == "exl3_lm_head":
                    assert parsed.field is not None
                    spec = column_parallel_slice(
                        self.config.hidden_size,
                        self.lm_head.num_embeddings_padded,
                        tp_rank,
                        tp_size,
                    )
                    sliced = slice_tensor_for_spec(weight, parsed.field, spec)
                    param_name = f"lm_head.{parsed.field}"
                    param = params[param_name]
                    if tuple(param.shape) != tuple(sliced.shape):
                        raise ValueError(
                            f"{checkpoint_name} sliced shape {tuple(sliced.shape)} != "
                            f"param {param_name} shape {tuple(param.shape)}"
                        )
                    param.data.copy_(sliced, non_blocking=True)
                    loaded.add(param_name)
                    continue

                if parsed.kind == "exl3_linear":
                    assert parsed.module_prefix is not None and parsed.field is not None
                    module = self.get_submodule(parsed.module_prefix)
                    if isinstance(module, QKVParallelLinear):
                        specs = qkv_parallel_slices(
                            self.config.hidden_size,
                            self.config.num_attention_heads,
                            self.config.num_key_value_heads,
                            self.config.head_dim,
                            tp_rank,
                            tp_size,
                        )
                        sliced = slice_qkv_tensor_for_specs(weight, parsed.field, specs)
                    elif isinstance(module, ColumnParallelLinear):
                        spec = column_parallel_slice(
                            module.input_size,
                            module.output_size,
                            tp_rank,
                            tp_size,
                        )
                        sliced = slice_tensor_for_spec(weight, parsed.field, spec)
                    elif isinstance(module, RowParallelLinear):
                        spec = row_parallel_slice(
                            module.input_size,
                            module.output_size,
                            tp_rank,
                            tp_size,
                        )
                        sliced = slice_tensor_for_spec(weight, parsed.field, spec)
                    else:
                        raise TypeError(
                            f"Unexpected module type {type(module).__name__} for {parsed.module_prefix}"
                        )
                    param_name = f"{parsed.module_prefix}.{parsed.field}"
                    param = params[param_name]
                    if tuple(param.shape) != tuple(sliced.shape):
                        raise ValueError(
                            f"{checkpoint_name} sliced shape {tuple(sliced.shape)} != "
                            f"param {param_name} shape {tuple(param.shape)}"
                        )
                    param.data.copy_(sliced, non_blocking=True)
                    loaded.add(param_name)
                    continue

                if parsed.kind == "exl3_expert":
                    assert (
                        parsed.layer_id is not None
                        and parsed.proj is not None
                        and parsed.expert_id is not None
                        and parsed.field is not None
                        and parsed.module_prefix is not None
                    )
                    slot = logical_to_slot.get(parsed.expert_id)
                    if slot is None:
                        continue
                    proj_prefix = "up" if parsed.proj == "up_proj" else "down"
                    if self._use_tp_moe:
                        param_name = (
                            f"model.layers.{parsed.layer_id}.feed_forward.{proj_prefix}_{parsed.field}"
                        )
                        param = params[param_name]
                        if tuple(weight.shape) == tuple(param[slot].shape):
                            exp_tensor = weight
                        else:
                            spec = up_exp_spec if parsed.proj == "up_proj" else down_exp_spec
                            assert spec is not None
                            exp_tensor = slice_tensor_for_spec(weight, parsed.field, spec)
                    else:
                        param_name = f"{parsed.module_prefix}.{proj_prefix}_{parsed.field}"
                        param = params[param_name]
                        exp_tensor = weight
                    if tuple(param[slot].shape) != tuple(exp_tensor.shape):
                        raise ValueError(
                            f"{checkpoint_name} shape {tuple(exp_tensor.shape)} != "
                            f"param {param_name}[{slot}] shape {tuple(param[slot].shape)}"
                        )
                    param.data[slot].copy_(exp_tensor, non_blocking=True)
                    key = (parsed.layer_id, proj_prefix, parsed.field)
                    expert_slots_filled[key].add(slot)
                    if len(expert_slots_filled[key]) == expected_local_experts:
                        loaded.add(param_name)
                    continue

                if self._use_tp_moe and checkpoint_name.endswith(".feed_forward.expert_output_norm.scale"):
                    stem = checkpoint_name.removesuffix(".expert_output_norm.scale")
                    name = f"model.{stem}.expert_output_norm_scale"
                    if getattr(self, "_use_ep4_moe", False):
                        per_rank = int(self.config.num_experts) // tp_size
                        start = tp_rank * per_rank
                        params[name].data.copy_(weight[start : start + per_rank])
                    else:
                        params[name].data.copy_(weight)
                    loaded.add(name)
                    continue

                yield checkpoint_name, weight

        # Upstream handles QKV partition IDs, transposed shared projections and
        # native parameter names. Its loaders also materialize online FP8 weights.
        loaded.update(super().load_weights(native_weights()))

        # Verify every local expert slot was populated on every MoE layer (guards against
        # mounting the wrong rank's EP4 shard directory).
        expected_moe_layers = [
            layer_id
            for layer_id in range(self.config.num_hidden_layers)
            if self.config.is_moe_layer(layer_id)
        ]
        missing_slots: list[str] = []
        for layer_id in expected_moe_layers:
            for proj_prefix in ("up", "down"):
                for field in ("trellis", "suh", "svh"):
                    filled = len(expert_slots_filled.get((layer_id, proj_prefix, field), ()))
                    if filled != expected_local_experts:
                        missing_slots.append(
                            f"layer {layer_id} {proj_prefix}_{field}: {filled}/{expected_local_experts}"
                        )
        if missing_slots:
            sample = ", ".join(missing_slots[:6])
            raise RuntimeError(
                f"Incomplete EP4 EXL3 expert load on rank (expected {expected_local_experts} "
                f"local experts covering logicals {logicals_ordered[0]}..{logicals_ordered[-1]}): "
                f"{sample} (total {len(missing_slots)} incomplete tensors). "
                "Check that the matching rank-N shard directory is mounted at /model."
            )

        if self._routed_only:
            missing = sorted(params.keys() - loaded)
            if missing:
                raise RuntimeError(f"Missing Mia checkpoint parameters: {', '.join(missing[:8])}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return loaded
