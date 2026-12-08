#!/usr/bin/env python3
"""Verify SM121 EXL3 kernel parity, TP4 Hadamard slicing, and MoE mgemm on real `ergoq-1` weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from spark_ergo.vllm_plugin.ergoq_loader import (
    column_parallel_slice,
    qkv_parallel_slices,
    row_parallel_slice,
    slice_qkv_tensor_for_specs,
    slice_tensor_for_spec,
)
from spark_ergo.vllm_plugin.kernels import (
    build_mgemm_ptr_tables,
    exl3_ergo_local_moe_forward,
    exl3_linear_forward,
)


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, max_rel: float = 0.02) -> None:
    import math

    a_f = a.float()
    b_f = b.float()
    if not bool(torch.isfinite(a_f).all()) or not bool(torch.isfinite(b_f).all()):
        raise AssertionError(f"{name} produced non-finite values!")
    abs_diff = (a_f - b_f).abs()
    max_abs = float(abs_diff.max().item())
    denom = max(float(a_f.abs().max().item()), 1e-6)
    rel = max_abs / denom
    cos = float(
        torch.nn.functional.cosine_similarity(a_f.flatten(), b_f.flatten(), dim=0).item()
    )
    print(f"  [CHECK] {name}: max_abs={max_abs:.6f} rel={rel:.6f} cos={cos:.6f}")
    if math.isnan(cos) or cos < 0.999 or rel > max_rel:
        raise AssertionError(f"{name} failed parity: max_abs={max_abs}, rel={rel}, cos={cos}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer-file", required=True, help="Path to layer-001.safetensors")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Verify vLLM general plugin registration
    import vllm.plugins as vp
    from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS, get_quantization_config
    from vllm.model_executor.models.registry import ModelRegistry

    vp.load_general_plugins()
    assert "exl3" in QUANTIZATION_METHODS, "exl3 not registered in QUANTIZATION_METHODS"
    qcls = get_quantization_config("exl3")
    print(f"[PASS] vLLM plugin registered: exl3 -> {qcls.__name__}")
    ergo_entry = ModelRegistry.models["ErgoForCausalLM"]
    ergo_cls = ergo_entry.load_model_cls()
    assert ergo_cls.__name__ == "ErgoExl3ForCausalLM", f"Unexpected model cls: {ergo_cls}"
    print(f"[PASS] ModelRegistry ErgoForCausalLM -> {ergo_cls.__name__}")

    layer_path = Path(args.layer_file)
    with safe_open(str(layer_path), framework="pt", device="cpu") as f:
        # 2. Decode (exl3_gemm) vs Prefill (reconstruct + had_r_128 + torch.mm) on wo
        wo_tr = f.get_tensor("layers.1.attention.wo.trellis").to(device)
        wo_suh = f.get_tensor("layers.1.attention.wo.suh").to(device)
        wo_svh = f.get_tensor("layers.1.attention.wo.svh").to(device)

        x = torch.randn((4, 8192), dtype=torch.bfloat16, device=device) * 0.1
        y_gemm = exl3_linear_forward(x, wo_tr, wo_suh, wo_svh, reconstruct_threshold=1000)
        y_recon = exl3_linear_forward(x, wo_tr, wo_suh, wo_svh, reconstruct_threshold=1)
        _check_close("wo: exl3_gemm vs reconstruct+had_r_128", y_gemm, y_recon)

        # 3. Row-parallel TP4 Hadamard slicing parity on wo
        tp_sum = torch.zeros_like(y_gemm)
        for rank in range(4):
            spec = row_parallel_slice(8192, 8192, tp_rank=rank, tp_size=4)
            tr_r = slice_tensor_for_spec(wo_tr, "trellis", spec)
            suh_r = slice_tensor_for_spec(wo_suh, "suh", spec)
            svh_r = slice_tensor_for_spec(wo_svh, "svh", spec)
            x_r = x[:, spec.in_start : spec.in_end].contiguous()
            tp_sum = tp_sum + exl3_linear_forward(x_r, tr_r, suh_r, svh_r, reconstruct_threshold=1000)
        _check_close("wo: RowParallel TP4 sum vs full", y_gemm, tp_sum)
        del wo_tr, wo_suh, wo_svh

        # 4. Column-parallel TP4 Hadamard slicing parity on shared_up_proj
        su_tr = f.get_tensor("layers.1.feed_forward.shared_up_proj.trellis").to(device)
        su_suh = f.get_tensor("layers.1.feed_forward.shared_up_proj.suh").to(device)
        su_svh = f.get_tensor("layers.1.feed_forward.shared_up_proj.svh").to(device)
        y_su_full = exl3_linear_forward(x, su_tr, su_suh, su_svh, reconstruct_threshold=1000)
        su_parts = []
        for rank in range(4):
            spec = column_parallel_slice(8192, 8192, tp_rank=rank, tp_size=4)
            tr_r = slice_tensor_for_spec(su_tr, "trellis", spec)
            suh_r = slice_tensor_for_spec(su_suh, "suh", spec)
            svh_r = slice_tensor_for_spec(su_svh, "svh", spec)
            su_parts.append(exl3_linear_forward(x, tr_r, suh_r, svh_r, reconstruct_threshold=1000))
        _check_close("shared_up_proj: ColumnParallel TP4 concat vs full", y_su_full, torch.cat(su_parts, dim=-1))
        del su_tr, su_suh, su_svh

        # 5. QKV-parallel TP4 Hadamard slicing parity on wqkv
        qkv_tr = f.get_tensor("layers.1.attention.wqkv.trellis").to(device)
        qkv_suh = f.get_tensor("layers.1.attention.wqkv.suh").to(device)
        qkv_svh = f.get_tensor("layers.1.attention.wqkv.svh").to(device)
        y_qkv_full = exl3_linear_forward(x, qkv_tr, qkv_suh, qkv_svh, reconstruct_threshold=1000)
        q_full, k_full, v_full = y_qkv_full.split([8192, 1024, 1024], dim=-1)
        q_parts, k_parts, v_parts = [], [], []
        for rank in range(4):
            specs = qkv_parallel_slices(8192, 64, 8, 128, tp_rank=rank, tp_size=4)
            tr_r = slice_qkv_tensor_for_specs(qkv_tr, "trellis", specs)
            suh_r = slice_qkv_tensor_for_specs(qkv_suh, "suh", specs)
            svh_r = slice_qkv_tensor_for_specs(qkv_svh, "svh", specs)
            y_r = exl3_linear_forward(x, tr_r, suh_r, svh_r, reconstruct_threshold=1000)
            qr, kr, vr = y_r.split([2048, 256, 256], dim=-1)
            q_parts.append(qr)
            k_parts.append(kr)
            v_parts.append(vr)
        _check_close("wqkv Q: TP4 concat vs full", q_full, torch.cat(q_parts, dim=-1))
        _check_close("wqkv K: TP4 concat vs full", k_full, torch.cat(k_parts, dim=-1))
        _check_close("wqkv V: TP4 concat vs full", v_full, torch.cat(v_parts, dim=-1))
        del qkv_tr, qkv_suh, qkv_svh

        # 6. MoE exl3_mgemm vs grouped exl3_linear_forward on 8 local experts (0..7)
        n_exp = 8
        up_tr = torch.stack([f.get_tensor(f"layers.1.feed_forward.up_proj.{e}.trellis") for e in range(n_exp)]).to(device)
        up_suh = torch.stack([f.get_tensor(f"layers.1.feed_forward.up_proj.{e}.suh") for e in range(n_exp)]).to(device)
        up_svh = torch.stack([f.get_tensor(f"layers.1.feed_forward.up_proj.{e}.svh") for e in range(n_exp)]).to(device)
        dn_tr = torch.stack([f.get_tensor(f"layers.1.feed_forward.down_proj.{e}.trellis") for e in range(n_exp)]).to(device)
        dn_suh = torch.stack([f.get_tensor(f"layers.1.feed_forward.down_proj.{e}.suh") for e in range(n_exp)]).to(device)
        dn_svh = torch.stack([f.get_tensor(f"layers.1.feed_forward.down_proj.{e}.svh") for e in range(n_exp)]).to(device)
        norm_scale = f.get_tensor("layers.1.feed_forward.expert_output_norm.scale")[:n_exp].to(device)

    up_ptrs = build_mgemm_ptr_tables(up_tr, up_suh, up_svh)
    dn_ptrs = build_mgemm_ptr_tables(dn_tr, dn_suh, dn_svh)

    # Test mixed local (0..7) and remote (100..255) routing for T=1 and T=4
    for batch_t in (1, 4):
        x_m = torch.randn((batch_t, 8192), dtype=torch.bfloat16, device=device) * 0.1
        topk_ids = torch.tensor(
            [[0, 2, 120, 5, 200, 7, 150, 3] for _ in range(batch_t)],
            dtype=torch.int32,
            device=device,
        )
        topk_w = torch.full((batch_t, 8), 0.35, dtype=torch.float32, device=device)
        y_mg = exl3_ergo_local_moe_forward(
            x_m, topk_ids, topk_w,
            up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, norm_scale,
            local_start=0, up_ptrs=up_ptrs, down_ptrs=dn_ptrs,
        )
        y_grp = exl3_ergo_local_moe_forward(
            x_m, topk_ids, topk_w,
            up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, norm_scale,
            local_start=0, up_ptrs=None, down_ptrs=None,
        )
        _check_close(f"MoE T={batch_t} mixed local+remote: mgemm vs grouped", y_grp, y_mg)

    # Test all-remote routing (every slot = -1)
    x_rem = torch.randn((2, 8192), dtype=torch.bfloat16, device=device) * 0.1
    topk_rem = torch.full((2, 8), 200, dtype=torch.int32, device=device)
    topk_w_rem = torch.full((2, 8), 0.35, dtype=torch.float32, device=device)
    y_rem = exl3_ergo_local_moe_forward(
        x_rem, topk_rem, topk_w_rem,
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh, norm_scale,
        local_start=0, up_ptrs=up_ptrs, down_ptrs=dn_ptrs,
    )
    assert float(y_rem.abs().max().item()) == 0.0, f"Expected exact zero for all-remote, got {y_rem.abs().max()}"
    print("  [CHECK] MoE all-remote routing: exact zero PASS")

    print("ALL SM121 EXL3 PARITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
