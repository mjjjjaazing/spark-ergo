#!/usr/bin/env python3
"""Measure single-rank Ergo C1 decode operations on CUDA and emit JSON.

Run with the Ergo vLLM image and a GB10 GPU for all suites. Timings are local
operator costs. Layer projections exclude communication and the rest of decode.
Bandwidth divides modeled logical bytes by measured time. Reuse across calls
and traffic from kernel-specific scratch can change actual DRAM traffic.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import partial
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from types import SimpleNamespace


GB10_PEAK_GB_S = 273
TRIALS = 7
SEED = 427
MOE_LAYERS = 63
HIDDEN = 8192
EXPERTS = 256
TOP_K = 8
INTER = 1024
CORRELATED_POOL = 72
MARKOV_PASSES = 7
MARKOV_RANK = 256
MARKOV_VOCAB = 262144
MARKOV_TOP_K = (1024, 2048, 4096, 8192)
DENSE_ROWS = (1, 6, 8, 16)
# (K, N, projection instances in the 64-layer target)
DENSE_SHAPES = {
    "wqkv": (8192, 2560, 64),
    "wo": (2048, 8192, 64),
    "shared_up": (8192, 2048, MOE_LAYERS),
    "shared_down": (2048, 8192, MOE_LAYERS),
    "dense0_up/down": (8192, 8192, 2),
}
SUITES = ("dense-fp8", "lm-head", "markov", "combine", "decode-moe")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--json-out", type=Path, help="Also write the complete JSON report to PATH")
    parser.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0)")
    parser.add_argument("--calls-per-replay", type=int, default=8, help="Operations per CUDA graph replay")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--real-layer-dir", type=Path,
        help="Ergo EXL3 checkpoint directory or TP4 rank directory. Use its first routed layer.",
    )
    args = parser.parse_args(argv)
    if args.calls_per_replay < 2:
        parser.error("--calls-per-replay must be at least 2")
    if args.real_layer_dir is not None and args.suite not in ("all", "decode-moe"):
        parser.error("--real-layer-dir requires --suite all or decode-moe")
    return args


def fp8_traffic_bytes(m: int, k: int, n: int) -> dict[str, int]:
    """Logical BF16/FP8 reads and writes plus one FP32 scale per row/channel."""
    quantized_activation = m * k + 4 * m
    quant = 2 * m * k + quantized_activation
    gemm = quantized_activation + k * n + 4 * n + 2 * m * n
    return {"quant_only": quant, "gemm_only": gemm, "quant_and_gemm": quant + gemm}


def bf16_linear_bytes(m: int, k: int, n: int) -> int:
    return 2 * (m * k + k * n + m * n)


def expert_payload_bytes(hidden: int, inter: int, up_bits: int, down_bits: int) -> int:
    """One expert's two packed trellises and four FP16 scale vectors."""
    return hidden * inter * (up_bits + down_bits) // 8 + 4 * (hidden + inter)


def unique_expert_count(routes: Sequence[Sequence[int]]) -> int:
    return len({expert for row in routes for expert in row if expert >= 0})


def sample_routes(rng: Random, rows: int, experts: int, top_k: int, pool_size: int) -> list[list[int]]:
    # One latent expert pool per step makes nearby tokens share expert preferences.
    pool = rng.sample(range(experts), pool_size) if pool_size < experts else range(experts)
    return [rng.sample(pool, top_k) for _ in range(rows)]


def effective_gb_s(nbytes: float, ms: float) -> float:
    if nbytes < 0 or ms <= 0:
        raise ValueError("Byte count must be nonnegative and elapsed time positive")
    return nbytes / (ms * 1_000_000)


def bandwidth_metrics(nbytes: float, ms: float) -> dict[str, float]:
    rate = effective_gb_s(nbytes, ms)
    return {
        "logical_bytes": nbytes,
        "effective_gb_s": rate,
        "percent_of_gb10_peak": 100 * rate / GB10_PEAK_GB_S,
    }


def make_report(args, device: dict, results: dict) -> dict:
    return {
        "schema_version": 1,
        "suite": args.suite,
        "device": device,
        "seed": args.seed,
        "timing": {"trials": TRIALS, "calls_per_replay": args.calls_per_replay, "clock": "cuda_event"},
        "gb10_peak_gb_s": GB10_PEAK_GB_S,
        "bandwidth_basis": "Modeled logical bytes per operation. Cache reuse can affect the rate.",
        "results": results,
    }


def profile_cuda(torch, candidates, calls: int, *, graphed: bool = True) -> dict:
    """Alternate CUDA event samples after warming all paths on the capture stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runs = {}
        for name, op in candidates.items():
            expected = op(calls - 1)
            if not graphed:
                # Bind each operation even though the candidate loop continues.
                runs[name] = partial(_call_batch, op, calls)
                continue
            expected = _tensor_tuple(expected)
            expected = tuple(t.clone() for t in expected)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = _call_batch(op, calls)
            graph.replay()
            # Byte views compare FP8 and BF16 without requiring FP8 comparison kernels.
            for got, want in zip(_tensor_tuple(actual), expected, strict=True):
                if not torch.equal(got.view(torch.uint8), want.view(torch.uint8)):
                    raise RuntimeError(f"{name} CUDA graph output differs from eager output")
            runs[name] = graph.replay

        names = list(runs)
        samples = {name: [] for name in names}
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for trial in range(TRIALS):
            offset = trial % len(names)
            for name in names[offset:] + names[:offset]:
                start.record()
                runs[name]()
                stop.record()
                stop.synchronize()
                samples[name].append(start.elapsed_time(stop) / calls)
    return {
        name: {"ms_per_call": median(times), "range_ms": [min(times), max(times)], "samples_ms": times}
        for name, times in samples.items()
    }


def _call_batch(op, calls):
    for i in range(calls):
        output = op(i)
    return output


def _tensor_tuple(output):
    return output if isinstance(output, tuple) else (output,)


def require_finite_output(torch, name, output) -> None:
    if not bool(torch.isfinite(output).all()) or not bool(torch.count_nonzero(output)):
        raise RuntimeError(f"{name} produced non-finite or all-zero output")


def quantize_weight(weight):
    from vllm import _custom_ops as ops

    packed, scale = ops.scaled_fp8_quant(weight, use_per_token_if_dynamic=True)
    return packed.t(), scale.reshape(1, -1)


def fp8_candidates(torch, x, weight_t, weight_scale) -> dict:
    from vllm import _custom_ops as ops

    cutlass = torch.ops._C.cutlass_scaled_mm
    out = x.new_empty((x.shape[0], weight_t.shape[1]))

    def quant(_):
        return ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)

    def mm(q, scale):
        cutlass(out, q, weight_t, scale, weight_scale, None)
        return out

    q, scale = quant(0)
    return {
        "quant_and_gemm": lambda i: mm(*quant(i)),
        "quant_only": quant,
        "gemm_only": lambda _: mm(q, scale),
    }


def bench_dense_fp8(torch, args, device) -> dict:
    cases = []
    totals = {m: {"quant_and_gemm": 0.0, "quant_only": 0.0, "gemm_only": 0.0} for m in DENSE_ROWS}
    for name, (k, n, instances) in DENSE_SHAPES.items():
        weight_t, scale = quantize_weight(torch.randn((n, k), device=device, dtype=torch.bfloat16))
        for m in DENSE_ROWS:
            x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
            candidates = fp8_candidates(torch, x, weight_t, scale)
            require_finite_output(torch, name, candidates["quant_and_gemm"](0))
            metrics = profile_cuda(torch, candidates, args.calls_per_replay)
            for mode, nbytes in fp8_traffic_bytes(m, k, n).items():
                result = metrics[mode]
                ms = result["ms_per_call"]
                result.update(bandwidth_metrics(nbytes, ms))
                result["projected_ms_per_step"] = ms * instances
                totals[m][mode] += result["projected_ms_per_step"]
            cases.append({"shape": name, "m": m, "k": k, "n": n, "instances": instances, "cuda_graph": metrics})
    return {"cases": cases, "projected_64_layer_ms_per_step": [{"m": m, **times} for m, times in totals.items()]}


def logit_agreement(torch, reference, candidate) -> dict:
    require_finite_output(torch, "BF16 linear", reference)
    require_finite_output(torch, "FP8 linear", candidate)
    cosine = torch.nn.functional.cosine_similarity(reference.float(), candidate.float(), dim=-1)
    bf16_ids = reference.topk(8, dim=-1).indices
    fp8_ids = candidate.topk(8, dim=-1).indices
    overlap = (bf16_ids.unsqueeze(-1) == fp8_ids.unsqueeze(-2)).any(-1)
    return {
        "mean_cosine_similarity": float(cosine.mean()),
        "min_cosine_similarity": float(cosine.min()),
        "top1_agreement": float((reference.argmax(-1) == candidate.argmax(-1)).float().mean()),
        "top8_overlap_fraction": float(overlap.float().mean()),
        "top8_exact_set_agreement": float(overlap.all(-1).float().mean()),
    }


def bench_lm_head(torch, args, device) -> dict:
    k, n = HIDDEN, 65536
    weight = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    weight_t, scale = quantize_weight(weight)
    cases = []
    for m in (7, 8):
        x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        candidates = {
            "bf16": lambda _: torch.nn.functional.linear(x, weight),
            "fp8": fp8_candidates(torch, x, weight_t, scale)["quant_and_gemm"],
        }
        quality = logit_agreement(torch, candidates["bf16"](0), candidates["fp8"](0))
        metrics = profile_cuda(torch, candidates, args.calls_per_replay)
        for name, nbytes in (("bf16", bf16_linear_bytes(m, k, n)), ("fp8", fp8_traffic_bytes(m, k, n)["quant_and_gemm"])):
            metrics[name].update(bandwidth_metrics(nbytes, metrics[name]["ms_per_call"]))
        cases.append({"m": m, "k": k, "n": n, "cuda_graph": metrics, "logit_agreement": quality})
    return {"cases": cases}


def bench_markov(torch, args, device) -> dict:
    from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead

    rank, vocab, passes = MARKOV_RANK, MARKOV_VOCAB, MARKOV_PASSES
    weight = torch.randn((vocab, rank), device=device, dtype=torch.bfloat16) * 0.125
    embeds = torch.randn((passes, 1, rank), device=device, dtype=torch.bfloat16) * 0.125
    base = torch.randn((passes, 1, vocab), device=device, dtype=torch.bfloat16) * 0.25
    top_values, top_indices = base.topk(max(MARKOV_TOP_K), dim=-1)
    head = SimpleNamespace(markov_w2=SimpleNamespace(weight=weight, _retain_weight_for_gather=False))

    def full(_):
        for i in range(passes):
            logits = torch.nn.functional.linear(embeds[i], weight) + base[i]
        return logits

    def subset(values, indices, buffer, _):
        for i in range(passes):
            logits = DSparkMarkovHead.apply_bias_gathered(head, embeds[i], buffer[i], values[i], indices[i])
        return logits

    candidates = {"full": full}
    widths = {"full": vocab}
    reference = full(0)
    require_finite_output(torch, "Markov W2", reference)
    for top_k in MARKOV_TOP_K:
        name = f"topk_{top_k}"
        indices = top_indices[..., :top_k].contiguous()
        values = top_values[..., :top_k].contiguous()
        buffer = torch.full_like(base, float("-inf"))
        candidates[name] = partial(subset, values, indices, buffer)
        widths[name] = top_k
        gathered = candidates[name](0).gather(1, indices[-1])
        # baddbmm rounds the BF16 result after adding the base logits.
        torch.testing.assert_close(gathered, reference.gather(1, indices[-1]), rtol=0.02, atol=0.02)
    metrics = profile_cuda(torch, candidates, args.calls_per_replay)
    for name, result in metrics.items():
        result["ms_per_step"] = result.pop("ms_per_call")
        result["candidate_rows"] = widths[name]
        result.update(bandwidth_metrics(passes * widths[name] * rank * weight.element_size(), result["ms_per_step"]))
    return {
        "rank": rank, "vocab": vocab, "passes_per_step": passes, "cuda_graph": metrics,
        "bandwidth_basis": "BF16 W2 row payload across seven serial passes. Candidate selection and sampling are outside timing.",
    }


def combine_shared_and_routed(torch, routed, shared, scale, eps):
    # ErgoExl3TPMoEFeedForward._combine_shared_and_routed, including BF16 rounding.
    shared_fp32 = shared.float()
    inv = torch.rsqrt(shared_fp32.square().mean(-1, keepdim=True) + eps)
    normed = (shared_fp32 * inv * scale.float()).to(routed.dtype)
    return (routed.float() + normed.float()).to(routed.dtype)


def combine_candidates(torch, packed, expert_scale, shared_scale, ids, weights, eps) -> dict:
    from spark_ergo.vllm_plugin import expert_norm_triton
    from spark_ergo.vllm_plugin.kernels import _ergo_expert_rmsnorm_bf16

    shared, routes = packed[:, 0], packed[:, 1:]

    def eager_routed():
        scales = expert_scale[ids.to(torch.int64)]
        normed = _ergo_expert_rmsnorm_bf16(routes.float(), scales, eps)
        return (normed * weights.float().unsqueeze(-1)).sum(dim=1).to(packed.dtype)

    routed_reference = eager_routed()

    def finish(routed):
        return combine_shared_and_routed(torch, routed, shared, shared_scale, eps)

    candidates = {
        "eager": lambda _: finish(eager_routed()),
        "triton": lambda _: finish(expert_norm_triton.expert_rmsnorm_combine(
            routes, expert_scale, ids, weights, eps, packed.dtype,
        )),
        "eager_shared_only": lambda _: finish(routed_reference),
    }
    fused = getattr(expert_norm_triton, "fused_shared_and_routed_rmsnorm_combine", None)
    if fused is not None:
        candidates["fused_triton"] = lambda _: fused(packed, ids, weights, expert_scale, shared_scale, eps)
    return candidates


def bench_combine(torch, args, device) -> dict:
    eps = 1e-12
    expert_scale = torch.rand((EXPERTS, HIDDEN), device=device) + 0.5
    shared_scale = torch.rand(HIDDEN, device=device) + 0.5
    rng = Random(args.seed)
    cases = []
    for rows in (2, 4, 8, 16):
        packed = torch.randn((rows, TOP_K + 1, HIDDEN), device=device, dtype=torch.bfloat16)
        ids = torch.tensor(sample_routes(rng, rows, EXPERTS, TOP_K, EXPERTS), device=device, dtype=torch.int32)
        weights = torch.randn((rows, TOP_K), device=device).softmax(-1)
        candidates = combine_candidates(torch, packed, expert_scale, shared_scale, ids, weights, eps)
        reference = candidates["eager"](0)
        require_finite_output(torch, "combine", reference)
        for combine in candidates.values():
            torch.testing.assert_close(combine(0), reference, rtol=0.02, atol=0.02)
        case = {"tokens": rows}
        for mode, graphed in (("eager_launch", False), ("cuda_graph", True)):
            metrics = profile_cuda(torch, candidates, args.calls_per_replay, graphed=graphed)
            for result in metrics.values():
                result["projected_ms_per_step"] = MOE_LAYERS * result["ms_per_call"]
            case[mode] = metrics
        cases.append(case)
    return {"projected_layers": MOE_LAYERS, "rms_norm_eps": eps, "cases": cases}


def synthetic_projection(torch, device, experts, k, n, bits):
    trellis = torch.randint(-32768, 32768, (experts, k // 16, n // 16, 16 * bits), device=device, dtype=torch.int16)
    suh = (torch.rand((experts, k), device=device) * 0.1 + 0.15).half()
    svh = (torch.rand((experts, n), device=device) * 0.2 + 0.3).half()
    return trellis, suh, svh


def load_real_layer(torch, device, directory: Path):
    from safetensors import safe_open

    from spark_ergo.vllm_plugin.ergoq_loader import (
        column_parallel_slice, parse_ergoq_checkpoint_key, parse_ergoq_quant_config,
        row_parallel_slice, slice_tensor_for_spec,
    )

    cfg = json.loads((directory / "config.json").read_text())
    hidden, full_inter, experts = (int(cfg[name]) for name in ("hidden_size", "moe_intermediate_size", "num_experts"))
    if (hidden, full_inter, experts, int(cfg["num_experts_per_tok"])) != (HIDDEN, INTER * 4, EXPERTS, TOP_K):
        raise ValueError("--real-layer-dir must use the Ergo TP4 benchmark dimensions")
    quant = parse_ergoq_quant_config(cfg["quantization_config"])
    shards = sorted((*directory.glob("layer-*.safetensors"), *directory.glob("model-experts-*.safetensors")))
    fields = ("trellis", "suh", "svh")
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as src:
            keys = {}
            for key in src.keys():
                part = parse_ergoq_checkpoint_key(key)
                if part.kind == "exl3_expert" and part.field in fields:
                    keys[part.layer_id, part.proj, part.expert_id, part.field] = key
            if not keys:
                continue
            layer = min(key[0] for key in keys)
            up_width = src.get_slice(keys[layer, "up_proj", 0, "svh"]).get_shape()[0]
            if up_width not in (INTER, full_inter):
                raise ValueError(f"{shard.name} has an unexpected EXL3 expert width {up_width}")
            specs = (column_parallel_slice(hidden, full_inter, 0, 4), row_parallel_slice(full_inter, hidden, 0, 4))
            projections = []
            for proj, spec in zip(("up_proj", "down_proj"), specs, strict=True):
                stacked = []
                for field in fields:
                    tensors = [src.get_tensor(keys[layer, proj, e, field]) for e in range(experts)]
                    if up_width == full_inter:
                        tensors = [slice_tensor_for_spec(t, field, spec) for t in tensors]
                    stacked.append(torch.stack(tensors).to(device))
                projections.append(tuple(stacked))
            source = {"kind": "checkpoint", "shard": shard.name, "layer": layer, "sliced_to_tp4_rank0": up_width == full_inter}
            return projections[0], projections[1], quant["mul1"], source
    raise ValueError(f"No supported routed expert layer found in {directory}")


def prepare_decode_moe(torch, up, down, mul1):
    from spark_ergo.vllm_plugin.decode_moe_sm121 import decode_moe_sm121
    from spark_ergo.vllm_plugin.kernels import (
        bits_from_trellis_shape, build_mgemm_ptr_tables, build_mixedk_bit_tables, prepare_safe_moe_up_svh,
    )

    up_bits, down_bits = (bits_from_trellis_shape(proj[0].shape[1:]) for proj in (up, down))
    hidden, inter = up[1].shape[1], up[2].shape[1]
    experts = up[0].shape[0]
    for projection, k, n, bits in ((up, hidden, inter, up_bits), (down, inter, hidden, down_bits)):
        trellis, suh, svh = projection
        if (bits not in (2, 3, 4) or trellis.shape != (experts, k // 16, n // 16, 16 * bits)
                or suh.shape != (experts, k) or svh.shape != (experts, n)
                or [t.dtype for t in projection] != [torch.int16, torch.float16, torch.float16]
                or any(not t.is_contiguous() or t.device != up[0].device for t in projection)):
            raise ValueError("Incompatible EXL3 projection tensors for SM121 decode")
    safe_svh, inverse_scale = prepare_safe_moe_up_svh(up[2], down[1])
    up = (up[0], up[1], safe_svh)
    up_ptrs, down_ptrs = build_mgemm_ptr_tables(*up), build_mgemm_ptr_tables(*down)
    bits = build_mixedk_bit_tables(up[0], up_bits, down_bits)

    def run(x, ids):
        return decode_moe_sm121(x, ids, up_ptrs, down_ptrs, bits, inter, mul1, inverse_scale)

    # Keep the backing tensors with the callable while its graphs are in use.
    return run, (up, down), up_bits, down_bits


def bench_decode_moe(torch, args, device) -> dict:
    from spark_ergo.vllm_plugin.dspark_adaptive import expected_unique_experts

    if torch.cuda.get_device_capability(device) != (12, 1):
        raise ValueError("decode-moe requires a CUDA SM121 device")
    if args.real_layer_dir is None:
        up = synthetic_projection(torch, device, EXPERTS, HIDDEN, INTER, 2)
        down = synthetic_projection(torch, device, EXPERTS, INTER, HIDDEN, 3)
        mul1, source = False, {"kind": "synthetic"}
    else:
        up, down, mul1, source = load_real_layer(torch, device, args.real_layer_dir)
    decode, weight_owners, up_bits, down_bits = prepare_decode_moe(torch, up, down, mul1)
    weight_bytes = expert_payload_bytes(HIDDEN, INTER, up_bits, down_bits)
    if sum(t.nbytes for projection in weight_owners for t in projection) != weight_bytes * EXPERTS:
        raise ValueError("EXL3 payload size does not match the benchmark geometry")
    rng = Random(args.seed)
    cases = []
    for tokens in (1, 6, 8):
        x = torch.randn((tokens, HIDDEN), device=device, dtype=torch.bfloat16) * 0.05
        candidates, routing = {}, {}
        for name, pool in (("uniform", EXPERTS), ("correlated", CORRELATED_POOL)):
            rows = [sample_routes(rng, tokens, EXPERTS, TOP_K, pool) for _ in range(args.calls_per_replay)]
            ids = torch.tensor(rows, device=device, dtype=torch.int32)
            candidates[name] = lambda i, ids=ids: decode(x, ids[i])
            require_finite_output(torch, name, candidates[name](0))
            unique = [unique_expert_count(step) for step in rows]
            routing[name] = {
                "route_pool_size": pool, "unique_experts_per_call": unique, "mean_unique_experts": mean(unique),
                "expected_unique_experts": expected_unique_experts(tokens, pool, TOP_K),
            }
        metrics = profile_cuda(torch, candidates, args.calls_per_replay)
        for name, result in metrics.items():
            ms = result.pop("ms_per_call")
            result.update(routing[name])
            result["ms_per_layer"] = ms
            result["projected_ms_per_step"] = MOE_LAYERS * ms
            result.update(bandwidth_metrics(weight_bytes * result["mean_unique_experts"], ms))
        cases.append({"tokens": tokens, "cuda_graph": metrics})
    return {
        "weight_source": source, "codebook": "mul1" if mul1 else "mcg", "up_bits": up_bits, "down_bits": down_bits,
        "experts": EXPERTS, "top_k": TOP_K, "hidden": HIDDEN, "inter": INTER,
        "expert_payload_bytes": weight_bytes, "projected_layers": MOE_LAYERS, "cases": cases,
        "bandwidth_basis": "One logical packed weight and scale load per distinct expert in each layer call.",
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("The benchmark requires a CUDA device")
    runners = dict(zip(SUITES, (bench_dense_fp8, bench_lm_head, bench_markov, bench_combine, bench_decode_moe), strict=True))
    selected = SUITES if args.suite == "all" else (args.suite,)
    with torch.inference_mode(), torch.cuda.device(device):
        info = {"name": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability()}
        results = {}
        for name in selected:
            torch.manual_seed(args.seed)
            results[name] = runners[name](torch, args, device)
    report = json.dumps(make_report(args, info, results), indent=2, allow_nan=False) + "\n"
    if args.json_out is not None:
        args.json_out.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
