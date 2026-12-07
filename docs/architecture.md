# Architecture

![SM121 Kernel Pipeline and 4x DGX Spark UMA Architecture](architecture-4x-spark.png)

`spark-ergo` serves **Amazon Ergo (1.1T MoE, 55B active, 256 experts, top-8, 63 MoE + 1 dense layer, `H=8192`, `I=4096`)** across **4× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified LPDDR5X @ 273 GB/s)** connected in a switchless dual-ConnectX-7 200 GbE RoCE `ring4` topology.

## Memory & Sharding Design (`tp4-ring-exl3-250`)

- **Zero-skew TP4 sharding (`scripts/shard_ergo_tp4.py`):** Every rank stores all 256 experts sliced 1/4 along the intermediate dimension (`I_local = 1024`), eliminating MoE load-imbalance skew while keeping weights 100% resident in unified memory (`~90.8 GiB/rank` with Mia-AiLab's 2.50 bpw `mcg` EXL3 checkpoint).
- **Load-time per-channel FP8 dense weights (`spark_ergo/vllm_plugin/ergo_exl3_quant.py`):** Dense projections (`wqkv`, `wo`, `shared_up`, `shared_down`) are quantized to per-channel FP8 during loading without inflating peak meta-device memory, and executed with single-pass per-token dynamic FP8 quantization + `cutlass_scaled_mm` (including zero-copy `out=` dispatch into persistent workspaces).
- **Unified FP8 KV pool + BF16 DSpark draft pool:** `8 GiB/rank` FP8 target KV cache (~226K token slots, prefix caching enabled, `--disable-hybrid-kv-cache-manager` to prevent sliding-window eviction) paired with a dedicated BF16 draft KV pool for `K=7` full-vocab DSpark speculative decoding.

## Custom SM121 CUDA & Triton Stack

1. **SM121 EXL3 Decode Kernel (`spark_ergo/csrc/decode_moe_sm121.cu`, `decode_moe_sm121.py`):**
   - CUDAGraph-safe fused EXL3 MoE decode kernel for `T=1..64` (covering `c=1..8` with `K=7` speculative verification), paired with bank-conflict-free SMEM staging and CUDAGraph-safe decode `ReduceScatter(dim=0) + LocalNorm + Sparknet One-Shot AllGather` (`SPARK_ERGO_DECODE_RS_MIN_TOKENS=16`).
2. **Decode-Ahead SM121 FP8-MMA Grouped Prefill (`spark_ergo/csrc/grouped_prefill_fp8.cu`, `grouped_prefill.py`):**
   - 5-stage decode-ahead pipeline (`STAGES=5`, SMEM-preloaded scales/indices, 32-row epilogue, 0 register spills) that dequantizes EXL3 trellis tiles directly into FP8 tensor-core MMA operands (`m16n8k32`).
3. **Ping-Pong Bidirectional 3-Hop Ring-FP8-RS (`grouped_prefill.py`):**
   - Compresses per-expert routed partials into block-128 FP8 packets and executes a 3-hop bidirectional ring ReduceScatter + Triton/CUDA RMSNorm combine on a dedicated high-priority NCCL stream, cutting inter-node prefill bytes by ~2× over BF16 AllReduce.
4. **Stage C Cross-Layer Two-Micro-Batch Overlap (`ergo_exl3_model.py`, `grouped_prefill.py`):**
   - Splits `T=8192` prefill chunks into two `mc=4096` micro-batches. Layer `L`'s first micro-batch (`post_ffn residual_norm`, split `TritonAttentionMetadata` + split `forward_context.slot_mapping` attention, zero-copy `wo_0` GEMM, and `wo_0` AllReduce enqueue) overlaps inside Layer `L-1`'s MoE chunk-1 ring tail, lifting comm overlap to `~71%` and cutting exposed `wo` AllReduce by `97.6%`.
   - Safely drains deferred tails before auxiliary hidden-state layers and falls back to Stage B for multi-request, non-causal, cascade, multimodal, or short batches.
5. **Fused Prefill Triton Ops (`fused_prefill_ops.py`):**
   - Single-pass `ReLU^2` + per-token FP8 quant for shared experts (`-95%` activation time) and single-launch IEEE `sqrt_rn`/`div_rn` NoPE Q/K RMSNorm across all 16 NoPE layers (`-90%`), gated to prefill (`T >= 256`, non-graph-captured) to keep decode bit-identical.
6. **SM121 Triton Attention Fast Paths (`triton_attn_sm121.py`):**
   - BF16/FP16-KV SM121 Triton attention for DSpark drafting and a 2D fast path for short sliding-window layers (`0 < SW <= 1024`), avoiding unnecessary split-K `reduce_segments` launches.
7. **Zero-Sync 4-Rank Prefill Profiler (`prefill_profiler.py`, `scripts/parse_prefill_trace.py`):**
   - Opt-in (`SPARK_ERGO_PREFILL_TRACE=<dir>`) multi-stream profiler with zero overhead when unset and `0.01%` wall-time conservation parsing across main and comm streams.
