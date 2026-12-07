# spark-ergo

High-throughput vLLM + EXL3 serving stack for **Amazon Ergo (1.1T MoE, 55B active)** on **4× NVIDIA DGX Spark (GB10 / `sm_121a`)** over switchless dual-ConnectX-7 200 GbE RoCE (`ring4`).

![Amazon Ergo 1.1T on 4x NVIDIA DGX Spark Benchmarks](docs/benchmarks-4x-spark.png)

Built for production OpenAI-compatible serving with full `vLLM` continuous batching, automatic prefix caching, native Ergo tool-calling and reasoning parsers, `K=7` full-vocab DSpark speculative decoding, and custom SM121 CUDA/Triton kernels.

> **Hardware & OS Scope:** Engineered and validated specifically for **4× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory per node)** linked in a switchless 4-node RoCE ring, running the **stock 4 KiB DGX Spark OS kernel** (no custom 64 KiB kernel or `memory_saver` DKMS required). Single-node setups and non-SM121 GPUs are not supported.

---

## Verified 4× DGX Spark Performance (`tp4-ring-exl3-250`)

![Amazon Ergo DeepSWE and 76K Cold Prefill Speed](docs/ergo-deepswe-and-speed.png)

Measured live on 4× DGX Spark running [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (2.50 bpw `mcg` EXL3, TP4 sharded) + [`HawkBearPig/Ergo-dspark-EXL3-4bit`](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit) (`K=7`, BF16 draft KV pool) + `8 GiB/rank` unified FP8 target KV cache:

| Workload | `spark-ergo` (vLLM + EXL3 2.50 bpw + `K=7` DSpark) | Notes |
|---|---:|---|
| **Cold prefill (`2K`)** | **`963–1,037 tok/s`** (`1.59–1.71s`) | Zero-copy per-token FP8 dense + FP8-MMA MoE |
| **Cold prefill (`6.5K`)** | **`1,185–1,248 tok/s`** (`5.21s` warm JIT) | Stage C cross-layer overlap active |
| **Cold prefill (`38–40K`)** | **`1,164–1,239 tok/s`** (`30.9–33.4s`) | 5× `mc=4096` ping-pong Ring-FP8-RS chunks |
| **Cold prefill (`75–80K`)** | **`1,184–1,198 tok/s`** (`63.6–64.3s`) | `~2.5×` faster than public 4× Spark cold prefill baselines |
| **Warm chat (`76K` cached prefix, `128` tok)** | **`30.9 tok/s`** (`0.72s` TTFT, `4.83s` wall) | Automatic prefix caching, zero sliding-window eviction |
| **Decode (`c=1`)** | **`38.8–43.2 tok/s`** | SM121 `decode_moe_sm121` CUDA graphs + `K=7` DSpark |
| **Decode (`c=2`)** | **`51.7–57.7 tok/s`** aggregate | Continuous batching + Sparknet one-shot collectives |
| **Decode (`c=4`)** | **`77.7–93.7 tok/s`** aggregate | SM121 SW-2D Triton attention + decode RS+AG |
| **Decode (`c=8`)** | **`111.0–131.4 tok/s`** aggregate | Full `T=64` CUDAGraph-captured verification |
| **Frozen quality gate (`./bin/spark-ergo eval`)** | **`6/6` pass, `100%` tools, `0` det diffs** | Verified across consecutive warm passes |
| **Host RAM headroom** | **`10–12 GiB` available / node** | `status=running`, `0` OOMs, `0` restarts |

### How This Compares to Native C++ (`dgpp`) on 4× DGX Spark
- **Cold prefill (`2K–77K`):** `spark-ergo` is **`1.8×–2.6×` faster** (`~1,184–1,248 tok/s` vs `~470–550 tok/s`, cutting a 76K cold prefill from `~2m 45s` down to `~64s`).
- **Concurrent serving (`c=4`, `c=8`) & OpenAI API:** `spark-ergo` leads on multi-request aggregate throughput (`up to 93.7 tok/s` at `c=4`, `up to 131.4 tok/s` at `c=8`) while providing standard vLLM OpenAI endpoints, prefix caching, reasoning parsing, and strict function calling.
- **Single-stream `c=1` peak code decode:** Bare-metal C++ `dgpp` still edges out peak single-stream code decode (`~45–52 tok/s` vs our `~39–43 tok/s`) due to zero Python runner overhead.

---

## Key Optimizations

![SM121 Kernel Pipeline and 4x DGX Spark UMA Architecture](docs/architecture-4x-spark.png)

- **SM121 EXL3 Decode Kernel (`spark_ergo/csrc/decode_moe_sm121.cu`):** Fused CUDAGraph-safe EXL3 MoE decode for `T=1..64` with bank-conflict-free SMEM staging and CUDAGraph-safe decode `ReduceScatter + LocalNorm + Sparknet One-Shot AllGather`.
- **Decode-Ahead SM121 FP8-MMA Grouped Prefill (`spark_ergo/csrc/grouped_prefill_fp8.cu`):** 5-stage decode-ahead pipeline with 0 register spills feeding Blackwell FP8 tensor cores directly from EXL3 trellis weights.
- **Bidirectional 3-Hop Ring-FP8-RS (`spark_ergo/vllm_plugin/grouped_prefill.py`):** Block-128 FP8 ring reduce-scatter on a high-priority NCCL stream, cutting inter-node prefill traffic by ~2×.
- **Stage C Cross-Layer Two-Micro-Batch Overlap (`spark_ergo/vllm_plugin/ergo_exl3_model.py`):** Overlaps Layer `L` half-0 attention + zero-copy `wo_0` GEMM/AllReduce inside Layer `L-1`'s MoE ring tail (`70.9%` comm overlap, `-97.6%` exposed `wo` AllReduce).
- **Per-Token FP8 Dense GEMMs + Zero-Copy `out=` (`spark_ergo/vllm_plugin/ergo_exl3_quant.py`):** Per-channel weight quantization + single-pass dynamic per-token FP8 quantization writing directly into persistent workspaces (`-97.7%` `Memcpy DtoD`).
- **Fused Prefill Triton Ops (`spark_ergo/vllm_plugin/fused_prefill_ops.py`):** Single-pass shared-expert `ReLU^2` + FP8 quant (`-95%`) and single-launch IEEE `sqrt_rn`/`div_rn` NoPE Q/K RMSNorm (`-90%`), gated to prefill (`T >= 256`).
- **SM121 Triton Attention Fast Paths (`spark_ergo/vllm_plugin/triton_attn_sm121.py`):** BF16/FP16-KV DSpark attention and short sliding-window (`SW <= 1024`) 2D mode avoiding split-K reduction launches.

See [docs/architecture.md](docs/architecture.md) for full technical details.

---

## Switchless 4× DGX Spark RoCE Wiring (`ring4`)

Each DGX Spark exposes two dual-port ConnectX-7 RoCE HCAs (`rocep1s0f0`/`roceP2p1s0f0` for the clockwise neighbor, `rocep1s0f1`/`roceP2p1s0f1` for the counter-clockwise neighbor). Connect all 4 nodes in a closed point-to-point ring using 4× QSFP56 DAC cables (no switch required) with one dedicated `/24` per RoCE link (RFC 2544 example subnets matching [`config/nodes.example.json`](config/nodes.example.json)):

```text
           f0: 198.18.0.0/24 & 198.18.1.0/24  --->  f1
   +-----------------------+                  +-----------------------+
   |   dgx1  (Rank 0)      |==================|   dgx2  (Rank 1)      |
   |   Head / API :8000    |  200 GbE RoCE    |   Headless Worker     |
   |   Mgmt: 192.0.2.71    |                  |   Mgmt: 192.0.2.72    |
   +-----------------------+                  +-----------------------+
        ^                                                |
        | f1: 198.18.6/24                                | f0: 198.18.2/24
        |     198.18.7/24                                |     198.18.3/24
        | (200 GbE RoCE)                                 | (200 GbE RoCE)
        |                                                v
   +-----------------------+                  +-----------------------+
   |   dgx4  (Rank 3)      |==================|   dgx3  (Rank 2)      |
   |   Headless Worker     |  200 GbE RoCE    |   Headless Worker     |
   |   Mgmt: 192.0.2.74    |                  |   Mgmt: 192.0.2.73    |
   +-----------------------+                  +-----------------------+
           f1  <---  198.18.4.0/24 & 198.18.5.0/24 :f0
```

- Every rank must reach Rank 0's `management_ip` over the management LAN (`enP7s7` by default; override via `"management_ifname"` in `config/nodes.json`) for vLLM/Gloo bootstrap (`MASTER_PORT=29500`).
- Run `./bin/spark-ergo doctor --nodes config/nodes.json --live` before launching to verify symmetric RoCE peer mapping, RDMA device visibility, Docker, and disk headroom across all 4 nodes.

---

## Quickstart (4× DGX Spark)

### 1. Configure Your 4-Node Ring Topology
Copy the example node map and fill in your 4 nodes' management IPs, SSH user, management NIC (`management_ifname`, default `enP7s7` — check with `ip -br addr`), and point-to-point RoCE subnets:

```bash
cp config/nodes.example.json config/nodes.json
./bin/spark-ergo validate
./bin/spark-ergo doctor --nodes config/nodes.json --live
```

### 2. Build the Container Image on All 4 Nodes
Clone this repo onto each DGX Spark and build the self-contained SM121 image (all CUDA extensions and `sparknet v0.6.0` are built inside the container):

```bash
docker build -f docker/Dockerfile -t spark-ergo-exl3:dev .
```

### 3. Download, TP4-Shard & Stage the Weights
Download [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (`~363 GiB`, downloaded once on any node/NAS with `>= 460 GiB` free) and [`HawkBearPig/Ergo-dspark-EXL3-4bit`](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit) (`~1.8 GiB`):

```bash
hf download Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks --local-dir /data/Ergo-1.1T-EXL3-4x-DGX-Sparks
hf download HawkBearPig/Ergo-dspark-EXL3-4bit --local-dir /data/Ergo-dspark-EXL3-4bit
```

Slice the 4 zero-skew TP4 rank shards (`~90.8 GiB/rank`) using the container image built in Step 2 (no host PyTorch install needed):

```bash
for rank in 0 1 2 3; do
  docker run --rm --entrypoint python3 \
    -v /data/Ergo-1.1T-EXL3-4x-DGX-Sparks:/src:ro \
    -v /data/sharded:/dst:rw \
    spark-ergo-exl3:dev scripts/shard_ergo_tp4.py \
    --src /src --dst "/dst/rank-${rank}" --rank "${rank}" --tp-size 4
done
```

On each matching DGX Spark node (`rank-0` → node 0, ..., `rank-3` → node 3), stage the rank shard, the drafter, and persistent cache directories (exact paths expected by `./bin/spark-ergo render`):

```bash
# Run on each rank r ∈ {0, 1, 2, 3}:
mkdir -p "$HOME/spark-ergo/sharded/ergo-mia-exl3-2.50bpw-tp4" \
         "$HOME/spark-ergo-cache" "$HOME/.cache/huggingface"
# Copy /data/sharded/rank-${r}    -> "$HOME/spark-ergo/sharded/ergo-mia-exl3-2.50bpw-tp4/rank-${r}"
# Copy /data/Ergo-dspark-EXL3-4bit -> "$HOME/spark-ergo/dspark-exl3-4bit"
```

### 4. Render & Launch All 4 Ranks
Drop Linux file page caches on all 4 Sparks before cold launch (important on 128 GB UMA after copying ~91 GiB of shards), then render the exact per-rank `docker run` commands:

```bash
# On all 4 Sparks:
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches

# Render exact commands for all 4 ranks (defaults to profile tp4-ring-exl3-250):
./bin/spark-ergo render --nodes config/nodes.json --image spark-ergo-exl3:dev
```

Run the rendered `docker run` command on each rank (`r0` head + `r1..r3` headless workers). Startup takes ~2.5 minutes and exposes an OpenAI-compatible API on port `8000` of rank 0.

Quick smoke test once rank 0 logs `Application startup complete`:

```bash
curl -s http://<rank0-ip>:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "amazon-ergo-tp4-ring-exl3-250",
    "messages": [{"role": "user", "content": "Write a concise CUDA warp-level reduction in 10 lines."}],
    "max_tokens": 256
  }' | jq -r '.choices[0].message.content'
```

### 5. Verify Quality, Warm Prefix Cache & Benchmark
```bash
# Frozen deterministic quality + tool-calling gate (prime once, then verify warm passes)
./bin/spark-ergo eval \
  --base-url http://<rank0-ip>:8000 \
  --model amazon-ergo-tp4-ring-exl3-250

# Concurrency (c=1,2,4,8) + prefill benchmark
python3 scripts/bench_endpoint.py \
  --base-url http://<rank0-ip>:8000 \
  --model amazon-ergo-tp4-ring-exl3-250 \
  --decode-tokens 128 \
  --concurrencies 1,2,4,8 \
  --prefills 2048,8192

# Optional: pre-warm a long system/codebase prompt into vLLM's automatic prefix cache
python3 scripts/warm_prefix.py \
  --base-url http://<rank0-ip>:8000 \
  --model amazon-ergo-tp4-ring-exl3-250 \
  --system-prompt-file /path/to/system_prompt.txt
```

---

## Troubleshooting (4× DGX Spark)

- **`ncclCommInitRank` hangs or timeouts during startup:**
  - Verify your management NIC name (`ip -br addr`) matches `"management_ifname"` in `config/nodes.json` (default `enP7s7`; sets `GLOO_SOCKET_IFNAME`, `NCCL_SOCKET_IFNAME`, and `TP_SOCKET_IFNAME`).
  - Verify all 4 RoCE HCAs (`rocep1s0f0`, `roceP2p1s0f0`, `rocep1s0f1`, `roceP2p1s0f1`) are `ACTIVE` (`ibv_devinfo -v | grep state`) and that each point-to-point `/24` matches `config/nodes.json` symmetrically (`./bin/spark-ergo doctor --nodes config/nodes.json --live`).
  - Confirm Docker runs with `--network=host --ipc=host --device=/dev/infiniband:/dev/infiniband:rwm --cap-add=IPC_LOCK --ulimit=memlock=-1:-1` (all emitted automatically by `./bin/spark-ergo render`).
- **OOM or high memory pressure during cold load on 128 GB UMA:**
  - DGX Spark uses unified memory (CPU + GPU share the same 128 GB pool), so Linux file page cache from copying/sharding ~91 GiB of weights can starve CUDA allocations on cold launch. Drop clean page caches on all 4 nodes before starting the containers:
    ```bash
    sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
    ```
  - After startup settles, expect `10–12 GiB` of `MemAvailable` per node (`free -h`).
- **Port `8000` already in use or stale container conflict:**
  - Check running containers across all 4 nodes with `./bin/spark-ergo cluster status --nodes config/nodes.json`. To protect another production container name prefix from accidental clobbering, set `SPARK_ERGO_PROTECTED_CONTAINERS=<prefix>`.

---

## Opt-In 4-Rank Prefill Profiler

All profiling hooks are a zero-overhead no-op unless enabled explicitly:

```bash
# Set on all 4 ranks during launch:
-e SPARK_ERGO_PREFILL_TRACE=/cache/profiles
-e SPARK_ERGO_PREFILL_TRACE_STEPS=2,3
-e SPARK_ERGO_PREFILL_TRACE_MIN_TOKENS=8192

# Summarize gzipped Chrome traces with main/comm overlap & conservation check:
python3 scripts/parse_prefill_trace.py /path/to/r0_step3_T8192.json.gz
```

---

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
./bin/spark-ergo validate
```

---

## Credits & Upstream Projects

- **Amazon Ergo & DSpark:** [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)
- **2.50 bpw EXL3 Checkpoint:** [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks)
- **4-bit EXL3 DSpark Drafter:** [`HawkBearPig/Ergo-dspark-EXL3-4bit`](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit)
- **vLLM:** [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`vllm/vllm-openai:amazon-fmr-ergo`)
- **ExLlamaV3 SM121 Extension:** [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3)
- **Switchless RoCE Ring Collectives:** [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet v0.6.0`)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
