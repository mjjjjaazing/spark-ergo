# spark-ergo

High-throughput vLLM + EXL3 serving stack for **Amazon Ergo (1.1T MoE, 55B active)** on **4× NVIDIA DGX Spark (GB10 / `sm_121a`)** over switchless dual-ConnectX-7 200 GbE RoCE (`ring4`).

![Amazon Ergo 1.1T on 4x NVIDIA DGX Spark — 24h Update Overview](docs/spark-ergo-v2-overview.png)

Built for production OpenAI-compatible serving with full `vLLM` continuous batching, automatic prefix caching, native Ergo tool-calling and reasoning parsers, `K=7` full-vocab DSpark speculative decoding, and custom SM121 CUDA/Triton kernels.

> **Hardware & OS Scope:** Engineered and validated specifically for **4× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified memory per node)** linked in a switchless 4-node RoCE ring, running the **stock 4 KiB DGX Spark OS kernel** (no custom 64 KiB kernel or `memory_saver` DKMS required). Single-node setups and non-SM121 GPUs are not supported.

---

## Verified 4× DGX Spark Performance (`tp4-ring-exl3-250`)

![Amazon Ergo 1.1T on 4x NVIDIA DGX Spark Benchmarks](docs/benchmarks-4x-spark.png)

Measured live on 4× DGX Spark running [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (2.50 bpw `mcg` EXL3, TP4 sharded) + [`HawkBearPig/Ergo-dspark-EXL3-4bit`](https://huggingface.co/HawkBearPig/Ergo-dspark-EXL3-4bit) (`K=7`, isolated BF16 `--draft-kv-pool`) + `8 GiB/rank` Hybrid FP8 target KV cache (`524,288` max context, `711,029` logical KV tokens, `prefix_cache_retention_interval=8192`):

| Workload | `spark-ergo` (vLLM + EXL3 2.50 bpw + `K=7` DSpark) | Notes |
|---|---:|---|
| **Max context / KV pool** | **`524,288` (`512K`)** / **`711,029` KV tokens** | Hybrid KV + isolated `--draft-kv-pool` (`0%` padding waste, native `bs=64`, `8 GiB/rank`) |
| **Cold prefill (`1.6K`)** | **`1,304 tok/s`** (`1.26s`) | `+30%` over initial release (`963–1,037 tok/s`) |
| **Cold prefill (`4.1K`)** | **`1,693 tok/s`** (`2.43s`) | Stage C N-chunk + zero-SM RDMA ring |
| **Cold prefill (`8.2K`)** | **`1,774–1,867 tok/s`** (`4.40–4.64s`) | Faster at `8.2K` than initial release was at `6.5K` (`5.21s`) |
| **Cold prefill (`30K`)** | **`1,945–2,007 tok/s`** (`15.01–15.49s`) | **`+68%`** over initial release (`~1,193 tok/s`, `25.3s`) |
| **Cold prefill (`60K`)** | **`1,796–1,865 tok/s`** (`32.29–33.53s`) | Custom `sm_121a` CUDA FP8 flash prefill attention (`145 TF`) |
| **Cold prefill (`100K`)** | **`1,803–1,846 tok/s`** (`54.06–55.36s`) | **`-37s` (`-41%`)** cold TTFT vs initial release (`91.2s`) |
| **Cold prefill (`275K`)** | **`1,537–1,569 tok/s`** (`172.1–178.9s`) | Single-session `270K–275K`-token prefill cleanly inside `8 GiB/rank` KV |
| **Warm chat (`100K` / `275K` cached prefix)** | **`0.28s` TTFT (`100K`) / `0.53–0.60s` TTFT (`275K`)** | `99.99%` same-session prefix hit; **`77–78%` cross-session hit even after `>32K`/`100K` sessions** (`3.7–5.1s` vs `17–21s` cold) |
| **Decode (`c=1`)** | **`44.9 tok/s`** (128-tok) / **`48.5 tok/s`** (512-tok code) | **`111–113 ms/step`** (`-16%` step latency vs `133 ms` initial release) |
| **Decode (`c=2`)** | **`56.7 tok/s`** aggregate | Continuous batching + Sparknet one-shot `ReduceScatter` |
| **Decode (`c=4`)** | **`92.0–97.0 tok/s`** aggregate | `192 ms/step` warm, SM121 `decode_moe` v4 + `fp8_gemv_sm121` |
| **Decode (`c=8`)** | **`116.6–126.4 tok/s`** aggregate | `268–287 ms/step` full `T=64` CUDAGraph-captured verification |
| **Frozen quality gate (`./bin/spark-ergo eval`)** | **`6/6` pass, `100%` tools, `0` det diffs** | Verified across consecutive warm passes; diverse `3.7K`-tok KL `0.043` |
| **Host RAM headroom** | **`5.4–7.1 GiB` available / node** (`<= 112 GiB` cap) | `status=running`, `0` OOMs, `0` restarts, `0` Xids |

### How This Compares to Native C++ (`dgpp`) on 4× DGX Spark
- **Cold prefill (`1.6K–100K`):** `spark-ergo` is **`2.5×–3.9×` faster** (`1,774–1,982 tok/s` vs `~470–550 tok/s`, cutting a 100K cold prefill from `>3m` down to `54s`).
- **Concurrent serving (`c=4`, `c=8`) & OpenAI API:** `spark-ergo` leads on multi-request aggregate throughput (`92–97 tok/s` at `c=4`, `117–126 tok/s` at `c=8`) while providing standard vLLM OpenAI endpoints, prefix caching, reasoning parsing, and strict function calling.
- **Single-stream `c=1` decode:** With `112–113 ms/step` (`44.9–48.5 tok/s`), `spark-ergo` now matches bare-metal C++ `dgpp` (`~45–52 tok/s`) on single-stream code decode.

---

## Key Optimizations

![SM121 Kernel Pipeline and 4x DGX Spark UMA Architecture](docs/architecture-4x-spark.png)

- **SM121 EXL3 Decode v4 + Small-M FP8 GEMV (`spark_ergo/csrc/decode_moe_sm121.cu`, `fp8_gemv_sm121.cu`):** Specialized 2-bit-up / 3-bit-down MCG decode (`230 GB/s` sustained LPDDR5X), zero-spill `fp8_gemv_sm121` (`M=1..8`), CUDAGraph-safe Sparknet one-shot `ReduceScatter` at `T >= 8`, fused shared+routed Triton combine, decode router∥shared overlap, and lossless `dspark_draft_topk=4096` + draft-only FP8 LM head (`133 → 112–113 ms/step`).
- **Zero-SM Pinned-UMA Dual-Rail RDMA Prefill Ring (`spark_ergo/csrc/prefill_rdma_ring.cu`, `prefill_rdma_ring.py`):** Moves prefill MoE RS/AG and `wo` AllReduce off NCCL onto a pinned-UMA dual-rail `libibverbs` RoCE ring (`cuStreamWaitValue32`/`cuStreamWriteValue32`, `0` GPU SMs, `24.57 GB/s` send = `98.3%` of 200GbE line rate, `1.7–3.35×` NCCL P2P), freeing GPU SMs for concurrent MoE/CUTLASS compute and unlocking `N=2` Stage C (`mc=4096`, `nsub=8`).
- **SM121 FP8-MMA Grouped Prefill v4 (`spark_ergo/csrc/grouped_prefill_fp8_v4.cu`):** Shared `up_suh` rotation across all 256 experts (8× smaller rotation buffer), `FLAG_DOWN_N512` (`1.15×` faster `moe.down`, `88 TF` total MoE at `M=4096`, `0` spills), and `NVFP4-b16` RS + zero-unpack `FP8-b128h` AG (`prefill_comm_kernels_v3.cu`, outlier ch `2094`).
- **Custom `sm_121a` CUDA FP8 Flash Prefill Attention (`spark_ergo/csrc/flash_prefill_fp8_sm121.cu`, `flash_prefill_fp8_sm121.py`):** Runs both `Q K^T` and `P V` on Blackwell FP8 E4M3 tensor cores (`140–145 TFLOP/s` = `82%` of GB10 peak, `1.65–1.79×` faster than Triton across `ctx=0..100K`, `0` spills) with persistent grow-only split-KV scratch and `max_splits=2`.
- **Fused Norm+Quant+WHT v2 (`spark_ergo/csrc/fused_norm_quant_v2.cu`, `prefill_fast_ops_v2.py`):** Single-pass `FP8-b128h` residual norm + per-token FP8 quantization + shared-`up_suh` Walsh-Hadamard rotation (`0` spills), eliminating all 378 AllGather unpack launches per prefill step.
- **Stage C N-Chunk Cross-Layer Overlap (`spark_ergo/vllm_plugin/stage_c_nchunk.py`, `ergo_exl3_model.py`):** Generalized balanced `N`-chunk cross-layer overlap hiding `wo` AllReduce and MoE ring tails behind attention compute.
- **Hybrid KV + Cross-Session DSpark Prefix Caching (`spark_ergo/vllm_plugin/__init__.py`, `SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS=1`):** Runs Ergo's 48 local SWA + 16 global layers on vLLM's Hybrid KV manager with isolated `--draft-kv-pool` (`711K` logical KV slots, `512K` context in `8 GiB/rank`) and caches all already-backed Pool 1 draft blocks into Pool 1's isolated LRU so fresh sessions/subagents sharing a 20K–30K system+tools prefix retain **`77–78%` prefix hits (`3.3–5.6×` faster TTFT)** even after earlier sessions exceed `32K` or `100K` tokens—at zero extra RAM and zero decode/prefill cost.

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
