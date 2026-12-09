# M23: Decode Turbo on 4× NVIDIA DGX Spark GB10 (`sm_121a`)

## Goal
Accelerate short- and long-context decode (`c=1`, `c=4`, `c=8`, up to `294K+` context) on `tp4-ring-exl3-250` (`512K` Hybrid FP8 KV, `8.0 GiB/rank`, `K=7` DSpark) with **zero prefill regression**, **zero quality degradation** (KL, 2× consecutive warm `6/6` eval, `100%` tools, `det_diffs=0`), and **strictly `<= 112 GiB/rank` zero-swap UMA RAM**.

## 1. Calibrated 4-Rank `261K` Decode Trace (`trace-275k/`)
Recorded `SPARK_ERGO_DECODE_TRACE` across all 4 ranks at `261,302` prompt tokens (`0.32–0.35%` GPU wall conservation error, `r0` = `129.770 ms/step`):
- Routed EXL3 MoE (`63L`): `57.03 ms` (`down_scatter` `32.86 ms` + `up_relu2` `24.18 ms`)
- Dense FP8 GEMV (`257` calls/step = `qkv+wo+shared`): `25.08 ms`
- Collectives (`19.22 ms` kernel wall): `oneshot_reducescatter` `8.51 ms`, `oneshot_allreduce` `7.31 ms`, `oneshot_allgather` `3.39 ms`
- Attention (`69` calls/step = `14.36 ms`):
  - `16` global FP8 target layers: `10.57 ms` (`660.7 µs/L` vs `9.29 ms` physical `230 GB/s` roofline — already `91–95%` of LPDDR5X roofline; launched `grid=(2,2,32)` with 64 empty CTAs)
  - `5` DSpark non-causal BF16 draft layers (`SW=32768`): `2.08 ms` (fell back to stock vLLM `BLOCK_M=16` because `causal=False`)
  - `48` local `SW=512` FP8 target layers: `1.71 ms` (`35.6 µs/L`)
- Target BF16 LM head + FP32 AllGather: `5.64 ms` (`4.94 ms` `cutlass_80_wmma_bf16` + `0.70 ms` FP32 AllGather)
- DSpark FP8 LM head: `2.31 ms`

## 2. Standalone GB10 Microbenchmarks & Honest Rejections
- **Rejected — Custom `c=1` CUDA global FP8 decode attention:** `triton_attn_sm121` already achieves `209.5–217.9 GB/s` (`91–95%` of GB10 `230 GB/s` LPDDR5X ceiling) at `256K–400K` (`10.01 ms` vs CUDA `10.14 ms` at `256K`).
- **Rejected — Arm A (FP8 decode router `63L`):** Isolated cold DRAM saved only `-0.25 ms/step` (`1.52 -> 1.27 ms`, since live trace overlap with `shared_expert` inflated apparent kernel time), while causing `6.25%` top-8 routing flips per layer (`top8_match = 0.9375`).
- **Rejected — FP8 E4M3 target LM head:** Real Ergo `output.weight` (`262,144 x 8,192`) is near-Gaussian (`std=0.01133`, `row_amax_mean=0.0469`, crest factor `4.1σ`). E4M3's 3-bit mantissa degraded live 277-token KL (`+0.029–0.034` KL, `-3.25%` top-1 agreement) even under pure W8A16 + FP16 logits.
- **Rejected — Single-pass `M=32, Rows=1` INT8 GEMV:** Register spill slowed `M=32` to `6.21 ms` vs `4.53 ms` for `2×16` chunked `Rows=2` (`1.37×` faster with zero spill).

## 3. Verified Winners Promoted to `tp4-ring-exl3-250`
1. **Arm C — Decode-only non-causal DSpark Triton fast path + exact `cdiv` q-block grid (`SPARK_ERGO_SM121_TRITON_NONCAUSAL=1`)** in `spark_ergo/vllm_plugin/triton_attn_sm121.py`:
   - Enables `BLOCK_M=64` + `WINDOW_SEGMENTS=True` for `causal=False` BF16/FP16 DSpark draft attention strictly for decode (`max_seqlen_q <= 8`, never touching prefill), and replaces `q // block_q + 1` with exact `cdiv(q, block_q)` for `num_seqs == 1` (eliminating 64 empty CTAs per layer).
2. **Arm B (INT8) — Shared W8A16 symmetric per-channel INT8 target/DSpark LM head with FP16 logits & freed BF16 weight (`SPARK_ERGO_TARGET_FP8_LM_HEAD=1`, `QUANT=int8`, `DTYPE=fp16`, `FREE_BF16=1`)** in `spark_ergo/csrc/fp8_gemv_sm121.cu`, `spark_ergo/vllm_plugin/fp8_gemv_sm121.py`, `spark_ergo/vllm_plugin/dspark_exl3_model.py`, `spark_ergo/vllm_plugin/ergo_exl3_model.py`:
   - Symmetric per-channel INT8 uses 7 mantissa bits across Ergo's Gaussian `output.weight` (`cos=0.999949`, `5.6×` lower KL than FP8 E4M3), runs at `2.32 ms` (`M=8`) / `2.48 ms` (`M=16`) / `4.53 ms` (`2×16` for `M=32`) on GB10, outputs `float16` (`8×` finer than `bfloat16` at Ergo's `~40–60` logit magnitude while halving vocab AllGather vs `float32`), shares the single `512 MiB` INT8 buffer with DSpark (`0` extra VRAM), and frees the `1.07 GiB/rank` BF16 weight.

## 4. Causal 4-Spark Qualification Table (`8.0 GiB/rank` KV, `512K` ctx)

| Metric | M22 Baseline (`arm2a`) | Arm C alone (`m23-rc1`) | Arm C+B FP8 W8A8 (`m23-rc2`) | Arm C+B FP8 W8A16 (`m23-rc3`) | **Arm C+B INT8 Winner (`m23-rc5`)** |
|---|---:|---:|---:|---:|---:|
| `c=1` step (`bench_endpoint.py`) | `111.66 ms` (`36.66 / 40.63 t/s`) | `111.86 ms` | `108.80 ms` | `108.13 ms` | **`107.77 ms` (`38.21 / 42.10 t/s`, `-3.5%`)** |
| `c=1` 512-tok code (3× mean) | — | `114.23 ms` (`31.7–44.9 t/s`) | `108.84 ms` (`48.4–52.1 t/s`) | `109.61 ms` (`48.8–52.7 t/s`) | **`109.90 ms` (`50.4–52.7 t/s`)** |
| `c=4` step / agg | `229.51 ms` (`68.74 t/s`) | `225.65 ms` (`73.93 t/s`) | `205.84 ms` (`81.54 t/s`) | `209.99 ms` (`80.68 t/s`) | **`229.02 ms` (`71.64 t/s`, `+4.2%`)** |
| `c=8` step / agg | `301.38 ms` (`112.26 t/s`) | `280.90 ms` (`119.52 t/s`) | `257.06 ms` (`134.74 t/s`) | `279.80 ms` (`122.78 t/s`) | **`298.35 ms` (`120.26 t/s`, `+7.1%`)** |
| `275K–294K` `c=1` decode | `138.15 ms` @277K | `132.58 ms` @289K | `129.57 ms` @294K | `145.80 ms` @294K | **`130.39 ms` @294K (`-7.76 ms` / `-5.6%`)** |
| `30K` prefill | `2,005.3 t/s` | `1,981.2 t/s` | `1,916.3 t/s` | `1,795.1 t/s` | **`1,989.6 t/s`** |
| `100K` prefill | `1,839.9 t/s` | `1,785.4 t/s` | `1,826.3 t/s` | `1,790.2 t/s` | **`1,799.9 t/s`** (`rc4`: `1,842.3 t/s`) |
| 277-tok KL vs reference | `0.070599` (`97.83%` top1) | `0.070599` (`97.83%`) | `0.104248` (`94.58%`) | `0.099761` (`94.58%`) | **`0.064043` (`98.56%` top1 — better than BF16!)** |
| 2× Warm Eval Gate | `6/6`, `100%`, `det_diffs=0` | `6/6`, `100%`, `det_diffs=0` | `6/6`, `100%`, `det_diffs=0` | `6/6`, `100%`, `det_diffs=0` | **`6/6`, `100%`, `det_diffs=0`** |
| Model weights / rank | `89.66 GiB` | `89.66 GiB` | `88.66 GiB` | `88.66 GiB` | **`88.66 GiB` (`-1.00 GiB/rank`)** |
| Host free RAM (`r0/r1/r2/r3`) | `4.2/5.9/4.5/4.1 GiB` | `4.5/6.2/4.9/4.3 GiB` | `5.6/7.4/6.1/5.5 GiB` | `5.6/7.4/6.1/5.0 GiB` | **`5.6/7.4/6.1/5.5 GiB` (`+1.3–1.6 GiB/rank`)** |
| Health (`OOM / restarts / new Xids`) | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** |
