# M24A: Decode `shared_expert || MoE` Stream Overlap & `768K / 9.0 GiB` Re-test

## Verified Winner (`M24A-2`: `SPARK_ERGO_DECODE_SHARED_MOE_OVERLAP=1` @ `8.0 GiB / 512K`)
- **Mechanism:** In `ErgoExl3TPMoEFeedForward._forward_chunk` (`spark_ergo/vllm_plugin/ergo_exl3_model.py`), overlaps `shared_expert(x)` on side stream directly with `_route(x) + build_decode_worklist + decode_moe_sm121_into(slot_offset=1, shared_partial=None)`, copying `shared_partial` into `routes[:, 0, :]` before the **single** existing `oneshot_reducescatter(routes)`.
- **Zero extra RoCE barriers**, **100% bit-exact** (`KL = 0.064043`, `98.56%` top-1), **0 extra RAM**, **0 prefill impact**, **100% CUDA-graph safe**.
- **Measured 4-Spark Gains vs M23 (`arm-cb-int8-winner`) & M22 (`arm2a`):**
  - `c=1` 512-tok code (3× mean, ~300 steps): `109.90 -> 107.65 ms/step` (`107.85 / 107.16 / 107.94 ms`, **`-2.25 ms/step`** vs M23, **`-6.58 ms/step` / `-5.8%`** vs M22)
  - `c=1` (`bench_endpoint.py`, warm repeat): `107.77 -> 107.55 ms/step` (`ttft=0.338s`, **`-4.11 ms/step`** vs M22)
  - `c=4` (cold & warm repeat identical): `229.02 -> 226.34 / 226.33 ms/step` (**`75.04 agg / 23.06 per-req tok/s`**, **`-2.69 ms/step`** vs M23, **`+9.2%` agg / `+12.7%` per-req** vs M22)
  - `32K` / `294K` `c=1`: `117.79 -> 115.09 ms/step` (`-2.70 ms`) / `130.39 -> 129.60 ms/step` (`58.42 tok/s`, **`-8.55 ms/step`** vs M22 @ `277K`)
  - Quality & health: KL `0.064043` (`98.56%` top-1), 2× warm eval `6/6 PASS, 100% tools, det_diffs=0`, `5.4–7.7 GiB/rank` free RAM, `0` OOMs / restarts / new Xids.

## Honest Rejections
1. **`9.0 GiB / 768K` KV (`arm-kv9g-768k`, `arm-m24-final-768k`):**
   - Cold pass looked clean (`855,739` KV tokens, `106.7–108.5 ms/step`), **but** post-`294K` warm repeat exposed subtle UMA page-reclaim/swap pressure (`r2`/`r3` swap `+10–13 MiB`, warm `c=1` `107.6 -> 111.9 ms/step`, warm `c=8` `300 -> 317.4 ms/step`, TTFT `0.66 -> 1.18s`, `100K` prefill `1,809 -> 1,728 tok/s`).
   - Kept `8.0 GiB / 512K` as the rock-solid zero-degradation default (`5.4–7.7 GiB/rank` free, zero post-`294K` slowdown).
2. **`M24A-1` (`SPARK_ERGO_DECODE_SHARED_RS_OVERLAP=1`):**
   - Splitting `shared_partial` into a second `ReduceScatter` dropped cold `c=1` to `104.82 ms/step`, but warm repeat bounced to `110.29 ms/step` because `63` extra RoCE barriers per step ate the overlap win under steady-state jitter. Removed.
3. **INT8 W8A16 Decode Router:**
   - Benchmarked on 16 real Ergo `gate_kernel` layers: only `-0.85 ms/step` saved (`1.92 -> 1.07 ms`) while flipping `2.15%` of top-8 experts per layer (`top8_match = 0.9785`). Rejected.
