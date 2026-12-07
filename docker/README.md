# Docker Build Guide

`docker/Dockerfile` builds a single self-contained `aarch64` image for NVIDIA DGX Spark (`sm_121a`) directly from public upstream sources:

- Official arm64 `vllm/vllm-openai` Ergo image (`ErgoForCausalLM`, `DSparkDraftModel`, native `ergo` tool & reasoning parsers)
- [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) SM121 EXL3 CUDA extension (`exl3_moe_mixedk`, `K=2..6`)
- [`sparknet` v0.6.0](https://github.com/christopherowen/dgx-spark-networking) switchless `oneshot-ring4` RoCE collectives
- Custom SM121 CUDA libraries compiled with `nvcc -arch=sm_121a`:
  - `spark_ergo/csrc/libdecode_moe_sm121.so`
  - `spark_ergo/csrc/libgrouped_prefill.so`
  - `spark_ergo/csrc/libgrouped_prefill_fp8.so`

## Build on Each DGX Spark Node

```bash
docker build -f docker/Dockerfile -t spark-ergo-exl3:dev .
```

## Verify the Built Image (SM121 GPU Tests)

```bash
docker run --rm --gpus=all --ipc=host --entrypoint python3 \
  -v "$(pwd)/tests:/tests:ro" \
  spark-ergo-exl3:dev -m unittest discover -s /tests -q
```
