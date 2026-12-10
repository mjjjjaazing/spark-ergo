# syntax=docker/dockerfile:1.7

# Self-contained 4x NVIDIA DGX Spark (GB10 / sm_121a / aarch64) serving image for Amazon Ergo (1.1T MoE):
# - Official arm64 vLLM base with native ErgoForCausalLM, DSparkDraftModel, and ergo tool/reasoning parsers
# - vcruz305/exllamav3 SM121 CUDA extension (exl3_moe_mixedk, K=2..6 mul1 codebook)
# - sparknet v0.6.0 switchless oneshot-ring4 RoCE collectives
# - Custom SM121 CUDA libraries: grouped_prefill (v1-v4 FP8-MMA), decode_moe_sm121 (v4), fp8_gemv_sm121,
#   prefill_comm_v2/v3, prefill_rdma_ring (zero-SM dual-rail libibverbs), fused_norm_quant (v1/v2),
#   and flash_prefill_fp8_sm121 (custom SM121 FP8-Q x FP8-KV prefill attention)
ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:76fa1e0c83d260a2c2590af53b7a699037bc1f7c2bbcc34f12a6707aabad16bc
ARG EXLLAMAV3_REPO=https://github.com/vcruz305/exllamav3.git
ARG EXLLAMAV3_REV=105936553aaa3d108fe144a3d4eea1e3286bb775
ARG SPARKNET_REF=v0.6.0
ARG MAX_JOBS=8

FROM ${BASE_IMAGE} AS base

ARG EXLLAMAV3_REPO
ARG EXLLAMAV3_REV
ARG SPARKNET_REF
ARG MAX_JOBS

USER root

ENV TORCH_CUDA_ARCH_LIST=12.1a \
    MAX_JOBS=${MAX_JOBS} \
    CPATH=/usr/local/cuda/include:/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include \
    VLLM_USE_RUST_FRONTEND=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=1048576 \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      ibverbs-utils \
      infiniband-diags \
      iproute2 \
      jq \
      libcusolver-dev-13-0 \
      libcusparse-dev-13-0 \
      libibverbs-dev \
      liburing-dev \
      ninja-build \
      perftest \
      rdma-core \
    && rm -rf /var/lib/apt/lists/*

# 1. Build vcruz305/exllamav3 SM121 extension (exl3_moe_mixedk + mul1 K=2..6 kernels).
RUN git clone "${EXLLAMAV3_REPO}" /opt/exllamav3 \
    && git -C /opt/exllamav3 checkout "${EXLLAMAV3_REV}" \
    && pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/exllamav3

# 2. Install sparknet v0.6.0 and pre-compile its libibverbs C proxy for switchless ring4 collectives.
RUN git clone --depth 1 --branch "${SPARKNET_REF}" \
      https://github.com/christopherowen/dgx-spark-networking.git /opt/sparknet \
    && pip install --no-cache-dir --no-deps -e /opt/sparknet \
    && python3 -c 'from sparknet.oneshot._proxy import load; print("sparknet proxy ABI:", load().roce_abi_version())'

# 3. Compile custom SM121 EXL3 prefill (FP8-MMA v1-v4 + BF16), decode (v4 + FP8 GEMV), zero-SM RDMA ring,
#    fused norm/quant (v1/v2), and SM121 FP8 flash prefill attention CUDA libraries.
COPY spark_ergo/csrc/ /opt/spark-ergo/spark_ergo/csrc/
RUN set -eu; \
    src=/opt/spark-ergo/spark_ergo/csrc; \
    headers=$(mktemp -d); \
    cp -a /opt/exllamav3/exllamav3/exllamav3_ext/. "$headers"; \
    git -C "$headers" apply "$src/exl3-tile-output.patch"; \
    torch_include=$(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "include")'); \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/grouped_prefill.cu" -o "$src/libgrouped_prefill.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/grouped_prefill_fp8.cu" -o "$src/libgrouped_prefill_fp8.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/grouped_prefill_fp8_v2.cu" -o "$src/libgrouped_prefill_fp8_v2.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/grouped_prefill_fp8_v3.cu" -o "$src/libgrouped_prefill_fp8_v3.so"; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a -DSPARK_ERGO_HW_E2M1=1 --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/grouped_prefill_fp8_v4.cu" -o "$src/libgrouped_prefill_fp8_v4.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        -I"$headers" -I"$torch_include" "$src/decode_moe_sm121.cu" -o "$src/libdecode_moe_sm121.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler=-fPIC -shared \
        "$src/fp8_gemv_sm121.cu" -o "$src/libfp8_gemv_sm121.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/int8_mm_sm121.cu" -o "$src/libint8_mm_sm121.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/prefill_comm_kernels.cu" -o "$src/libprefill_comm_v2.so"; \
    nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a -DSPARK_ERGO_HW_E2M1=1 --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/prefill_comm_kernels_v3.cu" -o "$src/libprefill_comm_v3.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a -Xcompiler=-fPIC -shared \
        "$src/prefill_rdma_ring.cu" -libverbs -lpthread -lcuda -o "$src/libprefill_rdma_ring.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/fused_norm_quant_sm121.cu" -o "$src/libfused_norm_quant_sm121.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/fused_norm_quant_v2.cu" -o "$src/libfused_norm_quant_v2.so"; \
    nvcc -O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr -Xcompiler=-fPIC -shared \
        "$src/flash_prefill_fp8_sm121.cu" -o "$src/libflash_prefill_fp8_sm121.so"; \
    rm -rf "$headers"

# 4. Install spark-ergo and register its vLLM plugin entry point.
COPY . /opt/spark-ergo
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/spark-ergo

LABEL org.opencontainers.image.title="spark-ergo" \
      org.opencontainers.image.description="4x NVIDIA DGX Spark switchless ring4 vLLM + EXL3 serving stack for Amazon Ergo (1.1T MoE)" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /opt/spark-ergo
