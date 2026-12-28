# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NereidForge CUDA RPC Worker — ggml-rpc-server built from a pinned llama.cpp
# commit with the CUDA backend (GGML_CUDA) and RPC enabled. This is the
# GPU-side counterpart of the CPU llama-server predictor: the predictor
# connects to this server over --rpc. The image is amd64-only by design
# (NVIDIA silicon only); it is published as a single-arch exception, the
# same class as the CUDA trainer images (treaty §19.2.1). The build pins the
# llama.cpp commit whose build number matches the existing Vulkan RPC
# artifact (b13409), so CUDA and Vulkan Workers run the same inference
# code. Runtime libraries (libcudart, libcublas, libcublasLt) are copied
# into the image; libcuda.so.1 is intentionally left to the host driver,
# matching the existing host-root Worker deployments.
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG UBUNTU_BASE_IMAGE=ubuntu:24.04
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1
ARG LLAMA_CPP_ARCH=86

FROM ${CUDA_IMAGE} AS build

ARG LLAMA_CPP_COMMIT
ARG LLAMA_CPP_ARCH

RUN apt-get update && apt-get install -y --allow-change-held-packages \
        git cmake ninja-build ca-certificates curl \
        cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-12-8 libcublas-dev-12-8 \
        cuda-nvml-dev-12-8 \
    && rm -rf /var/lib/apt/lists/*

# Build ggml-rpc-server (plus llama-cli/llama-server for smoke tests) from the
# pinned commit. GGML_CUDA_NO_VMM is left disabled (its default) so the CUDA driver
# library (libcuda.so) is linked; the nvml header is required by ggml-cuda.cu.
# CUDA::cuda_driver links the toolkit stub (SONAME libcuda.so.1); expose that
# SONAME in the stub directory so the executable link can resolve the
# transitive reference from libggml-cuda without a host driver. The runtime
# stage does not copy the stub, so the deployed image still uses the host
# driver (libcuda.so.1) at run time. NCCL is disabled: this Worker serves a
# single GPU and the runtime image intentionally ships no NCCL library.
RUN curl -fSL --retry 3 \
        "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
        -o /tmp/llama.tar.gz \
    && mkdir -p /tmp/llama-src && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /tmp/llama-src \
    && ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -S /tmp/llama-src -B /tmp/llama-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
        -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 \
        -DGGML_CUDA=ON -DGGML_RPC=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF \
        -DGGML_CUDA_NCCL=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=${LLAMA_CPP_ARCH} \
        -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    && cmake --build /tmp/llama-build \
        --target ggml-rpc-server llama-cli llama-server -j "$(nproc)" \
    && mkdir -p /opt/rpc \
    && cp -a /tmp/llama-build/bin/* /opt/rpc/ \
    && cp -a /usr/local/cuda/lib64/libcudart.so* /usr/local/cuda/lib64/libcublas.so* \
        /usr/local/cuda/lib64/libcublasLt.so* /opt/rpc/

FROM ${UBUNTU_BASE_IMAGE} AS runtime

ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1

LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='inference-rpc-cuda' \
      org.opencontainers.image.description='CUDA ggml-rpc-server Worker for NereidForge.' \
      org.opencontainers.image.vendor='NereidAI' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.upstream-name='ggml-org/llama.cpp' \
      org.opencontainers.image.upstream-revision="${LLAMA_CPP_COMMIT}"

COPY --from=build /opt/rpc/ /opt/rpc/

# The bundled CUDA runtime libraries and ggml shared objects live in /opt/rpc,
# outside the loader's default search path; carry that path for the binary
# and the build-time ldd gate.
ENV LD_LIBRARY_PATH=/opt/rpc

# ggml-cpu uses OpenMP (libgomp.so.1), which the minimal Ubuntu runtime base
# does not ship. The CUDA driver library is supplied by the host at run time,
# so the build-time linkage gate tolerates only libcuda.so.1 as unresolved.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    chmod +x /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server; \
    ldd /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server > /tmp/rpc-ldd.txt 2>&1 || true; \
    if grep 'not found' /tmp/rpc-ldd.txt | grep -v 'libcuda\.so\.1' > /tmp/rpc-missing.txt; then \
        echo "Unresolved shared libraries under /opt/rpc:" >&2; \
        cat /tmp/rpc-missing.txt >&2; \
        exit 1; \
    fi; \
    rm -f /tmp/rpc-ldd.txt /tmp/rpc-missing.txt

WORKDIR /opt/rpc
CMD ["/opt/rpc/ggml-rpc-server", "-H", "0.0.0.0", "-p", "50052", "-c"]
