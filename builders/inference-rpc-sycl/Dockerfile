# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NereidForge SYCL RPC Worker — ggml-rpc-server built from a pinned llama.cpp
# commit with the SYCL backend (GGML_SYCL) and RPC enabled. This is the Intel
# XPU counterpart of the CUDA Worker: the predictor connects over --rpc and
# the SYCL backend drives Intel integrated and discrete GPUs through Level
# Zero. The image is amd64-only by design (Intel silicon only); it is
# published as a single-arch exception, the same class as the CUDA and
# trainer-xpu images (treaty §19.2.1). The build pins the llama.cpp commit
# whose build number matches the existing Vulkan RPC artifact (b13409), so
# SYCL and Vulkan Workers run the same inference code.
#
# Build recipe evidence: the pinned commit's own release.yml "ubuntu-24-sycl"
# job installs the oneAPI Deep Learning Essentials 2026.2 offline installer,
# the oneDNN 2026.1 offline installer, and the Level Zero SDK 1.34.0
# (u24.04) debs, then configures with icx/icpx. GGML_SYCL_DNN defaults ON, so
# oneDNN and oneMKL are required, not optional. The FP16 code path
# (GGML_SYCL_F16=ON) is the documented recommendation for most cases.
# The runtime stage installs the same client/kobuk NEO userspace stack as
# trainer-xpu, so the host supplies only the xe/i915 kernel module and
# /dev/dri; oneAPI runtime libraries are collected from the build stage
# next to the binaries.
ARG BASE_IMAGE=ubuntu:24.04
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1
ARG ONEAPI_DLE_URL=https://registrationcenter-download.intel.com/akdlm/IRC_NAS/aef232d2-aac5-4cd6-bceb-911019bbb6a8/intel-deep-learning-essentials-2026.2.0.640_offline.sh
ARG ONEDNN_URL=https://registrationcenter-download.intel.com/akdlm/IRC_NAS/46452a4a-7b7f-49f2-be4c-602a900180bb/intel-onednn-2026.1.0.625_offline.sh
ARG LEVEL_ZERO_VERSION=1.34.0

FROM ${BASE_IMAGE} AS build

ARG LLAMA_CPP_COMMIT
ARG ONEAPI_DLE_URL
ARG ONEDNN_URL
ARG LEVEL_ZERO_VERSION

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates cmake ninja-build wget libssl-dev pkg-config \
        g++ make git \
    && rm -rf /var/lib/apt/lists/*

# oneAPI Deep Learning Essentials (icx/icpx, oneMKL, oneDNN, SYCL runtime)
# and the standalone oneDNN package, exactly as the pinned release job does.
# Installers are pinned by URL and accept the EULA non-interactively.
RUN wget -q "${ONEAPI_DLE_URL}" -O /tmp/dle.sh \
    && bash /tmp/dle.sh -s -a --silent --eula accept \
    && rm -f /tmp/dle.sh \
    && wget -q "${ONEDNN_URL}" -O /tmp/onednn.sh \
    && bash /tmp/onednn.sh -s -a --silent --eula accept \
    && rm -f /tmp/onednn.sh \
    && test -f /opt/intel/oneapi/setvars.sh

# Level Zero SDK headers and loader, pinned to the release job's version.
# The NEO driver itself (libze-intel-gpu) is installed in the runtime stage.
RUN wget -q "https://github.com/oneapi-src/level-zero/releases/download/v${LEVEL_ZERO_VERSION}/libze1_${LEVEL_ZERO_VERSION}%2Bu24.04_amd64.deb" -O /tmp/libze1.deb \
    && wget -q "https://github.com/oneapi-src/level-zero/releases/download/v${LEVEL_ZERO_VERSION}/libze-dev_${LEVEL_ZERO_VERSION}%2Bu24.04_amd64.deb" -O /tmp/libze-dev.deb \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/libze1.deb /tmp/libze-dev.deb \
    && rm -f /tmp/libze1.deb /tmp/libze-dev.deb && rm -rf /var/lib/apt/lists/*

# Build ggml-rpc-server (plus llama-cli/llama-server for smoke tests) from
# the pinned commit. GGML_SYCL_F16=ON selects the FP16 code path.
RUN wget -q --tries=3 \
        "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
        -O /tmp/llama.tar.gz \
    && mkdir -p /tmp/llama-src && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /tmp/llama-src \
    && bash -c 'source /opt/intel/oneapi/setvars.sh \
        && cmake -S /tmp/llama-src -B /tmp/llama-build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_SYCL=ON -DGGML_RPC=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF \
            -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
            -DGGML_SYCL_F16=ON -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON \
            -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
            -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
            -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
        && cmake --build /tmp/llama-build \
            --target ggml-rpc-server llama-cli llama-server -j "$(nproc)"' \
    && mkdir -p /opt/rpc/lib \
    && cp -a /tmp/llama-build/bin/* /opt/rpc/ \
    && cp -a /opt/intel/oneapi/compiler/latest/bin/sycl-ls /opt/rpc/ \
    && bash -c 'source /opt/intel/oneapi/setvars.sh \
        && for bin in /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server /opt/rpc/sycl-ls; do \
            ldd "$bin" 2>/dev/null | sed -n "s/.* => \([^ ]*\) (.*/\1/p" | while read -r lib; do \
                case "$lib" in \
                    /usr/lib/*|/lib/*) ;; \
                    *) cp -L "$lib" /opt/rpc/lib/ 2>/dev/null || true ;; \
                esac; \
            done; \
        done' \
    && cp -a /opt/intel/oneapi/compiler/latest/lib/*.so* /opt/rpc/lib/ 2>/dev/null || true \
    && cp -a /opt/intel/oneapi/mkl/latest/lib/*.so* /opt/rpc/lib/ 2>/dev/null || true \
    && cp -a /opt/intel/oneapi/dnnl/latest/lib/*.so* /opt/rpc/lib/ 2>/dev/null || true \
    && cp -a /opt/intel/oneapi/tbb/latest/lib/*.so* /opt/rpc/lib/ 2>/dev/null || true \
    && cp -a /opt/intel/oneapi/umf/latest/lib/*.so* /opt/rpc/lib/ 2>/dev/null || true \
    && test -x /opt/rpc/ggml-rpc-server && test -x /opt/rpc/llama-cli

FROM ${BASE_IMAGE} AS runtime

ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1

LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='inference-rpc-sycl' \
      org.opencontainers.image.description='SYCL ggml-rpc-server Worker for NereidForge.' \
      org.opencontainers.image.vendor='NereidAI' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.upstream-name='ggml-org/llama.cpp' \
      org.opencontainers.image.upstream-revision="${LLAMA_CPP_COMMIT}"

ENV DEBIAN_FRONTEND=noninteractive
# Intel GPU userspace compute stack (client / kobuk PPA), same choice as
# trainer-xpu: the noble "unified" repo aborts in the Level-Zero command
# encoder on Battlemage. The host supplies the xe/i915 kernel module.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates gnupg wget software-properties-common \
    && add-apt-repository -y ppa:kobuk-team/intel-graphics \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        libze-intel-gpu1 libze1 intel-opencl-icd clinfo intel-ocloc \
        intel-metrics-discovery intel-gsc xpu-smi \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/rpc/ /opt/rpc/
# oneAPI runtime libraries live next to the binaries; setvars.sh is not
# sourced at runtime, so LD_LIBRARY_PATH carries the same lookup.
ENV LD_LIBRARY_PATH=/opt/rpc:/opt/rpc/lib
# CI builders have no /dev/dri, and `ggml-rpc-server --help` initializes the
# SYCL backend, so the build gate verifies linkage instead: chmod fails first
# if a binary is missing, then ldd must report no unresolved libraries. Real
# device enumeration and inference are validated at runtime with /dev/dri.
RUN set -eu; \
    chmod +x /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server /opt/rpc/sycl-ls; \
    ldd /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server /opt/rpc/sycl-ls \
        > /tmp/rpc-ldd.txt 2>&1 || true; \
    if grep -q 'not found' /tmp/rpc-ldd.txt; then \
        echo "Unresolved shared libraries under /opt/rpc:" >&2; \
        grep 'not found' /tmp/rpc-ldd.txt >&2; \
        rm -f /tmp/rpc-ldd.txt; \
        exit 1; \
    fi; \
    rm -f /tmp/rpc-ldd.txt

WORKDIR /opt/rpc
CMD ["/opt/rpc/ggml-rpc-server", "-H", "0.0.0.0", "-p", "50052", "-c"]
