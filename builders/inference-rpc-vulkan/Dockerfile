# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NereidForge Vulkan RPC Worker — ggml-rpc-server built from a pinned
# llama.cpp commit with the Vulkan backend (GGML_VULKAN) and RPC enabled.
# This is the vendor-neutral GPU Worker: one image carries the Mesa Vulkan
# ICDs for AMD RADV (including RDNA4/gfx1200, e.g. RX 9060 XT), Intel ANV
# (including Xe2/Battlemage and integrated GPUs), Nouveau and the llvmpipe
# software driver, so the same public image runs on both AMD and Intel
# nodes. The image ships no NVIDIA ICD or driver userspace, but it installs
# libxext6 so the NVIDIA container runtime-injected proprietary ICD
# (/etc/vulkan/icd.d/nvidia_icd.json -> libGLX_nvidia.so.0) can resolve its
# libXext.so.6 NEEDED entry; without that package the Vulkan loader rejects
# the ICD and falls back to llvmpipe. Production NVIDIA nodes remain
# preferred on the native inference-rpc-cuda image. The CPU llama-server
# predictor connects to this server over --rpc. The image is linux/amd64-only
# by design (the target GPU nodes are x86_64 and there is no arm64 CI
# coverage); it is
# published as a single-arch exception in the same class as the CUDA, HIP
# and SYCL RPC Workers (treaty §19.2.1).
#
# The build stage stays on Ubuntu 24.04, the proven compiler/userspace
# combination for this exact pinned commit (the CUDA/HIP/SYCL RPC images
# build on the same base), with the Vulkan loader headers from
# libvulkan-dev. The runtime stage uses the newest public Ubuntu LTS,
# 26.04, because its Mesa 26.2 userspace is the first simple public base
# that ships RADV gfx1200 and Intel Xe2 support without an out-of-tree PPA
# or source-built Mesa. Binaries built against the older glibc/stdlib in
# the build stage are forward-compatible with the newer runtime base.
#
# The pinned llama.cpp build compiles its own pinned shaderc/glslang/
# SPIRV-Tools/SPIRV-Headers sources (see
# ggml/src/ggml-vulkan/cmake/shaderc/sources.json, each URL carries a
# SHA256) during the build; no regional mirror or proxy is hardcoded and
# all sources are fetched from public https://github.com / codeload
# endpoints. The host still supplies the kernel GPU driver and /dev/dri;
# this image supplies the Vulkan loader, Mesa ICDs and llama.cpp binaries.
ARG BUILD_BASE_IMAGE=ubuntu:24.04
ARG UBUNTU_BASE_IMAGE=ubuntu:26.04
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1

FROM ${BUILD_BASE_IMAGE} AS build

ARG LLAMA_CPP_COMMIT

ENV DEBIAN_FRONTEND=noninteractive
# libvulkan-dev provides the Vulkan headers and the loader linker symlink
# required by find_package(Vulkan). python3 is required by the in-tree
# shaderc/glslang/SPIRV-Tools external build. No GPU or Vulkan ICD is
# needed at compile time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl \
        cmake ninja-build pkg-config g++ make python3 \
        libvulkan-dev \
    && rm -rf /var/lib/apt/lists/*

# Build ggml-rpc-server (plus llama-cli/llama-server for smoke tests) from
# the pinned commit. GGML_NATIVE=OFF keeps the CPU fallback code portable
# instead of tuning for the build runner. GGML_VULKAN=ON builds the Vulkan
# backend; GGML_RPC=ON builds tools/rpc/ggml-rpc-server. Tests and examples
# are disabled to minimize build time. The retry loop mirrors the HIP RPC
# Dockerfile because GitHub source-archive downloads occasionally reset.
RUN for attempt in 1 2 3 4 5; do \
        curl --http1.1 -fSL --retry 3 \
            "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
            -o /tmp/llama.tar.gz && break; \
        echo "tarball download attempt $attempt failed, retrying..."; sleep 5; \
    done \
    && test -s /tmp/llama.tar.gz \
    && mkdir -p /tmp/llama-src && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /tmp/llama-src \
    && cmake -S /tmp/llama-src -B /tmp/llama-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_VULKAN=ON -DGGML_RPC=ON -DGGML_NATIVE=OFF \
        -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    && cmake --build /tmp/llama-build \
        --target ggml-rpc-server llama-cli llama-server -j "$(nproc)" \
    && mkdir -p /opt/rpc \
    && cp -a /tmp/llama-build/bin/* /opt/rpc/ \
    && test -x /opt/rpc/ggml-rpc-server && test -x /opt/rpc/llama-cli

# Collect the upstream llama.cpp/ggml license texts into the shipped tree so
# the GHCR image satisfies the MIT/Apache-2.0 redistribution conditions. The
# runtime stage copies the whole /opt/rpc directory, so these texts land at
# /opt/rpc/licenses without a second download; the NereidAI image license is
# declared by the SPDX LABEL below.
RUN mkdir -p /opt/rpc/licenses \
    && cp -a /tmp/llama-src/LICENSE /opt/rpc/licenses/LICENSE-llama.cpp \
    && if [ -d /tmp/llama-src/licenses ]; then \
           cp -a /tmp/llama-src/licenses/. /opt/rpc/licenses/; \
       fi

FROM ${UBUNTU_BASE_IMAGE} AS runtime

ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1

LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='inference-rpc-vulkan' \
      org.opencontainers.image.description='Vulkan ggml-rpc-server Worker for NereidForge (AMD RADV + Intel ANV + llvmpipe; loads the runtime-injected NVIDIA proprietary ICD after the libxext6/libegl1 dependency fixes).' \
      org.opencontainers.image.vendor='NereidAI' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.upstream-name='ggml-org/llama.cpp' \
      org.opencontainers.image.upstream-revision="${LLAMA_CPP_COMMIT}"

# Vulkan loader plus the full Mesa Vulkan ICD set: mesa-vulkan-drivers on
# Ubuntu 26.04 installs radeon_icd.json (RADV, AMD), intel_icd.json (ANV,
# Intel Xe2/Battlemage and newer iGPUs), intel_hasvk_icd.json (older Intel),
# nouveau_icd.json (NVIDIA open driver) and lvp_icd.json (llvmpipe CPU
# software rasterizer). vulkan-tools provides vulkaninfo for the build-time
# and operator smoke checks; llvmpipe lets that check pass on GPU-free CI
# runners. libgomp1 supplies the OpenMP runtime used by the ggml CPU backend.
# The host kernel driver (amdgpu/i915/xe) and /dev/dri device nodes are not
# shipped in the image and must be provided at run time.
#
# libxext6 and libegl1 are NOT needed by the Mesa ICDs themselves; they exist
# for the proprietary NVIDIA Vulkan/GLX ICD that the NVIDIA container runtime
# injects at run time. /etc/vulkan/icd.d/nvidia_icd.json points at
# libGLX_nvidia.so.0, whose ELF NEEDED list contains libXext.so.6. After that
# dlopen dependency is satisfied, the NVIDIA ICD bootstrap can still fail with
# "Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr'" when the
# GLVND/EGL runtime closure is incomplete; libegl1 supplies the vendor-neutral
# EGL/GLVND entry points used during ICD initialization. The exact two-package
# requirement (libxext6 + libegl1) is documented by NVIDIA container toolkit
# issue #1472 and was reproduced on this cluster's RTX 3060 / driver 620.73.04.
# No NVIDIA apt repository, driver package or ICD JSON is baked into the
# image; the host driver and the nvidia runtime class inject those at run
# time, so this stays a vendor-neutral image.
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 \
        libvulkan1 vulkan-tools mesa-vulkan-drivers \
        libxext6 libegl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/rpc/ /opt/rpc/

# Built ggml/llama.cpp shared objects (when the link is not fully static)
# live next to the binaries in /opt/rpc, outside the loader's default search
# path. Export LD_LIBRARY_PATH so the default CMD and every exec'd smoke
# binary resolve the same libraries the build gate checks.
ENV LD_LIBRARY_PATH=/opt/rpc

# Build-time linkage and no-GPU smoke gate. First fail if any binary has an
# unresolved NEEDED library. Every image-owned Vulkan loader and Mesa ICD
# dependency is installed in this runtime stage, so no image-binary
# host-driver exception list is needed. The runtime-injected NVIDIA ICD is
# not present at build time and cannot be fully initialized here; its known
# image-side closure gaps (libXext.so.6 and the GLVND/EGL bootstrap stack)
# are covered by the libxext6/libegl1 installs above and verified on the GPU
# node after injection. `ggml-rpc-server
# --help` exits during argument parsing after backend registration, so it
# works without a GPU. Finally
# `vulkaninfo --summary` enumerates at least the llvmpipe ICD on a GPU-free
# builder and prints the selected devices into the build log; it must exit
# zero. Real AMD/Intel device enumeration is validated at run time with
# /dev/dri mounted.
RUN set -eu; \
    chmod +x /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server; \
    ldd /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server \
        > /tmp/rpc-ldd.txt 2>&1 || true; \
    if grep -q 'not found' /tmp/rpc-ldd.txt; then \
        echo "Unresolved shared libraries under /opt/rpc:" >&2; \
        grep 'not found' /tmp/rpc-ldd.txt >&2; \
        rm -f /tmp/rpc-ldd.txt; \
        exit 1; \
    fi; \
    rm -f /tmp/rpc-ldd.txt; \
    /opt/rpc/ggml-rpc-server --help >/dev/null; \
    vulkaninfo --summary

WORKDIR /opt/rpc
# Default endpoint matches the CUDA/HIP/SYCL RPC Worker images: listen on
# all interfaces, port 50052, with the local model/context cache (-c).
CMD ["/opt/rpc/ggml-rpc-server", "-H", "0.0.0.0", "-p", "50052", "-c"]
