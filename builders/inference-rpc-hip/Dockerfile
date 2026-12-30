# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NereidForge HIP RPC Worker — ggml-rpc-server built from a pinned llama.cpp
# commit with the HIP backend (GGML_HIP) and RPC enabled. This is the
# AMD counterpart of the CUDA Worker: the CPU llama-server predictor
# connects to this server over --rpc. The image is amd64-only by design
# (AMD silicon only); it is published as a single-arch exception, the same
# class as the ROCm trainer images (treaty §19.2.1). The build pins the
# llama.cpp commit whose build number matches the existing Vulkan RPC
# artifact (b13409), so HIP and Vulkan Workers run the same inference
# code. The default target architecture is gfx1200 (RDNA4, e.g. RX 9060
# XT); override HIP_ARCHITECTURES for other AMD cards. HIP runtime
# libraries (hipBLAS, rocBLAS) and the rocBLAS Tensile kernel/dispatch data
# tree are copied into the image; the amdgpu driver is intentionally left to
# the host, matching the existing host-root Worker deployments.
ARG UBUNTU_BASE_IMAGE=ubuntu:24.04
ARG LLAMA_CPP_COMMIT=e2dd959dea2a65f86019e6e99ad0c593d58eded1
ARG HIP_ARCHITECTURES=gfx1200

FROM ${UBUNTU_BASE_IMAGE} AS build

ARG LLAMA_CPP_COMMIT
ARG HIP_ARCHITECTURES

# ROCm 7.2 apt repository (repo.radeon.com) provides hip-runtime-amd
# (runtime libraries), hip-dev (headers), hipcc (pinned to the ROCm 7.2
# build; unpinned, the hipcc dependency resolves to Ubuntu's HIP 5.7 and
# the -7.2.0 suffixed packages conflict with the unversioned rocm-core),
# rocm-device-libs (device bitcode), hipBLAS,
# and rocBLAS.
# The GPG key is fetched from the official ROCm
# key URL; the repo path is pinned to 7.2 for reproducibility.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg \
    && curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
        | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2 noble main" \
        > /etc/apt/sources.list.d/rocm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        cmake ninja-build git pkg-config g++ gcc \
        hip-runtime-amd hip-dev \
        hipcc=1.1.1.70200-43~24.04 rocm-device-libs=1.0.0.70200-43~24.04 \
        hipblas-dev hipblas-common-dev rocblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Build ggml-rpc-server (plus llama-cli/llama-server for smoke tests) from
# the pinned commit. find_package(hip) resolves against hip-dev under
# /opt/rocm; HIP_ARCHITECTURES pins the generated code to the target GPU
# family. ROCm/HIP paths are pinned explicitly: without them CMake infers
# the ROCm root from the /usr/bin/hipcc wrapper and fails to find the
# hip-lang CMake package under /opt/rocm.
RUN for attempt in 1 2 3 4 5; do \
        curl --http1.1 -fSL --retry 3 \
            "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
            -o /tmp/llama.tar.gz && break; \
echo "tarball download attempt $attempt failed, retrying..."; sleep 5; \
    done \
    && test -s /tmp/llama.tar.gz \
    && mkdir -p /tmp/llama-src && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /tmp/llama-src \
    && PATH=/opt/rocm/bin:$PATH ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm cmake -S /tmp/llama-src -B /tmp/llama-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_HIP_FLAGS="--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/lib/llvm/lib/clang/22/lib/amdgcn/bitcode" \
        -DGGML_HIP=ON -DGGML_RPC=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF \
        -DCMAKE_HIP_ARCHITECTURES=${HIP_ARCHITECTURES} \
        -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    && cmake --build /tmp/llama-build \
        --target ggml-rpc-server llama-cli llama-server -j "$(nproc)" \
    && mkdir -p /opt/rpc \
    && cp -a /tmp/llama-build/bin/* /opt/rpc/ \
    && cp -a /opt/rocm/lib/libhipblas* /opt/rocm/lib/librocblas* /opt/rpc/ \
    && cp -a /opt/rocm/lib/libamdhip64.so* /opt/rpc/ \
    && cp -a /opt/rocm/lib/librocsolver.so* /opt/rpc/ \
    && cp -a /opt/rocm/lib/librocprofiler-register.so* /opt/rocm/lib/libhsa-runtime64.so* /opt/rpc/ \
    && cp -a /opt/rocm/lib/libroctx64.so* /opt/rpc/ \
    && for pass in 1 2 3; do \
        for lib in $(LD_LIBRARY_PATH=/opt/rpc ldd /opt/rpc/ggml-rpc-server 2>/dev/null | awk '/not found/ {print $1}'); do \
            found=$(find /opt/rocm/lib /usr/lib/x86_64-linux-gnu -maxdepth 1 -name "${lib}*" 2>/dev/null | head -1); \
            [ -n "$found" ] && cp -aL "$found" "/opt/rpc/$(basename "$(readlink -f "$found")")" && ln -sf "$(basename "$(readlink -f "$found")")" "/opt/rpc/$lib"; \
        done; \
    done; true

# rocBLAS resolves its Tensile kernel/dispatch data relative to the bundled
# librocblas.so location, so with the shared objects in /opt/rpc it searches
# /opt/rpc/rocblas/library. The 2026-12-30 gfx1200 crash logged
# "Cannot read /opt/rpc/rocblas/library/TensileLibrary.dat" and the Worker
# segfaulted on the first GPU GEMM because this data tree was missing from the
# image (the temporary site workaround mounted a PVC copy and pointed
# ROCBLAS_TENSILE_LIBPATH at it). Copy the complete arch-tagged Tensile tree
# so no site PVC path is required. The image targets only the
# HIP_ARCHITECTURES family, but the upstream tree is split into small lazy
# descriptors and per-arch code objects; the validated gfx1200 tree is about
# 644 MiB. Fail the build when the pinned family's lazy descriptor or code
# object is absent, catching a ROCm package layout regression here instead of
# as a runtime crash. An optional xnack suffix (gfx90a:xnack+) is stripped
# before forming the file names.
RUN cp -a /opt/rocm/lib/rocblas /opt/rpc/rocblas \
    && for arch_token in $(echo "${HIP_ARCHITECTURES}" | tr ';' ' '); do \
           arch="${arch_token%%:*}"; \
           test -s "/opt/rpc/rocblas/library/TensileLibrary_lazy_${arch}.dat"; \
           find /opt/rpc/rocblas/library -maxdepth 1 \
               -name "Kernels.so-*${arch}*.hsaco" | grep -q .; \
       done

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
      org.opencontainers.image.title='inference-rpc-hip' \
      org.opencontainers.image.description='HIP ggml-rpc-server Worker for NereidForge.' \
      org.opencontainers.image.vendor='NereidAI' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.upstream-name='ggml-org/llama.cpp' \
      org.opencontainers.image.upstream-revision="${LLAMA_CPP_COMMIT}"

COPY --from=build /opt/rpc/ /opt/rpc/

# The ROCm runtime and the bundled ggml libraries live next to the binaries,
# not in the loader's default search path. Export LD_LIBRARY_PATH so the
# image's default CMD and any exec'd binary resolve libamdhip64,
# libamd_comgr and the copied ggml/ROCm .so files; the build-time smoke test
# below then exercises the exact runtime environment the container starts
# with instead of relying on a one-off command prefix.
ENV LD_LIBRARY_PATH=/opt/rpc

# Pin rocBLAS Tensile data lookup to the tree copied into the image. rocBLAS
# derives /opt/rpc/rocblas/library next to the bundled librocblas.so anyway,
# but exporting the path makes the contract explicit and independent of the
# working directory. ROCm 7.2 ships no separate rocblaslt data tree here:
# rocBLASLt logs a nonfatal "Cannot read TensileLibrary_lazy_<arch>.dat" and
# hipBLASLt falls back to rocBLAS Tensile, which is the validated gfx1200
# path (AMD Qwen3-8B RPC runs on 2026-12-29/30). Do not set
# ROCBLAS_VERBOSE_TENSILE_ERROR in the image; that flag is diagnostic only.
ENV ROCBLAS_TENSILE_LIBPATH=/opt/rpc/rocblas/library

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libelf1 libdrm2 libdrm-amdgpu1 libnuma1 \
    && rm -rf /var/lib/apt/lists/* \
    && chmod +x /opt/rpc/ggml-rpc-server /opt/rpc/llama-cli /opt/rpc/llama-server \
    && /opt/rpc/ggml-rpc-server --help >/dev/null

WORKDIR /opt/rpc
CMD ["/opt/rpc/ggml-rpc-server", "-H", "0.0.0.0", "-p", "50052", "-c"]
