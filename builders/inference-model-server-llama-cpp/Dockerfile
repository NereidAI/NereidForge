# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NereidForge llama.cpp main predictor — CPU server with GGML RPC support.
#
# The NF deployment supplies model download and the complete llama-server
# command through /bin/sh. RPC workers are EXTERNAL, user-supplied endpoints:
# this image contains no worker entrypoint and creates no Kubernetes objects.
# There is deliberately no ENTRYPOINT/CMD so the predictor command can use the
# required `python3 - <<'PY'` SigV4 downloader followed by /app/llama-server.
#
# The source is pinned to the v1.2.0 release commit. LLAMA_CPP_REPOSITORY and
# LLAMA_CPP_COMMIT are overridable for an approved source mirror or security
# fix; their defaults name only the public upstream repository.
ARG BASE_IMAGE=python:3.14-slim

FROM ${BASE_IMAGE} AS build

ARG APT_MIRROR=""
RUN if [ -n "$APT_MIRROR" ] && [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s@//deb.debian.org@//$APT_MIRROR@g; s@//security.debian.org@//$APT_MIRROR@g" \
            /etc/apt/sources.list.d/debian.sources; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl ninja-build \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_CPP_VERSION=v1.2.0
ARG LLAMA_CPP_COMMIT=7b923e60af99239b876f33c192b736623ab573cf
ARG LLAMA_CPP_REPOSITORY=https://github.com/ggml-org/llama.cpp
ARG LLAMA_CPP_SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0

# Download the immutable commit archive instead of cloning a floating branch,
# then verify its digest before extracting or compiling it. Preserve the root
# and bundled third-party license texts for the binary distribution.
RUN curl -fSL --retry 3 \
        "${LLAMA_CPP_REPOSITORY}/archive/${LLAMA_CPP_COMMIT}.tar.gz" \
        -o /tmp/llama-cpp.tar.gz \
    && echo "${LLAMA_CPP_SHA256}  /tmp/llama-cpp.tar.gz" | sha256sum -c - \
    && mkdir -p /tmp/llama-cpp-src /opt/llama-cpp-licenses \
    && tar -xzf /tmp/llama-cpp.tar.gz --strip-components=1 -C /tmp/llama-cpp-src \
    && cd /tmp/llama-cpp-src \
    && find . -type f \( -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'NOTICE*' \) \
           -exec cp --parents {} /opt/llama-cpp-licenses/ \; \
    && rm -f /tmp/llama-cpp.tar.gz

# Build only the server executable target. Tests, examples, the unified app,
# and the embedded chat UI are unnecessary for the OpenAI-compatible API.
# Turning off both UI provisioning paths prevents a build-time Hugging Face
# asset download. OpenSSL is likewise unnecessary because NF performs S3
# downloads with Python and serves the cluster-internal HTTP endpoint itself.
# BUILD_SHARED_LIBS=ON places llama/ggml/Common shared objects in build/bin;
# the runtime stage copies that complete library set and points to /app/lib.
RUN cmake -S /tmp/llama-cpp-src -B /tmp/llama-cpp-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_IS_DEV=OFF \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_RPC=ON \
        -DGGML_BUILD_TESTS=OFF \
        -DGGML_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_COMMIT="${LLAMA_CPP_COMMIT}" \
    && cmake --build /tmp/llama-cpp-build --target llama-server -j 2

FROM ${BASE_IMAGE} AS runtime

ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
ARG LLAMA_CPP_VERSION=v1.2.0
ARG LLAMA_CPP_COMMIT=7b923e60af99239b876f33c192b736623ab573cf

LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='inference-model-server-llama-cpp' \
      org.opencontainers.image.description='CPU llama.cpp main server with external GGML RPC workers for NereidForge.' \
      org.opencontainers.image.vendor='NereidAI' \
      org.opencontainers.image.licenses='Apache-2.0' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.url='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.documentation='https://github.com/NereidAI/NereidForge#readme' \
      org.opencontainers.image.authors='NereidAI (https://github.com/NereidAI)' \
      org.opencontainers.image.upstream-name='ggml-org/llama.cpp' \
      org.opencontainers.image.upstream-version="${LLAMA_CPP_VERSION}" \
      org.opencontainers.image.upstream-revision="${LLAMA_CPP_COMMIT}"

ARG APT_MIRROR=""
RUN if [ -n "$APT_MIRROR" ] && [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i "s@//deb.debian.org@//$APT_MIRROR@g; s@//security.debian.org@//$APT_MIRROR@g" \
            /etc/apt/sources.list.d/debian.sources; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY LICENSE NOTICE /licenses/
COPY --from=build /opt/llama-cpp-licenses/ /licenses/upstream/
COPY --from=build /tmp/llama-cpp-build/bin/llama-server /app/llama-server
COPY --from=build /tmp/llama-cpp-build/bin/lib*.so* /app/lib/

ENV LD_LIBRARY_PATH=/app/lib \
    PYTHONUNBUFFERED=1

# Fail the image build if the server cannot resolve its copied libraries, and
# prove the predictor's /bin/sh plus stdlib Python downloader prerequisites.
RUN chmod 0755 /app/llama-server \
    && /app/llama-server --version >/dev/null \
    && python3 -c 'import datetime, hashlib, hmac, json, os, pathlib, shutil, urllib.request' \
    && test -x /bin/sh

WORKDIR /app
