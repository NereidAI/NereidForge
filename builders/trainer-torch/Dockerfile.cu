# Copyright (C) 2026 YIQISOFT
# SPDX-License-Identifier: Apache-2.0

# NereidForge vision trainer — NVIDIA CUDA (per-vendor image, ADR-012/014;
# Blackwell sm_120 baseline per ADR-023).
#
# Base: the official PyTorch devel image carrying torch 2.14.1 + CUDA 13.0 on
# Ubuntu 24.04 / Python 3.12. Its prebuilt cubins cover sm_120 (RTX 50-series
# Blackwell such as the RTX 5060 Ti) while retaining the earlier Ampere/Ada
# targets, so those cards keep working from the same image; the build-time
# assertion below prints the authoritative arch list on every CI run.
# The previous 2.8.0-cuda12.8 base stopped the uniform torch line at 2.8;
# 2.14.1 is the shared trainer-torch pin across cpu/cu/rocm/xpu (the rocm7.2
# wheel index caps there). torch/torchvision come FROM the base on purpose —
# reinstalling would let pip swap in a CPU build. Host requirement: NVIDIA
# driver >= R580 (CUDA 13.0 minimum); the lab cluster has no NVIDIA node, so
# the build-time sm_120 assertion below is the automatic coverage gate.
ARG BASE_IMAGE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel
FROM ${BASE_IMAGE}
ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: YIQISOFT' \
      org.opencontainers.image.title='trainer-torch-cu' \
      org.opencontainers.image.description='NVIDIA CUDA PyTorch vision training and model export for NereidForge.' \
      org.opencontainers.image.vendor='YIQISOFT' \
      org.opencontainers.image.licenses='Apache-2.0' \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.source='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.url='https://github.com/NereidAI/NereidForge' \
      org.opencontainers.image.documentation='https://github.com/NereidAI/NereidForge#readme' \
      org.opencontainers.image.authors='NereidAI (https://github.com/NereidAI)'
COPY LICENSE NOTICE /licenses/

ARG PIP_INDEX_URL=""
ARG PIP_TRUSTED_HOST=""
ARG APT_MIRROR=""
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
ENV PYTHONUNBUFFERED=1

RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s@//.*archive.ubuntu.com@//$APT_MIRROR@g; s@//security.ubuntu.com@//$APT_MIRROR@g" \
            /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null || true; \
    fi && \
    apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# torch.cuda.get_arch_list() returns [] without a GPU on recent torch builds.
# Query the compiled CUDA_ARCH_FLAGS directly so this build-time assertion
# works on a GPU-free CI runner; the torch/torchvision pair must be the uniform
# 2.14.1 / 0.29.1 line carried by the base.
# PEP 668: the CUDA 13 base is Ubuntu 24.04 / Python 3.12 and ships the
# EXTERNALLY-MANAGED marker, so system pip refuses plain installs. This is a
# single-purpose training container whose system Python IS the application
# environment (the base itself installs torch system-wide), so every pip
# install passes --break-system-packages rather than adding a venv layer that
# would have to re-expose the base's CUDA-enabled torch.
RUN python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'tv', torchvision.__version__); \
    assert torch.__version__.startswith('2.14.1'), torch.__version__; \
    assert torchvision.__version__.startswith('0.29.1'), torchvision.__version__; \
    arches=torch._C._cuda_getArchFlags().split(); print('arch list:', arches); \
    assert any('sm_120' in a for a in arches), 'Blackwell sm_120 cubin missing from the torch build'" \
    && pip install --break-system-packages --no-cache-dir --timeout 120 --retries 10 \
        "timm>=1.0" "segmentation-models-pytorch>=0.3" \
        "numpy<2.3" "pillow>=10.0" "pyyaml>=6.0" "boto3>=1.34" \
        "onnx>=1.14,<2" "onnxruntime>=1.17"

ENV NF_DEVICE=cuda
# The SDK is the only shared contract (ADR-016); the build context is
# builders so the package and the trainer sources ship together.
COPY sdk /opt/nf-trainer-sdk
RUN pip install --break-system-packages --no-cache-dir /opt/nf-trainer-sdk && rm -rf /opt/nf-trainer-sdk
COPY trainer-torch/common.py trainer-torch/dataset.py trainer-torch/models.py \
     trainer-torch/metrics.py trainer-torch/train.py trainer-torch/evaluate.py \
     trainer-torch/export.py trainer-torch/catalog.py trainer-torch/nf_profile.py \
     trainer-torch/trainer-profile.json /app/
WORKDIR /app

ENTRYPOINT ["sh", "-c", "case \"${SCRIPT:-train}\" in evaluate) exec python /app/evaluate.py;; export) exec python /app/export.py;; catalog) exec python /app/catalog.py;; profile) exec python /app/nf_profile.py;; *) exec python /app/train.py;; esac"]
