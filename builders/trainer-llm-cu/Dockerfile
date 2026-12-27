# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# NVIDIA CUDA variant of the LLM/VLM trainer (separate per-vendor image).
# The official PyTorch CUDA 13.0 image supplies torch 2.14.1 with Blackwell
# sm_120 cubins (ADR-023), matching the vision trainer-torch CUDA line;
# LLaMA-Factory itself is pip-installed here, mirroring the ROCm builder
# pattern. This layer adds SeaweedFS S3 glue, the pinned LLaMA-Factory
# release and the NereidForge entrypoint. Do not merge vendors into one
# image; each accelerator keeps its own builder/tag (ADR-012).
# Host requirement: NVIDIA driver >= 580 (R580 is the CUDA 13.0 minimum;
# the >= 575 floor belongs to the Paddle image's bundled CUDA 12.9 wheels).
ARG BASE_IMAGE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel
FROM ${BASE_IMAGE}
ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='trainer-llm-cu' \
      org.opencontainers.image.description='NVIDIA CUDA LLM and VLM fine-tuning trainer for NereidForge.' \
      org.opencontainers.image.vendor='NereidAI' \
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
# Injected at build time for regional networks; empty uses pip's default index.
ENV PIP_INDEX_URL=${PIP_INDEX_URL} PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
# LLaMA-Factory 0.9.5 (torch>=2.4, transformers>=4.55). The base already
# satisfies torch 2.14.1+cu130 on Ubuntu 24.04 / Python 3.12, so pip must
# not swap the CUDA torch build. PEP 668: the base ships the
# EXTERNALLY-MANAGED marker, so every pip install passes
# --break-system-packages (the system Python is the application environment).
# Check compiled CUDA_ARCH_FLAGS directly: the public get_arch_list()
# returns [] on a CI builder without a GPU even when sm_120 cubins are present.
COPY sdk /opt/nf-trainer-sdk
RUN pip install --break-system-packages --no-cache-dir "llamafactory[torch,metrics]==0.9.5" \
        "boto3>=1.34" "pyyaml>=6.0" /opt/nf-trainer-sdk \
    && rm -rf /opt/nf-trainer-sdk \
    && python -c "import torch, sys; assert sys.version_info[:2] == (3, 12), sys.version; \
assert torch.__version__.startswith('2.14.1'), torch.__version__; \
arches=torch._C._cuda_getArchFlags().split(); print('arch list:', arches); \
assert any('sm_120' in a for a in arches), 'Blackwell sm_120 cubin missing from the torch build'" \
    && python -c "from importlib.metadata import version; print('llamafactory', version('llamafactory')); assert version('llamafactory').startswith('0.9.5')"
COPY trainer-llm-cu/llm_train.py /app/llm_train.py
WORKDIR /app
ENTRYPOINT ["python", "/app/llm_train.py"]
