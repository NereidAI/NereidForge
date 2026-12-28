# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

# AMD ROCm variant of the LLM/VLM trainer (separate per-vendor image, ADR-012).
#
# Targets RDNA consumer GPUs officially supported by ROCm (RX 7900 gfx1100,
# 7800 XT gfx1101, 7600 gfx1102; RX 9000 gfx1200/1201). ROCm PyTorch exposes
# the CUDA API through HIP, so torch.cuda.* and LLaMA-Factory run unchanged
# (NCCL calls become RCCL).
#
# The ROCm userspace base cannot come from a pip index (ROCm system libs); on
# an air-gapped site the node containerd mirror resolves the upstream ref, or
# the operator can pre-stage it under a site registry and override BASE_IMAGE
# at build time (root treaty section 18; no internal host is committed here):
#   docker pull rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0
#   docker tag  rocm/pytorch:rocm7.2.4_..._2.10.0 <registry>/rocm/pytorch:rocm7.2
#   docker push <registry>/rocm/pytorch:rocm7.2
# That base ships torch 2.10.0 + ROCm 7.2.4 (py3.12, ubuntu24.04). ROCm 7.2 is
# the first production release with RDNA4/gfx1200 userspace (RX 9060 XT);
# ROCm 6.3 shipped no gfx1200 libraries and every HIP workload failed at
# runtime (pit 329). LLaMA-Factory 0.9.5 requires torch>=2.4 with no upper
# bound, so the base torch satisfies it and is NOT reinstalled here (a
# generic-index wheel would swap the HIP build for a CPU/CUDA one). All other
# pip packages use the injected pip index (empty = default PyPI).
# Deliberately NOT upgraded to torch 2.14.1: upstream publishes no
# rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.14.1 base tag (the 2.14.1
# +rocm7.2 wheel exists on the wheel index, but the base image does not),
# and the vision trainer's wheel-only reinstall pattern is not applied here
# because LLaMA-Factory 0.9.5 also pins torchaudio/torchdata/torchvision
# ranges whose +rocm7.2 resolution is unverified. Revisit when an upstream
# 2.14.1 ROCm base tag appears; until then 2.10.0 is the verified pin.
# HSA_OVERRIDE_GFX_VERSION is only needed for cards without prebuilt gfx
# kernels; gfx1200 is native in 7.2, so no override is required for RDNA4.
# The full upstream tag is the only public default (no short rocm7.2 tag
# exists upstream); site builds may override BASE_IMAGE with a staged copy.
ARG BASE_IMAGE=rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0
FROM ${BASE_IMAGE}
ARG VERSION=0.0.0-dev
ARG GIT_SHA=unknown
ARG BUILD_DATE=""
LABEL license='SPDX-License-Identifier: Apache-2.0' \
      copyright='Copyright (c) 2026: NereidAI' \
      org.opencontainers.image.title='trainer-llm-rocm' \
      org.opencontainers.image.description='AMD ROCm LLM and VLM fine-tuning trainer for NereidForge.' \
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
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
# Fail the build if the base ever loses RDNA4 coverage. This scans the fat
# binary instead of calling the get_arch_list() API: on the AMD base image's
# torch build that API returns [] when no GPU device is present, while
# libtorch_hip.so always embeds the compiled gfx code-object identifiers as
# static strings, so the check stays GPU-free in CI (pit 329).
RUN python -c "import torch; \
        assert '+rocm7.2' in torch.__version__, torch.__version__; \
        print('ROCm base torch:', torch.__version__, 'hip', torch.version.hip)" \
    && LIB="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_hip.so"))')" \
    && grep -a -oE 'gfx[0-9]{3,4}' "$LIB" | sort -u > /tmp/rocm-arches \
    && { echo 'ROCm fat-binary arches:'; tr '\n' ' ' < /tmp/rocm-arches; echo; } \
    && grep -qx 'gfx1200' /tmp/rocm-arches
COPY sdk /opt/nf-trainer-sdk
RUN pip install --no-cache-dir "llamafactory[torch,metrics]==0.9.5" \
    && pip install --no-cache-dir \
        "boto3>=1.34" "pyyaml>=6.0" "sentencepiece" "tiktoken" "protobuf" \
        /opt/nf-trainer-sdk && rm -rf /opt/nf-trainer-sdk
COPY trainer-llm-rocm/llm_train.py /app/llm_train.py
WORKDIR /app
ENTRYPOINT ["python", "/app/llm_train.py"]
