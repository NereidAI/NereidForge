<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# inference-rpc-vulkan

Vendor-neutral Vulkan `ggml-rpc-server` Worker for NereidForge, built from
the pinned llama.cpp commit `e2dd959d` (b13409) with `GGML_VULKAN=ON`,
`GGML_RPC=ON`, and `GGML_NATIVE=OFF`. The CPU `llama-server` predictor
connects to this Worker over `--rpc`; the Worker drives the GPU through the
Vulkan API.

This image replaces the legacy hand-applied launcher on the `amd-9060xt`
node, which copied `/artifacts/llama-rpc-b13409` from the RWX NFS PVC
`llm-large-models` into `/var/lib/llm-rpc` and then `chroot` + `nsenter`
ran the host binary against host Vulkan ICDs. A fresh cluster has neither
that artifact, the PVC, nor the host files, so the Worker now ships as a
normal public OCI image, exactly like `inference-rpc-cuda`,
`inference-rpc-hip`, and `inference-rpc-sycl`.

## What is inside

- `/opt/rpc/ggml-rpc-server`, plus `llama-cli` and `llama-server` for
  smoke tests, all from the same pinned commit as the other RPC Workers
  (b13409).
- The Ubuntu 26.04 Mesa Vulkan userspace: `mesa-vulkan-drivers` provides
  RADV (`radeon_icd.json`, AMD, including RDNA4/gfx1200 such as the RX
  9060 XT), ANV (`intel_icd.json`, Intel integrated and discrete GPUs
  including Xe2/Battlemage), the legacy Intel Haswell-to-Xe driver
  (`intel_hasvk_icd.json`), Nouveau, and the llvmpipe (`lvp_icd.json`)
  software driver. `vulkan-tools` provides `vulkaninfo`.
- The Vulkan loader (`libvulkan1`) and the OpenMP runtime (`libgomp1`).

The image does **not** ship a kernel GPU driver: the host must provide
`amdgpu` (AMD) or `i915`/`xe` (Intel) new enough for the installed Mesa
generation, plus the `/dev/dri` render nodes. NVIDIA proprietary Vulkan is
out of scope; NVIDIA nodes use `inference-rpc-cuda`.

## Base-image decision

The build stage uses `ubuntu:24.04`, matching the proven compiler
environment of the CUDA/HIP/SYCL RPC images for this exact pinned
llama.cpp commit, with `libvulkan-dev` for the Vulkan headers/loader.

The runtime stage uses `ubuntu:26.04` because its Mesa 26.2 packages
provide RADV gfx1200 and Intel Xe2/Battlemage support directly from the
public distribution, with no PPA, source-built Mesa, or host-mounted ICD
directory. Binaries compiled on the older build base are forward
compatible with the newer runtime base. Override `BUILD_BASE_IMAGE` or
`UBUNTU_BASE_IMAGE` at build time if a site needs a different base; no
regional mirror or proxy is baked into the Dockerfile.

The image is published `linux/amd64` only: the target GPU nodes are
x86_64, the single-arch exception is the same class as the other RPC
Workers and vendor trainers (treaty §19.2.1), and there is no arm64 GPU
CI coverage.

## Build

```sh
docker build -t ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev \
    -f builders/inference-rpc-vulkan/Dockerfile \
    builders/inference-rpc-vulkan
```

The pinned llama.cpp Vulkan build compiles its own pinned, checksummed
shaderc/glslang/SPIRV-Tools sources during the build; the first build is
therefore slower than the CPU image but needs no host GPU.

## Validate without a GPU

The image build already runs an `ldd` gate, `ggml-rpc-server --help`, and
`vulkaninfo --summary`; the latter enumerates llvmpipe on a GPU-free
builder. Note that ggml's Vulkan backend does **not** expose llvmpipe as a
compute device, so on a GPU-free host `ggml-rpc-server` logs
`ggml_vulkan: No devices found.` and `llama-cli --list-devices` prints
`(none)` even though `vulkaninfo` succeeds; the `--help` gate still exits
zero. Real Vulkan compute devices appear only with `/dev/dri` mounted. To
run the same checks manually:

```sh
docker run --rm --entrypoint vulkaninfo \
    ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev --summary
docker run --rm --entrypoint /opt/rpc/ggml-rpc-server \
    ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev --help
```

## Validate on a GPU node

```sh
# Enumerate the Vulkan devices visible through /dev/dri.
docker run --rm --device /dev/dri:/dev/dri \
    --entrypoint vulkaninfo \
    ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev --summary

# List llama.cpp backends/devices (expect a Vulkan0 entry).
docker run --rm --device /dev/dri:/dev/dri \
    --entrypoint /opt/rpc/llama-cli \
    ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev --list-devices

# Run the Worker exactly as the container CMD does.
docker run --rm --device /dev/dri:/dev/dri \
    -p 50052:50052 \
    ghcr.io/nereidai/inference-rpc-vulkan:0.0.0-dev
```

If the host only exposes the render node and the loader does not find the
expected ICD, select it explicitly, for example
`-e VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` (AMD) or
`.../intel_icd.json` (Intel).

## Kubernetes runtime requirements

- Mount `/dev/dri` into the container (both `card*` and `renderD*` nodes
  are usually required; the standard device-plugin/`--device` equivalent
  is the `/dev/dri` host path).
- The container user must be able to open the render node. The `video`
  and `render` group IDs are host-distribution specific (common values
  are 44 for `video` and 109/992/107 for `render`); set
  `securityContext.supplementalGroups` (or use the cluster's GPU device
  plugin) to the host group IDs instead of hardcoding one value.
- The host kernel driver must be new enough for the GPU (RDNA4/gfx1200
  needs a recent `amdgpu` + Mesa 24.3+ userspace; this image ships Mesa
  26.2). The image replaces only userspace; it cannot update the kernel
  driver.
- No NFS/PVC artifact, no `/var/lib/llm-rpc` host copy, no `chroot`, and
  no `nsenter` are required.

The default CMD matches the other RPC Workers:

```text
/opt/rpc/ggml-rpc-server -H 0.0.0.0 -p 50052 -c
```

The RPC protocol is experimental and unauthenticated; expose port 50052
only on the trusted cluster network, as with the existing RPC Workers.

## Non-goals of the current delivery

This image is wired into the builder inventory, CI cache warming, tag
publication, the offline image manifest and the delivery tests. The NF
backend/UI deploy contract (the serving/RPC directory selector and the
cluster Deployment that currently applies the privileged busybox
launcher) is intentionally not changed here; migrating that workload to
consume `ghcr.io/nereidai/inference-rpc-vulkan:<tag>` is a follow-up PR.
