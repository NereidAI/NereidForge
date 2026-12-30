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
- `libxext6` (`libXext.so.6`), which the runtime-injected NVIDIA proprietary
  Vulkan ICD (`libGLX_nvidia.so.0`) needs to dlopen. The Mesa ICDs do not
  need it; it is present solely so the host NVIDIA userspace can load.

The image does **not** ship a kernel GPU driver: the host must provide
`amdgpu` (AMD) or `i915`/`xe` (Intel) new enough for the installed Mesa
generation, plus the `/dev/dri` render nodes. AMD and Intel therefore use
the Mesa ICDs shipped in the image. The image also ships no NVIDIA driver,
ICD JSON, or apt repository: on NVIDIA nodes the NVIDIA container runtime
injects the proprietary userspace and `/etc/vulkan/icd.d/nvidia_icd.json`,
and the included `libxext6` closes the one image-side library gap that
previously made that ICD fail to load (see [NVIDIA proprietary ICD
(optional)](#nvidia-proprietary-icd-optional) below). The production-
preferred NVIDIA path remains the native CUDA Worker image
`inference-rpc-cuda`; use the generic Vulkan image on NVIDIA only when a
single vendor-neutral image is worth the extra runtime configuration and
after re-running the Vulkan device matrix on the target driver.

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

## NVIDIA proprietary ICD (optional)

AMD and Intel nodes use the Mesa ICDs shipped inside this image. NVIDIA is
different: the image contains no NVIDIA userspace, and the production-
preferred Worker for NVIDIA GPUs remains the native
`ghcr.io/nereidai/inference-rpc-cuda` image. The generic Vulkan image can,
however, also use an NVIDIA GPU when the NVIDIA container runtime injects
the proprietary driver. The required Pod settings are exactly:

```yaml
spec:
  runtimeClassName: nvidia
  containers:
    - name: rpc
      env:
        - { name: NVIDIA_VISIBLE_DEVICES, value: all }
        - { name: NVIDIA_DRIVER_CAPABILITIES, value: all }
```

`NVIDIA_DRIVER_CAPABILITIES=all` is required so the injected driver includes
the Vulkan/GLX userspace (`libGLX_nvidia.so.0` and
`/etc/vulkan/icd.d/nvidia_icd.json`); a default `utility,compute` capability
set does not provide the graphics/Vulkan ICD. No `nvidia.com/gpu` resource
claim is required when the runtime class injects the devices (this mirrors
the existing `rpc-rtx3060` CUDA Worker), and no NVIDIA apt package is added
to the image. `/dev/dri` may additionally be mounted read-only for the
loader's WSI/device discovery.

The image ships `libxext6` because `libGLX_nvidia.so.0` has an ELF
`NEEDED` entry for `libXext.so.6`, while the Mesa ICD closure does not
provide it. Before that package was included, an NVIDIA node with otherwise
correct injection showed this failure (captured with `VK_LOADER_DEBUG=all`):

```text
[vulkan Loader] ERROR: libXext.so.6: cannot open shared object file: No such file or directory
[vulkan Loader] ERROR | DRIVER: loader_icd_scan: Failed loading library associated with ICD JSON libGLX_nvidia.so.0. Ignoring this JSON
```

followed by `vulkaninfo` enumerating only `llvmpipe` and
`llama-cli --list-devices` / the ggml startup log reporting no Vulkan
devices (`ggml_vulkan: No devices found.`). If that error still appears on
an image built before the `libxext6` fix, rebuild/retag with the current
Dockerfile. With the fixed image, verify inside the running Pod with
`vulkaninfo --summary` (expect an `NVIDIA GeForce ...` GPU section) and
`/opt/rpc/llama-cli --list-devices` (expect a `Vulkan0 = NVIDIA ...`
entry). Other missing-dependency errors for the injected ICD should be
fixed with the smallest proven runtime package in this Dockerfile, not by
baking an NVIDIA driver into the image.

## Troubleshooting

- **Only `llvmpipe` appears in `vulkaninfo --summary`:** the Vulkan loader
  could not open a real ICD. On AMD/Intel this is usually a device-claim/
  permission problem (`/dev/dri/renderD*` not opened: use the
  `amd.com/gpu` / `gpu.intel.com/xe` device-plugin claim or the correct
  supplemental render GID; see the Kubernetes requirements below). On
  NVIDIA this is the `libXext.so.6` ICD-load failure described above, or the
  Pod is missing `runtimeClassName: nvidia` /
  `NVIDIA_DRIVER_CAPABILITIES=all`.
- **`vulkaninfo` works but ggml lists `(none)` / logs `No devices found`:**
  llvmpipe is intentionally not exposed as a ggml compute device; a CPU-only
  builder or a blocked ICD therefore still produces this message even when
  the `vulkaninfo` smoke gate passes. Confirm a hardware ICD is selected,
  not llvmpipe.
- **Do not judge the Worker by an `nc`/netcat probe:** the image has no
  `nc`; use the container's TCP readiness probe or the RPC server log lines
  (`Accepted client connection`).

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
