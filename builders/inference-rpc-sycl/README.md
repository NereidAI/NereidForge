<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# inference-rpc-sycl

SYCL `ggml-rpc-server` Worker for Intel XPU nodes (integrated and discrete
GPUs), built from the pinned llama.cpp commit `e2dd959d` (b13409) with
`GGML_SYCL=ON`, `GGML_RPC=ON`, and the FP16 code path.

## Decision: SYCL is viable on ultra9 — Vulkan stays as the fallback

Evidence gathered on the ultra9 node (Intel Core Ultra 9 285K, Arrow Lake
integrated graphics `8086:7d67`, plus two Arc B580 discrete GPUs):

- The pinned commit's `docs/backend/SYCL.md` lists built-in Arc GPUs in
  Arrow Lake and iGPUs in 11th-generation Core CPUs and newer as supported.
- The pinned commit's `release.yml` `ubuntu-24-sycl` job installs oneAPI
  Deep Learning Essentials 2026.2, oneDNN 2026.1, and the Level Zero SDK
  1.34.0 on Ubuntu 24.04 — the recipe this Dockerfile reproduces.
  `GGML_SYCL_DNN` defaults ON, so oneDNN and oneMKL are required.
- Host validation (container with `/dev/dri` mounted):
  `sycl-ls` listed `level_zero:0` and `level_zero:1` (Arc B580) and
  `level_zero:2` (integrated Graphics); `llama-cli --list-devices` and
  `llama-server --list-devices` reported `SYCL0`/`SYCL1` (12216 MiB each)
  and `SYCL2` (~28 GiB shared). Inference was run on both a discrete and
  the integrated device.

Vulkan remains the working backend for the existing shared artifact; SYCL
is the native Intel backend and is preferred where this image is deployed.

## Build

```sh
docker build -t inference-rpc-sycl:dev \
    -f builders/inference-rpc-sycl/Dockerfile builders/inference-rpc-sycl
```

The build stage installs the oneAPI offline installers (pinned URLs) and
compiles with `icx`/`icpx`; the runtime stage installs the client/kobuk
NEO userspace stack (same choice as `trainer-xpu`) and collects the
oneAPI runtime libraries next to the binaries. The host supplies only the
`xe`/`i915` kernel module and `/dev/dri`.

## Validate

```sh
docker run --rm --device /dev/dri:/dev/dri \
    --entrypoint /opt/rpc/sycl-ls inference-rpc-sycl:dev
docker run --rm --device /dev/dri:/dev/dri \
    --entrypoint /opt/rpc/llama-cli inference-rpc-sycl:dev --list-devices
```

Select a device at runtime with `--device SYCL0` (discrete) or
`--device SYCL2` (integrated), or `ONEAPI_DEVICE_SELECTOR="level_zero:0"`.
