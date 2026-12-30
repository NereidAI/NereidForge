<!--
Copyright (C) 2026 NereidAI
SPDX-License-Identifier: Apache-2.0
-->

# `llm-serving` RPC Worker pools

This directory contains the administrator-owned Worker pools for the optional
llama.cpp/GGUF split serving path. Two alternative manifest flavors define the
**same** Namespace, Deployment/Service names, selectors and Service ports:

| File | Backend images | Use when |
|---|---|---|
| `rpc-native-workers.yaml` | `inference-rpc-hip` (AMD), `inference-rpc-cuda` (NVIDIA), `inference-rpc-sycl` (Intel) | Running the vendor-native ggml backends, matching the live pool reviewed on 2026-12-30 |
| `rpc-vulkan-workers.yaml` | One shared `inference-rpc-vulkan` image for all three vendors | Running the unified Vulkan/RADV/ANV/NVIDIA-Vulkan pool validated on 2026-12-30 |

Apply exactly **one** flavor to a cluster. The object names and selectors are
part of the NF Worker-record contract, so switching flavors is an in-place
rollout of the same Deployments/Services; applying both files at once makes
their declarative fields fight.

## Architecture

The GGUF predictor remains a CPU `llama-server` process. It exposes the
OpenAI-compatible HTTP API, loads model metadata and orchestrates inference.
Compute layers are sent over gRPC/RPC to one of the Workers in this directory:

| Deployment | Service DNS | Native device gate | Vulkan device gate |
|---|---|---|---|
| `rpc-rx9060xt` | `rpc-rx9060xt.llm-serving.svc.cluster.local:50052` | `ROCm0: AMD Radeon ...` (gfx1200/RDNA4) | AMD Radeon RX 9060 XT / RADV GFX1200 |
| `rpc-xpu` | `rpc-xpu.llm-serving.svc.cluster.local:50052` | `SYCL0: ... Arc ... B580` | Intel Arc B580 / ANV BMG G21 |
| `rpc-rtx3060` | `rpc-rtx3060.llm-serving.svc.cluster.local:50052` | `CUDA0: NVIDIA GeForce RTX 3060` | NVIDIA GeForce RTX 3060 / proprietary Vulkan ICD |

The native manifest pins the immutable live tags
`ghcr.io/nereidai/inference-rpc-{hip,cuda,sycl}:0.0.0-dev-bf6b6be`.

### AMD HIP rocBLAS data requirement

The `0.0.0-dev-bf6b6be` HIP image bundles the rocBLAS shared objects but **not**
the rocBLAS Tensile data tree, so without a site workaround the Worker starts
and passes device enumeration but segfaults on the first GPU GEMM:

```text
rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1200.dat"
rocBLAS error: Cannot read /opt/rpc/rocblas/library/TensileLibrary.dat ... gfx1200
```

The permanent fix in `builders/inference-rpc-hip/Dockerfile` copies
`/opt/rocm/lib/rocblas` to `/opt/rpc/rocblas` (the validated gfx1200 tree is
about 644 MiB), fails the image build when the pinned architecture's Tensile
descriptor/code objects are missing, and exports
`ROCBLAS_TENSILE_LIBPATH=/opt/rpc/rocblas/library`. After the first image
containing that fix is published, bump the `rpc-rx9060xt` image tag in
`rpc-native-workers.yaml`, then repeat the real-device gate below. Until then,
an existing `0.0.0-dev-bf6b6be` AMD Worker needs the temporary cluster-only PVC
hotfix (`ROCBLAS_TENSILE_LIBPATH` pointing at the copied Tensile tree); do not
add that site PVC path to the GitOps manifest. The nonfatal
`rocblaslt ... falling back to tensile` message remains expected: ROCm 7.2
ships no separate rocblaslt data tree in this image, and the rocBLAS Tensile
fallback is the validated path.

## Node labels

Both manifests schedule through operator-managed labels rather than
site-specific hostnames:

```bash
kubectl label node <amd-node>    nereidai.io/gpu-vendor=amd --overwrite
kubectl label node <intel-node>  nereidai.io/gpu-vendor=intel --overwrite
kubectl label node <nvidia-node> nereidai.io/gpu-vendor=nvidia --overwrite
```

Prerequisites by flavor/vendor:

- AMD nodes expose `amd.com/gpu` through the AMD GPU device plugin and provide
  render group GID `44` plus the node-specific render-access group `992`.
- Intel nodes expose `gpu.intel.com/xe` through the Intel GPU device plugin and
  provide the render GIDs used in the manifest (`44,990,992` for the validated
  Arc B580 node). The native SYCL manifest also bind-mounts `/dev/dri`
  read-only, matching the live Deployment. Adjust supplemental GIDs for a
  different node image.
- NVIDIA nodes have the NVIDIA runtime class and the NVIDIA container runtime
  injection configured. The native CUDA manifest uses
  `runtimeClassName: nvidia` with `NVIDIA_VISIBLE_DEVICES=all` and intentionally
  requests no `nvidia.com/gpu` extended resource, matching the live Deployment.

## Apply

Choose one flavor:

```bash
# Native vendor backends (HIP/CUDA/SYCL)
kubectl apply -f rpc-native-workers.yaml

# Or the unified Vulkan pool
kubectl apply -f rpc-vulkan-workers.yaml
```

The manifest stages all three Deployments at `replicas: 0`. This is the
required NF-managed baseline: upstream `ggml-rpc-server` handles one client at
a time per endpoint, and NF uses durable leases to scale the selected
Deployment from zero to one during model deployment and back to zero after
undeployment. A warm `replicas: 1` Deployment with an NF directory binding is
rejected by `RpcWorkerClient.scale_up` to prevent NF from stealing an unowned
manual consumer.

The Service objects omit `clusterIP`, so applying the manifest preserves an
existing ClusterIP and DNS binding. Do not delete and recreate these Services
during an image migration: NereidForge Worker records and deployed predictors
reference their names and endpoints.

## Acceptance gate

A TCP-ready RPC port is not sufficient. Without a usable GPU device,
`ggml-rpc-server` still starts with its CPU backend and accepts connections.
Each Deployment therefore has a readiness probe that runs:

```bash
/opt/rpc/llama-cli --list-devices
```

and requires the expected vendor GPU prefix once NF or an operator scales the
Deployment to one replica. During an image update, scale one stopped Worker
temporarily and verify the server directly:

```bash
kubectl -n llm-serving scale deploy/rpc-rx9060xt --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-rx9060xt --timeout=300s
kubectl -n llm-serving exec deploy/rpc-rx9060xt -- \
  /opt/rpc/llama-cli --list-devices
# Repeat for rpc-xpu and rpc-rtx3060, then return the manually tested
# Deployment to replicas=0 unless it is intentionally serving an NF lease.
```

Expected output contains the `ROCm0:` / `CUDA0:` / `SYCL0:` line listed in the
table above (or the corresponding `Vulkan0:` line for the Vulkan flavor). After
a manual test, scale the Deployment back to zero so the NF lease lifecycle can
acquire it. Device enumeration does not exercise rocBLAS GEMM kernels; for an
AMD image change also run a short real model/prompt smoke test and confirm the
Worker log contains no `rocBLAS error` / segfault.

## End-to-end smoke test

Mount the existing `llm-large-models` PVC in a temporary predictor Pod and run
the CPU llama.cpp server with `--rpc` pointing at one Worker. For a manual
smoke test, temporarily scale the selected stopped Worker to one replica and
scale it back to zero when the test is complete. For example:

```bash
kubectl -n llm-serving scale deploy/rpc-rtx3060 --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-rtx3060 --timeout=300s

kubectl -n llm-serving run rpc-native-e2e --rm -i --restart=Never \
  --image=ghcr.io/nereidai/inference-model-server-llama-cpp:0.0.0-dev \
  --overrides='{
    "spec": {
      "containers": [{
        "name": "rpc-native-e2e",
        "image": "ghcr.io/nereidai/inference-model-server-llama-cpp:0.0.0-dev",
        "command": ["/bin/sh", "-c"],
        "args": ["exec /app/llama-server --model /mnt/models/Qwen3-8B-Q4_K_M/Qwen3-8B-Q4_K_M.gguf --host 0.0.0.0 --port 8080 --rpc rpc-rtx3060.llm-serving.svc.cluster.local:50052 --n-gpu-layers 99 --ctx-size 2048 --threads 4 --ubatch-size 256"],
        "volumeMounts": [{"name": "models", "mountPath": "/mnt/models", "readOnly": true}]
      }],
      "volumes": [{"name": "models", "persistentVolumeClaim": {"claimName": "llm-large-models"}, "readOnly": true}]
    }
  }'
```

In another shell, forward port `8080` and send a Chat Completions request with
`chat_template_kwargs.enable_thinking=false` for Qwen3 models. A successful
response plus `[set_tensor]` entries in the Worker logs confirms that model
tensors were sent over RPC. After deleting the temporary predictor, return the
Worker to the NF-owned stopped baseline:

```bash
kubectl -n llm-serving scale deploy/rpc-rtx3060 --replicas=0
```

## Validated baselines

- `rpc-vulkan-workers.yaml` pins
  `inference-rpc-vulkan:0.0.0-dev-623f09a`. It passed device enumeration and a
  Qwen3-8B Q4_K_M Chat Completions smoke test on all three vendors on
  2026-12-30.
- `rpc-native-workers.yaml` pins the live native tags
  `inference-rpc-{hip,cuda,sycl}:0.0.0-dev-bf6b6be` reviewed on 2026-12-30.
  The AMD HIP path additionally required the temporary Tensile PVC hotfix on
  that tag; use an image containing the bundled rocBLAS data tree for a
  site-independent deployment.

Bump an image tag only after repeating the real-device gate and an RPC
inference smoke test for that Worker.
