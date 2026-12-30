<!--
Copyright (C) 2026 NereidAI
SPDX-License-Identifier: Apache-2.0
-->

# `llm-serving` Vulkan RPC Workers

This directory contains the administrator-owned Worker pool for the optional
llama.cpp/GGUF split serving path.

## Architecture

The GGUF predictor remains a CPU `llama-server` process. It exposes the
OpenAI-compatible HTTP API, loads model metadata and orchestrates inference.
Compute layers are sent over gRPC/RPC to one of the Workers in this directory:

| Deployment | Service DNS | Expected device gate |
|---|---|---|
| `rpc-rx9060xt` | `rpc-rx9060xt.llm-serving.svc.cluster.local:50052` | AMD Radeon RX 9060 XT / RADV GFX1200 |
| `rpc-xpu` | `rpc-xpu.llm-serving.svc.cluster.local:50052` | Intel Arc B580 / ANV BMG G21 |
| `rpc-rtx3060` | `rpc-rtx3060.llm-serving.svc.cluster.local:50052` | NVIDIA GeForce RTX 3060 / proprietary Vulkan ICD |

All three Workers use the same public multi-vendor Vulkan image,
`ghcr.io/nereidai/inference-rpc-vulkan`. The image does not contain GPU kernel
drivers. The host must provide the AMD/Intel render nodes or the NVIDIA
container runtime injection.

## Node labels

The manifest schedules through operator-managed labels rather than
site-specific hostnames:

```bash
kubectl label node <amd-node>    nereidai.io/gpu-vendor=amd --overwrite
kubectl label node <intel-node>  nereidai.io/gpu-vendor=intel --overwrite
kubectl label node <nvidia-node> nereidai.io/gpu-vendor=nvidia --overwrite
```

Prerequisites:

- AMD nodes expose `amd.com/gpu` through the AMD GPU device plugin and provide
  render group GID `44` plus the node-specific render-access group `992`.
- Intel nodes expose `gpu.intel.com/xe` through the Intel GPU device plugin and
  provide the render GIDs used in the manifest (`44,990,992` for the validated
  Arc B580 node). Adjust supplemental GIDs for a different node image.
- NVIDIA nodes have the NVIDIA runtime class and the NVIDIA container runtime
  injection configured. The manifest intentionally does not request
  `nvidia.com/gpu`; it uses `runtimeClassName: nvidia` with
  `NVIDIA_VISIBLE_DEVICES=all`.

## Apply

```bash
kubectl apply -f rpc-vulkan-workers.yaml
```

The manifest stages all three Deployments at `replicas: 0`. This is the
required NF-managed baseline: upstream `ggml-rpc-server` handles one client at
a time per endpoint, and NF uses durable leases to scale the selected
Deployment from zero to one during model deployment and back to zero after
undeployment. A warm `replicas: 1` Deployment with an NF directory binding is
rejected by `RpcWorkerClient.scale_up` to prevent NF from stealing an
unowned manual consumer.

The Service objects omit `clusterIP`, so applying the manifest preserves an
existing ClusterIP and DNS binding. Do not delete and recreate these Services
during an image migration: NereidForge Worker records and deployed predictors
reference their names and endpoints.

## Acceptance gate

A TCP-ready RPC port is not sufficient. Without a usable Vulkan device,
`ggml-rpc-server` still starts with its CPU backend and accepts connections.
Each Deployment therefore has a readiness probe that runs:

```bash
/opt/rpc/llama-cli --list-devices
```

and requires the expected vendor GPU once NF or an operator scales the
Deployment to one replica. During an image update, scale one stopped Worker
temporarily and verify the server banner directly:

```bash
kubectl -n llm-serving scale deploy/rpc-rx9060xt --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-rx9060xt --timeout=300s
kubectl -n llm-serving exec deploy/rpc-rx9060xt -- \
  /opt/rpc/llama-cli --list-devices
# Repeat for rpc-xpu and rpc-rtx3060, then return the manually tested
# Deployment to replicas=0 unless it is intentionally serving an NF lease.
```

Expected output contains a `Vulkan0:` line for the physical GPU listed in the
table above. After a manual test, scale the Deployment back to zero so the NF
lease lifecycle can acquire it.

## End-to-end smoke test

Mount the existing `llm-large-models` PVC in a temporary predictor Pod and run
the CPU llama.cpp server with `--rpc` pointing at one Worker. For a manual
smoke test, temporarily scale the selected stopped Worker to one replica and
scale it back to zero when the test is complete. For example:

```bash
kubectl -n llm-serving scale deploy/rpc-rtx3060 --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-rtx3060 --timeout=300s

kubectl -n llm-serving run rpc-vulkan-e2e --rm -i --restart=Never \
  --image=ghcr.io/nereidai/inference-model-server-llama-cpp:0.0.0-dev \
  --overrides='{
    "spec": {
      "containers": [{
        "name": "rpc-vulkan-e2e",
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

The validated baseline in this manifest is
`inference-rpc-vulkan:0.0.0-dev-623f09a`. It passed device enumeration and a
Qwen3-8B Q4_K_M Chat Completions smoke test on all three vendors on
2026-12-30. Bump the image tag only after repeating the real-device gate and an
RPC inference smoke test.
