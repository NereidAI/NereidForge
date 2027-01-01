<!--
Copyright (C) 2026 NereidAI
SPDX-License-Identifier: Apache-2.0
-->

# `llm-serving` RPC Worker pools

This directory contains the administrator-owned Worker pools for the optional
llama.cpp/GGUF split serving path. Two legacy alternative manifest flavors
define the **same** Namespace, Deployment/Service names, selectors and Service
ports. A third, additive profile manifest uses independent names and selectors
for side-by-side backend choices:

| File | Backend images | Use when |
|---|---|---|
| `rpc-native-workers.yaml` | `inference-rpc-hip` (AMD), `inference-rpc-cuda` (NVIDIA), `inference-rpc-sycl` (Intel) | Running the vendor-native ggml backends, matching the live pool reviewed on 2026-12-30 |
| `rpc-vulkan-workers.yaml` | One shared `inference-rpc-vulkan` image for all three vendors | Running the unified Vulkan/RADV/ANV/NVIDIA-Vulkan pool validated on 2026-12-30 |
| `rpc-worker-profiles.yaml` | One stopped Deployment/Service pair per device/backend Profile | Letting the deploying user explicitly choose Vulkan or the vendor-native backend through separate NF directory records |

Apply exactly **one** of the two legacy flavors to a cluster. Their object
names and selectors are part of the NF Worker-record contract, so switching
legacy flavors is an in-place rollout of the same Deployments/Services;
applying both legacy files at once makes their declarative fields fight. The
profile manifest is optional and additive: its isolated selectors allow it to
coexist with either legacy file, but a legacy Worker and Profile for the same
physical GPU must not be scaled to one replica concurrently.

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

## Side-by-side selectable backend profiles

`rpc-worker-profiles.yaml` adds six independently selectable, stopped
Deployment/Service pairs that let an operator or NF Worker record choose the
vendor backend per device without switching the shared legacy flavor file:

| Profile name (Deployment and Service) | Vendor | Backend | Image |
|---|---|---|---|
| `rpc-rx9060xt-vulkan` | amd | vulkan | `inference-rpc-vulkan:0.0.0-dev` |
| `rpc-rx9060xt-hip` | amd | hip | `inference-rpc-hip:0.0.0-dev` |
| `rpc-rtx3060-vulkan` | nvidia | vulkan | `inference-rpc-vulkan:0.0.0-dev` |
| `rpc-rtx3060-cuda` | nvidia | cuda | `inference-rpc-cuda:0.0.0-dev` |
| `rpc-xpu-vulkan` | intel | vulkan | `inference-rpc-vulkan:0.0.0-dev` |
| `rpc-xpu-sycl` | intel | sycl | `inference-rpc-sycl:0.0.0-dev` |

Each profile copies the node selector, device resource, supplemental GIDs,
NVIDIA runtime class and device environment, `/dev/dri` mount, probes and
security context of the matching section in the two legacy manifests. Every
profile is staged at `replicas: 0` with `strategy: Recreate`; its Service is
`ClusterIP`, omits `clusterIP`, and exposes the named `rpc` port on
`50052/TCP`.

The `rpc-xpu-vulkan` profile is the dual-card exception: it claims
`gpu.intel.com/xe: "2"` and pins the server with
`-d Vulkan0,Vulkan1`, so one endpoint pools both Arc B580s (the Intel device
plugin balanced policy allocates one shared slot per physical card; inside the
container the two permitted render nodes enumerate as `Vulkan0`/`Vulkan1`).
A client `llama-cli --rpc rpc-xpu-vulkan.<ns>.svc:50052 --list-devices` then
lists `RPC0` and `RPC1` for the same Service. Keep the explicit `-d` list:
without it the server registers only the first enumerated device. See pit
#498 for the 2026-12 single-card regression this restores.

**Selector isolation and coexistence.** The legacy pools select
`app=llm-rpc-agent, vendor=<vendor>`. Profile objects instead carry
`app: llm-rpc-profile` plus the unique label
`rpc.nereidai.io/profile: <profile-name>`; each Deployment selector and each
Service selector is exactly that pair, with no `vendor` key in the selector.
Profile Pods therefore never match legacy Services, and profile Services never
select legacy Pods, so `rpc-worker-profiles.yaml` can be applied side by side
with either legacy manifest:

```bash
kubectl apply -f rpc-worker-profiles.yaml
```

The profile names are new, separate NF Worker-record bindings. Point a Worker
record at `<profile-name>.llm-serving.svc.cluster.local:50052` and NF scales
that exact Deployment through the same zero-to-one lease lifecycle. Do not
rename a profile after a record references it.

### Apply and verify the profile pool

`rpc-worker-profiles.yaml` contains **no editable placeholders**: it schedules
purely through the operator-managed `nereidai.io/gpu-vendor` node labels
described above, so it can be applied verbatim. The `<amd-node>`-style tokens
in this file belong only to the registration JSON below, never to the
manifest.

```bash
# 1. The only hard prerequisite: the three vendor labels must exist.
kubectl get nodes -L nereidai.io/gpu-vendor

# 2. Server-side validation before anything is created.
kubectl apply -f rpc-worker-profiles.yaml --dry-run=server

# 3. Apply. All six Deployments stay at replicas: 0, so nothing starts.
kubectl apply -f rpc-worker-profiles.yaml

# 4. Six Deployments (replicas 0) and six Services must appear.
kubectl -n llm-serving get deploy,svc -l app=llm-rpc-profile

# 5. Selector isolation: profile and legacy selectors must never overlap.
kubectl -n llm-serving get deploy rpc-xpu \
  -o jsonpath='{.spec.selector.matchLabels}{"\n"}'
# legacy:  app=llm-rpc-agent, vendor=intel
kubectl -n llm-serving get deploy rpc-xpu-vulkan \
  -o jsonpath='{.spec.selector.matchLabels}{"\n"}'
# profile: app=llm-rpc-profile, rpc.nereidai.io/profile=rpc-xpu-vulkan
```

If step 1 returns no node with a given vendor label, the matching Deployments
are created but stay Pending forever; label the node first with
`kubectl label node <node> nereidai.io/gpu-vendor=<vendor> --overwrite`.

Migration and coexistence rules:

- The file is additive: it does not modify or adopt the legacy
  `rpc-rx9060xt`, `rpc-rtx3060`, or `rpc-xpu` Deployments/Services, and the
  legacy flavor files remain the runtime contract for existing Worker records.
- A profile and the legacy Deployment for the same physical GPU must not both
  run `replicas: 1` at the same time: upstream `ggml-rpc-server` handles one
  client per endpoint and the GPU would be double-scheduled. Keep unused
  profiles at zero.
- Profiles use the same operator-managed `nereidai.io/gpu-vendor` node labels
  and vendor prerequisites documented above; no node hostnames, internal IPs,
  or site-specific paths are baked into the file.
- To migrate a Worker record from a legacy name to a profile, update the
  record's endpoint and deployment name, scale only the selected Deployment,
  and return the replaced legacy Deployment to zero once it is unbound.
- Remove the profile pool with
  `kubectl delete -f rpc-worker-profiles.yaml` only after deleting or
  migrating every NF Worker record that references a profile Service.

### Register the profiles in NereidForge

Applying the Kubernetes manifest creates Deployments/Services only. NF's
deploy dialog reads the administrator-maintained `model_rpc_workers`
directory, so register the six endpoints in **Settings → General → RPC
Workers** (or the platform `system_config.model_rpc_workers` JSON). Replace
each `node` placeholder with the real Kubernetes node name from
`kubectl get nodes`; paired profiles for one card must use the same `node` and
`device_group`:

```json
[
  {
    "endpoint": "rpc-rx9060xt-vulkan.llm-serving.svc.cluster.local:50052",
    "label": "AMD RX 9060 XT · Vulkan/RADV",
    "node": "<amd-node>",
    "vendor": "amd",
    "backend": "vulkan",
    "device_group": "amd-rx9060xt-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-rx9060xt-vulkan",
    "service": "rpc-rx9060xt-vulkan"
  },
  {
    "endpoint": "rpc-rx9060xt-hip.llm-serving.svc.cluster.local:50052",
    "label": "AMD RX 9060 XT · ROCm/HIP",
    "node": "<amd-node>",
    "vendor": "amd",
    "backend": "hip",
    "device_group": "amd-rx9060xt-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-rx9060xt-hip",
    "service": "rpc-rx9060xt-hip"
  },
  {
    "endpoint": "rpc-rtx3060-vulkan.llm-serving.svc.cluster.local:50052",
    "label": "NVIDIA RTX 3060 · Vulkan",
    "node": "<nvidia-node>",
    "vendor": "nvidia",
    "backend": "vulkan",
    "device_group": "nvidia-rtx3060-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-rtx3060-vulkan",
    "service": "rpc-rtx3060-vulkan"
  },
  {
    "endpoint": "rpc-rtx3060-cuda.llm-serving.svc.cluster.local:50052",
    "label": "NVIDIA RTX 3060 · CUDA",
    "node": "<nvidia-node>",
    "vendor": "nvidia",
    "backend": "cuda",
    "device_group": "nvidia-rtx3060-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-rtx3060-cuda",
    "service": "rpc-rtx3060-cuda"
  },
  {
    "endpoint": "rpc-xpu-vulkan.llm-serving.svc.cluster.local:50052",
    "label": "Intel Arc B580 · Vulkan/ANV (recommended for GGUF RPC)",
    "node": "<intel-node>",
    "vendor": "intel",
    "backend": "vulkan",
    "device_group": "intel-arc-b580-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-xpu-vulkan",
    "service": "rpc-xpu-vulkan"
  },
  {
    "endpoint": "rpc-xpu-sycl.llm-serving.svc.cluster.local:50052",
    "label": "Intel Arc B580 · SYCL (experimental; many quantized GGUFs fail over RPC)",
    "node": "<intel-node>",
    "vendor": "intel",
    "backend": "sycl",
    "device_group": "intel-arc-b580-0",
    "deployment_namespace": "llm-serving",
    "deployment_name": "rpc-xpu-sycl",
    "service": "rpc-xpu-sycl"
  }
]
```

The backend stores `vendor`, `backend`, and `device_group`, and `vendor` +
`backend` are both mandatory. The vendor decides what is legal: `amd` may only
declare `vulkan` or `hip`, `nvidia` only `vulkan` or `cuda`, `intel` only
`vulkan` or `sycl`, and `cpu` only `cpu`; `vulkan` is always legal across
vendors. That pairing is validated in the settings UI *and* in the API, so a
direct API caller cannot store an impossible Worker.

There is no deploy-time backend selector. The Worker **is** the backend: each
directory entry declares the stack its Deployment actually runs, NF verifies
that declaration against the live Deployment before scaling, and auto mode
narrows the candidate set by node (`rpc_worker_nodes`) only. The unique
device-group lease prevents NF from leasing the Vulkan and native alternative
for the same physical GPU at the same time.

If the legacy `rpc-rx9060xt`, `rpc-rtx3060`, or `rpc-xpu` directory records
remain during migration, backfill `vendor`/`backend` on each legacy record from
that Deployment's live labels/image **before** saving the directory: entries
without a legal pairing are rejected with 400, so a legacy record left on
`unknown` cannot be saved at all. Give each one the same stable `device_group`
as its replacement Profiles. The device group is
the exclusion key for **new or renewed leases**; without it, NF preserves the
historical endpoint-only behavior and cannot infer that two differently named
records occupy one card. An already-active lease keeps the identity snapshotted
when it was reserved, so release/undeploy that lease and return its Deployment
to zero before relying on a directory group edit to exclude a replacement
Profile. Do not place a legacy Deployment and a profile for the same physical
GPU under NF lease simultaneously until the legacy record has been removed or
migrated.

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

### Gate a profile instead of a legacy pool

Substitute a profile Deployment name for the legacy one. A profile that fails
readiness stays `Available: False`, which is the signal that the device gate
failed rather than that the port is closed:

```bash
kubectl -n llm-serving scale deploy/rpc-xpu-vulkan --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-xpu-vulkan --timeout=300s
kubectl -n llm-serving exec deploy/rpc-xpu-vulkan -- \
  /opt/rpc/llama-cli --list-devices
# Expect a Vulkan0: line for the Vulkan profiles, ROCm0:/CUDA0:/SYCL0: for the
# native ones. rpc-xpu-vulkan intentionally prints BOTH Vulkan0 and Vulkan1
# (dual B580); with --rpc <its-endpoint> --list-devices the client additionally
# shows RPC0 and RPC1. On failure read the probe output, then always return to zero:
kubectl -n llm-serving scale deploy/rpc-xpu-vulkan --replicas=0
```

Never leave a profile at one replica after a manual gate unless it is serving
an NF lease: `RpcWorkerClient.scale_up` refuses a pre-existing external replica
precisely to avoid stealing an unowned Worker.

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

For a profile, replace both the Deployment name and the `--rpc` host with the
profile coordinates:

```bash
kubectl -n llm-serving scale deploy/rpc-rtx3060-cuda --replicas=1
kubectl -n llm-serving wait --for=condition=Available deploy/rpc-rtx3060-cuda --timeout=300s
# ...same predictor pod, but:
#   --rpc rpc-rtx3060-cuda.llm-serving.svc.cluster.local:50052
kubectl -n llm-serving scale deploy/rpc-rtx3060-cuda --replicas=0
```

A profile that starts but produces no `[set_tensor]` log lines is serving from
the CPU backend: the device gate passed but the tensors never crossed RPC.

## Verify through NereidForge

Manual `kubectl` checks prove the Worker works. They do not prove that the
directory contract rejects an illegal pairing. After registering the profiles,
run these from the UI or the API:

1. Deploy a GGUF model with `rpc_selection=auto`. A cluster with no enabled
   managed profile must return **400**, never silently pick a different Worker.
2. After a successful deploy, `GET /system/compute-resources` must report the
   bound profile as `backend_state=matched` and `in_use=true`; its paired
   sibling on the same `device_group` must be `available=false` with
   `device_group_leased_by` set to the bound endpoint.
3. Try to save a directory entry with an illegal pairing (for example
   `vendor=amd` + `backend=sycl`, or `vendor=nvidia` + `backend=hip`). Both the
   settings form and a direct `PATCH`/`POST` of
   `system_config.model_rpc_workers` must return **400** naming both tokens.
4. Narrow auto mode with `rpc_worker_nodes=["<node>"]` on a node whose profile
   is leased: expect **409** rather than a fall-through to another node.
5. Undeploy, then confirm the profile Deployment is back at `replicas: 0` and
   its lease row is gone, so the device group is free for the next request.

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
