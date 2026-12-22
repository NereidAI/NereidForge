<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# Model Registry

## Flow
1. Registration: training jobs register automatically; manual upload accepts loose files, one selected model folder, or one .zip/.tar.gz/.tgz archive. A new version can also be imported from Hugging Face, ModelScope, the configured NF S3 bucket, or an administrator-approved NFS directory.
2. Version management: every model supports multiple versions; optimized versions record their target device and speedup.
3. Compare and select: the version table shows target device and speedup so the best version can be chosen.
4. Deployment: select a version and runtime, choose accelerator and predictor resources, and let NF create the KServe service and ingress. HuggingFace directories use vLLM; GGUF files use llama.cpp RPC with externally running or NF-managed existing Workers. Both expose an OpenAI-compatible API.

## Prerequisites
- Manual upload accepts only model files listed in the artifact catalog. An OpenVINO IR must include its same-named .xml/.bin pair, and ambiguous archives require an explicit primary artifact path.
- A HuggingFace bundle must have `config.json` at the model root and at least one `.safetensors` or `.bin` weight file anywhere in the bundle. NF validates those layout rules, not whether the model architecture or complete file set will load. Include the tokenizer files, generation configuration, chat template, index JSON, and every shard required by vLLM for that model.
- Model-version uploads allow up to 1000 loose or expanded archive entries. Archives also retain the 1 GiB expanded-size safety limit; this is not a total-size ceiling for direct loose-file uploads. Dataset uploads have a separate 200-file policy.
- For ordinary uploads and Hub/S3 imports, predictors download the complete bundle from NF S3 with SigV4 and do not use hostPath. The target deployment namespace must already contain the Secret named by `serving.model_s3_secret_name`, with the keys configured by `serving.model_s3_access_key_key` and `serving.model_s3_secret_key_key`. With empty chart overrides, the name and keys inherit `s3.existingSecret`, `s3.accessKeyKey`, and `s3.secretKeyKey`.
- Direct NFS versions are not copied to S3 and do not use that downloader or ephemeral model-disk request; predictors mount the administrator-configured NFS export read-only. Administrators manage and test libraries in **Settings → Storage → NFS model libraries**. For standalone API/Worker processes, mount the export read-only at the same exact path on their host. For Helm, first declare the root under `config.storage.model_nfs_roots` and roll out both Deployments so their Pods receive the volume; kubelet mounts it on whichever node runs each Pod, so administrators do not select or pre-mount individual nodes. Saving in Settings updates authorization immediately but cannot attach a new volume to running Pods. Users choose only a permitted root id and a relative directory, never an arbitrary server, export, or hostPath.
- A custom deployment domain must be a bare DNS hostname without a scheme, port, path, or wildcard. If it is omitted, NF may generate `<model>-<version>.inference.<platform-domain>` when `platform_domain` is configured.
- Existing databases must apply migration `001_model_versions_size_bytes_bigint` explicitly before registering bundles larger than the PostgreSQL INTEGER range. New installations create the widened column through the ORM schema definition.

## Publish to Training Base Models
- **Model Registry** records registered versions and their deployment artifacts. **Training Base Models** is the selectable weight pool for training jobs. Publishing a version adds a pool reference under the deterministic name `<model>@<version>`; it does not copy, move, or relocate S3 artifacts.
- In the version dialog, choose **Publish to training bases**. A published version can update its pool status and description, or be unpublished. Ordinary authenticated users can manage these references only in their token-bound tenant; changing `X-Tenant-Id` cannot select another tenant. Only platform administrators can upload manual pool weights or delete managed pool rows.
- Eligible versions are `ready` or `deployed`. CV publication requires an S3 `.pt` or `.pth` checkpoint, found from recorded weights, the primary artifact, or sibling files; classification also requires recorded architecture metadata. LLM/VLM publication requires an S3 HuggingFace directory with root `config.json`, resolved from `bundle_uri` or the primary file's parent. ONNX-only, GGUF-only, unsupported-task, missing, and NFS inputs are rejected with an explanatory error.
- A Hub-only version without a local stable PostgreSQL ID cannot be published. Applying migration `002_base_model_version_publication` is required before using publication on an existing database.
- Unpublishing removes only the pool reference. Registry metadata, checkpoints, HuggingFace shards, and all other source artifacts are retained. A model or version cannot be deleted while its publication reference exists; unpublish it first.

## Artifact Bundles and Capabilities
- Folder uploads remove only the selected outermost folder name and preserve every relative path below it. Do not mix a folder with loose-file selections, and do not combine an archive with other files.
- Archives pass path, symlink, duplicate, file-count, and extracted-size validation before registration, without executing model code.
- Expanded version lists support nested paths so individual files can be downloaded; trials and deployment also use the exact relative paths from that list.
- The capability catalog distinguishes registration, download, trial, optimization, and deployment. TensorRT engines and Ascend OM currently support registration and download only; successful storage does not imply deployability.
- Compiled artifacts can carry a runtime-requirement JSON (toolchain, driver, compute capability, and similar); these fields record constraints only and are not a compatibility proof.

## Hugging Face / ModelScope / S3 / NFS Version Import
- In the version dialog, choose the remote source and select **Preview and validate** before starting the import. Preview resolves the source and validates the complete manifest without copying model bytes. It reports file count, total size, resolved revision, format, primary artifact, and the per-file path/size list.
- Hugging Face and ModelScope repository IDs must be exactly `owner/name`, not a web URL. Revision is optional and may be a branch, tag, or commit SHA. The preview's resolved SHA is sent with the create request, so the asynchronous worker imports the same reviewed revision.
- The optional Hub token is write-only. NF never returns it; the browser clears it when the dialog closes, and the worker receives it only through encrypted task parameters. NF removes it when the import completes, fails, or is cancelled, so a failed private-repository import must be submitted again with a token. Do not put tokens in version descriptions, metadata, or shared screenshots.
- S3 source URI must be `s3://<configured-bucket>/<object-or-prefix>` in the NF-configured bucket. This is not a general external-S3 client: arbitrary endpoints, buckets, access keys, and secret keys are not accepted by the import form.
- The NFS source shows only administrator-approved roots permitted for the current tenant. Enter the model root's relative path and preview. NF validates regular files, traversal, symlink escapes, file count, total size, and artifact format; creation only revalidates and registers the version, without copying or deleting NFS data. Version details can browse and stream the original files.
- Direct NFS serving preserves every relative companion path and does not copy shards or tokenizer files into predictor scratch disks. `.pt` checkpoints that require conversion cannot be converted directly from NFS; use a ready ONNX/OpenVINO artifact or import through S3 first. Training initialization, optimization, evaluation, and CNN pre-annotation are also S3-only in this release and reject NFS selections explicitly; use an S3-registered version for those workflows. NFS bundle sizes above PostgreSQL INTEGER range also require the BIGINT migration before registration.
- Remote imports enforce the same 1000-file model-version cap. A HuggingFace-format directory requires root `config.json` plus at least one `.safetensors` or `.bin` weight file. GGUF requires a `.gguf` primary artifact. If multiple supported primary artifacts exist, enter or select the exact path relative to the repository/S3 root before previewing again. Nested paths are preserved.
- Starting an import returns an async task. The page polls the existing task endpoint; after completion it reloads the version list. A failed or cancelled task shows the task error. Local loose-file, folder, and archive uploads remain available with their existing 200 dataset / 1000 model file policy.

## LLM Serving: vLLM and llama.cpp RPC

### vLLM / HuggingFace
- Select an NVIDIA GPU. HuggingFace deployment on AMD, Intel, or CPU is currently rejected because those paths have not been validated.
- GPU count, CPU request, memory request, tensor-parallel width, and optional maximum context length apply to one predictor pod. Tensor parallelism defaults to the selected GPU count and cannot exceed it; it must also fit within one node. CPU and memory default to 8 and 32Gi for vLLM.
- GPU runtimes default to automatic scheduling. Choosing a listed ready node creates a hard `kubernetes.io/hostname` predictor constraint. Counts are allocatable devices, not currently free cards or VRAM guarantees; a full, cordoned, or unavailable selected node leaves the Pod Pending. Physical card indices are generally assigned by the device plugin and Kubernetes, so NF does not offer arbitrary card-index pinning. CPU predictors cannot be node-pinned through this GPU placement control.
- NF validates quantities and tensor-parallel layout only. It does **not** verify that the weights, KV cache, CUDA graphs, runtime workspace, and selected `max_model_len` fit in GPU memory. Review the warning returned with deployment acceptance and monitor actual startup and memory use.
- NF requests ephemeral storage equal to the known listed S3 bundle bytes as a scheduling floor. This is not a disk usage limit or proof that download extraction and runtime caches fit.
- The default LLM rollout allowance is 120 minutes through `serving.llm_rollout_timeout_minutes`; it drives the Knative progress deadline, startup probe, KFP wait, and worker readiness verification. It is a timeout, not a guarantee that a particular model will start.

### GGUF / llama.cpp RPC
- GGUF deployment uses the API/UI label `kserve-llama-cpp-rpc`; NF maps that label to its own `nereidforge-llama-cpp-rpc` ServingRuntime object. Do not substitute the object name as the API runtime selection.
- The main llama.cpp predictor is CPU-only and does not request a GPU or tensor-parallel width. CPU and memory default to 8 and 32Gi. The optional maximum context length maps to llama.cpp `--ctx-size`.
- Either let NF choose automatically or select specific configured nodes/Workers. **Automatic selection** picks one currently unleased NF-managed Worker from the enabled administrator directory and scales its existing Deployment; it fails before task enqueue with HTTP 400 when no enabled managed Worker is configured and 409 when all are leased, and cannot use unbound external entries because NF cannot confirm their availability. The form defaults to Manual when the directory has no bound Worker and to Automatic otherwise. **Choose nodes / Workers** lets the deployer select 1–16 administrator-configured Workers (their configured node is shown in each option) and optionally type external endpoints as `host:port`, or `[IPv6]:port` for IPv6. Schemes, paths, whitespace, and commas inside one endpoint are invalid. Administrators maintain suggestions under **Settings → General → GGUF RPC Worker directory**. Directory node names and labels are descriptive, not discovered topology or GPU/model-fit evidence. Every Worker must be reachable from the predictor; NF does not verify VRAM/RAM capacity or protocol compatibility.
- An unbound directory entry remains an external Worker that the operator starts and stops. To opt into NF lifecycle management, bind both the namespace and name of an existing administrator-owned Deployment and, optionally, its ready-check Service name (the Deployment name is the default). The namespace must also be listed in `serving.rpc_worker_namespaces`; the Helm chart then grants Deployment read/scale and Pod/Endpoint read access only in that namespace. NF never creates a Worker or edits its privileged/hostNetwork Pod template. The release grants ISVC/Pod read access in `serving.namespace`; every separately provisioned tenant predictor namespace (normally `nereidforge-<tenant>`) needs the equivalent read-only Role and RoleBinding for the NF API/Worker ServiceAccount, or managed deployment fails closed with HTTP 503 when absence cannot be verified.
- A managed endpoint is exclusively leased before the deployment task is enqueued. A busy endpoint, a nonzero desired replica count, or an uncertain previous-predictor read fails before rollout. Undeploy the previous service and wait for its predictor Pods to disappear before starting another managed revision. Failed, cancelled, or undeployed consumers are scaled to zero only after NF confirms that the InferenceService and all nonterminal predictor Pods are gone; scale-down state persists and retries across Worker restarts.
- **Security:** upstream llama.cpp RPC has no authentication or encryption. Run RPC only on a trusted private network and restrict access to the predictor and Workers with network policy/firewall rules. Do not expose the RPC ports to the public internet. The generated OpenAI endpoint also lacks NF login/TLS; do not expose it publicly without appropriate TLS, authentication, authorization, and network controls.

## OpenAI-Compatible Endpoint
- After rollout, the model page and deployments page show the external `/v1` base URL when a domain exists and the in-cluster URL for cluster clients. The served model name is `model`. These fields apply to both vLLM and llama.cpp RPC services.
- NF currently derives the cluster URL as `http://<isvc>-predictor-default.<namespace>.svc.cluster.local/v1`, following KServe's default predictor Service naming. Verify the actual Service DNS in your cluster before relying on it in production.
- Append `/chat/completions`, `/completions`, or `/models` to the base URL. For example:
  ```bash
  curl http://llm.example.com/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"model","messages":[{"role":"user","content":"Hello"}]}'
  ```
- These generated inference URLs are not NF API-key-authenticated management endpoints. They use HTTP by default; do not expose them to an untrusted network without appropriate TLS, authentication, authorization, and network policy.

## Image Trials
- In a specific version's artifact list, choose **Test with image** and either pick a dataset image or upload a local one. Direct NFS artifacts are not currently supported because the ML Backend trial path reads S3 only; download the files or register the version through S3 for image trials.
- **Auto** uses only verified built-in decoders; a built-in decoder can also be selected manually. When the output cannot be recognized, choose **Custom mapping** and configure input preprocessing, output tensors, and field semantics from the model's documentation.
- Detection draws boxes, instance segmentation draws instance contours, semantic segmentation overlays class masks, and classification shows Top-K. When the output is unrecognized and no mapping is configured, the platform never guesses coordinates or returns empty detections.
- The decoder chosen after a successful trial is saved per artifact and reused automatically next time; other artifacts of the same version are unaffected.
- At upload time, Model Source is only a model-family hint and Input Shape is only a preprocessing/export-size hint; neither proves the output format.

## Deleting Registry Entries
- Only the enabled local built-in `admin` in the `default` tenant with the current `admin` role can delete a model or one version; tenant admins, operators, and federated namesake accounts cannot.
- Deleting a model removes all of its registry versions. Hub records are archived and NF records are removed, while S3 artifact bytes are retained. Deleting or cancelling an NFS import/version never deletes the administrator-owned source files.
- Undeploy also stops a still-running deployment task and asks KFP to terminate only that task's run. Cancellation does not delete an InferenceService, model record, or S3/NFS artifact; it reports the last confirmed live state. `unknown` means Kubernetes could not be read and is not proof of absence. Use undeploy to remove the live service after reviewing that state.
- Deployed, deploying, terminating, or failed-undeploy versions whose service still exists must be undeployed successfully first. A version referenced by a Training Base Models publication must also be unpublished first. Either 409 response leaves the registry records intact.

## FAQ
- **How do I access a deployment?** For conventional runtimes, use the returned domain or URL. For vLLM and llama.cpp RPC, use the displayed OpenAI `/v1` base URL and model name `model`.
- **Which runtime should I choose?** OpenVINO is the verified CPU path; Triton remains available for supported GPU serving; vLLM serves HuggingFace directories and requires NVIDIA; `kserve-llama-cpp-rpc` serves GGUF with external RPC Workers or existing Deployments bound for NF scale-only lifecycle management.
- **Does NF check whether the model fits the selected GPU?** No. It checks resource syntax, tensor-parallel limits, and bundle layout, but the customer remains responsible for VRAM, KV-cache, host-memory, and disk capacity.
- **Why does it say "decoder mapping required"?** No built-in decoder reliably matches the current graph. Select a verified decoder manually, or configure a mapping from the actual output tensors.

## Next Steps
After deployment the inference endpoint is ready to use when the service reports ready; alternatively, continue optimizing or evaluating other versions.
