# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace model-directory deployment through vLLM and KServe.

The public K8sService seam is exercised by inspecting the manifest submitted to
the cluster-deploy pipeline, so no Kubernetes cluster is required.
"""

import json
import os
import socket
import subprocess
import sys
import types

import pytest

from app.clients import k8s as k8s_module
from app.clients.k8s import InferenceServiceSpec, K8sService
from app.core.config import config
from app.services.models import openai_endpoint_info
from app.worker import Worker


def _plain_env(container: dict) -> dict[str, str]:
    """Return literal environment values while ignoring secretKeyRef entries."""
    return {
        item["name"]: item["value"]
        for item in container["env"]
        if "value" in item
    }


def _isvc_manifest(captured: dict) -> dict:
    """Select the InferenceService from the runtime-plus-ISVC submission."""
    manifests = json.loads(captured["params"]["manifests_json"])
    return next(item for item in manifests if item["kind"] == "InferenceService")


def _submitted_manifests(captured: dict) -> list[dict]:
    """Return every manifest sent to the cluster-deploy pipeline."""
    return json.loads(captured["params"]["manifests_json"])


def test_create_hf_service_submits_complete_vllm_manifest(monkeypatch) -> None:
    """Every S3 bundle member is downloaded before the OpenAI server starts."""
    captured = {}

    def fake_submit(pipeline, **kwargs):
        """Capture the deploy pipeline arguments without contacting KFP."""
        captured["pipeline"] = pipeline
        captured.update(kwargs)
        return "run-llm-1"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.download_url_base", "http://s3.test",
    )
    monkeypatch.setitem(
        config.serving.runtime_images, "vllm", "vllm/vllm-openai:stable-test",
    )
    spec = InferenceServiceSpec(
        name="model-llm-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/llm-v1/",
        runtime_image="vllm/vllm-openai:v0.36.0",
        runtime_type="kserve-vllm",
        gpu="nvidia",
        cpu_request="8",
        memory_request="32Gi",
        model_files=["config.json", "model.safetensors", "tokenizer.json"],
    )

    result = K8sService("nereidforge").create_inference_service(spec)

    assert result == "deployed via kfp run run-llm-1"
    assert captured["pipeline"] == "cluster_deploy_pipeline"
    manifests = _submitted_manifests(captured)
    assert [item["kind"] for item in manifests] == ["ServingRuntime", "InferenceService"]
    runtime = manifests[0]
    assert runtime["metadata"]["name"] == "nereidforge-vllm"
    assert runtime["metadata"]["namespace"] == "nereidforge"
    assert runtime["spec"]["containers"][0]["image"] == "vllm/vllm-openai:stable-test"
    manifest = _isvc_manifest(captured)
    predictor = manifest["spec"]["predictor"]
    container = predictor["model"]
    assert predictor["model"]["runtime"] == "nereidforge-vllm"
    assert "name" not in predictor["model"]
    assert container["image"] == "vllm/vllm-openai:v0.36.0"
    script = container["command"][2]
    assert "exec python3 -m vllm.entrypoints.openai.api_server" in script
    assert "exec python -m vllm" not in script
    assert "--model /mnt/models" in script
    assert "--served-model-name model" in script
    assert "--port 8080" in script
    assert "/ovms/bin/ovms" not in script
    assert "model.onnx" not in script

    env = _plain_env(container)
    files = json.loads(env["NF_MODEL_FILES"])
    assert files == {
        "config.json": {
            "url": "http://s3.test/nereidforge/models/demo/llm-v1/config.json",
            "size": 0,
            "size_known": False,
        },
        "model.safetensors": {
            "url": "http://s3.test/nereidforge/models/demo/llm-v1/model.safetensors",
            "size": 0,
            "size_known": False,
        },
        "tokenizer.json": {
            "url": "http://s3.test/nereidforge/models/demo/llm-v1/tokenizer.json",
            "size": 0,
            "size_known": False,
        },
    }
    assert predictor["annotations"]["serving.knative.dev/progress-deadline"] == "120m"
    assert container["startupProbe"]["failureThreshold"] == 239
    assert captured["params"]["timeout_minutes"] == 120
    assert captured["timeout"] == 120 * 60 + 180
    secret_env = {
        item["name"]: item["valueFrom"]["secretKeyRef"]["name"]
        for item in container["env"]
        if "valueFrom" in item
    }
    assert secret_env == {
        "NF_S3_ACCESS_KEY": "seaweedfs-s3-credentials",
        "NF_S3_SECRET_KEY": "seaweedfs-s3-credentials",
    }
    assert "X-Amz-Date" in script
    assert "AWS4-HMAC-SHA256" in script
    assert container["resources"] == {
        "requests": {
            "cpu": "8", "memory": "32Gi", "nvidia.com/gpu": "1",
        },
        "limits": {
            "cpu": "8", "memory": "32Gi", "nvidia.com/gpu": "1",
        },
    }
    for probe_name in ("startupProbe", "readinessProbe"):
        probe = container[probe_name]
        assert probe["httpGet"]["path"] == "/v1/models"
        assert probe["httpGet"]["port"] == 8080


def test_hf_predictor_uses_configured_secret_name_and_keys(monkeypatch) -> None:
    """Target-namespace Secret precedence is preserved in both SigV4 env vars."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the generated manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-llm-secret"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.model_s3_secret_name", "tenant-s3",
    )
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.model_s3_access_key_key", "AK",
    )
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.model_s3_secret_key_key", "SK",
    )
    spec = InferenceServiceSpec(
        name="model-secret-v1",
        namespace="tenant-a",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-vllm",
        model_files=["config.json", "model.safetensors"],
    )

    K8sService("tenant-a").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    container = manifest["spec"]["predictor"]["model"]
    refs = {
        item["name"]: (
            item["valueFrom"]["secretKeyRef"]["name"],
            item["valueFrom"]["secretKeyRef"]["key"],
        )
        for item in container["env"]
        if "valueFrom" in item
    }
    assert refs == {
        "NF_S3_ACCESS_KEY": ("tenant-s3", "AK"),
        "NF_S3_SECRET_KEY": ("tenant-s3", "SK"),
    }


def test_vllm_capacity_controls_reach_command_and_gpu_resources(monkeypatch) -> None:
    """Tensor parallelism, context length, and GPU count stay operator-controlled."""
    captured = {}

    def fake_submit(pipeline, **kwargs):
        """Capture the generated manifest."""
        captured.update(kwargs)
        return "run-llm-2"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-large-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/large/",
        runtime_image="vllm/vllm-openai:v0.36.0",
        runtime_type="kserve-vllm",
        gpu="nvidia",
        node="gpu-a",
        gpu_count=2,
        tensor_parallel_size=2,
        max_model_len=65536,
        model_files=["config.json", "model-00001-of-00002.safetensors"],
        model_file_sizes={
            "config.json": 100,
            "model-00001-of-00002.safetensors": 12_000_000_000,
        },
        model_size_bytes=12_000_000_100,
    )

    K8sService("nereidforge").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    predictor = manifest["spec"]["predictor"]
    container = predictor["model"]
    assert predictor["nodeSelector"] == {"kubernetes.io/hostname": "gpu-a"}
    script = container["command"][2]
    assert "--tensor-parallel-size 2" in script
    assert "--max-model-len 65536" in script
    assert container["resources"]["requests"]["nvidia.com/gpu"] == "2"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "2"
    assert container["resources"]["requests"]["ephemeral-storage"] == "12000000100"
    assert container["volumeMounts"] == [
        {"name": "devshm", "mountPath": "/dev/shm"},
        {"name": "model-bundle", "mountPath": "/mnt/models"},
    ]


def test_vllm_engine_options_map_to_serve_flags(monkeypatch) -> None:
    """Every whitelisted vLLM knob reaches the predictor as its fixed flag."""
    captured = {}

    def fake_submit(pipeline, **kwargs):
        """Capture the deploy pipeline arguments without contacting KFP."""
        captured.update(kwargs)
        return "run-llm-opts"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-opts-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/opts/",
        runtime_image="vllm/vllm-openai:v0.36.0",
        runtime_type="kserve-vllm",
        gpu="nvidia",
        model_files=["config.json", "model.safetensors"],
        vllm_options={
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": 128,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": False,
            "enforce_eager": True,
            "dtype": "bfloat16",
            "swap_space": 2,
            "distributed_executor_backend": "mp",
            "kv_cache_dtype": "fp8",
            "quantization": "awq",
        },
    )

    K8sService("nereidforge").create_inference_service(spec)

    script = _isvc_manifest(captured)["spec"]["predictor"]["model"]["command"][2]
    assert "--gpu-memory-utilization 0.9" in script
    assert "--max-num-seqs 128" in script
    assert "--max-num-batched-tokens 4096" in script
    assert "--dtype bfloat16" in script
    assert "--swap-space 2" in script
    assert "--distributed-executor-backend mp" in script
    assert "--kv-cache-dtype fp8" in script
    assert "--quantization awq" in script
    # Booleans emit the correct flag/--no-flag pair, never a bare truthy token.
    assert "--no-enable-prefix-caching" in script
    assert "--enable-prefix-caching" not in script
    assert "--enforce-eager" in script


def test_vllm_boolean_options_default_to_runtime_behaviour(monkeypatch) -> None:
    """Unset booleans emit neither flag, leaving the image's defaults intact."""
    captured = {}

    def fake_submit(pipeline, **kwargs):
        """Capture the deploy pipeline arguments without contacting KFP."""
        captured.update(kwargs)
        return "run-llm-bool"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-bool-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/bool/",
        runtime_image="vllm/vllm-openai:v0.36.0",
        runtime_type="kserve-vllm",
        gpu="nvidia",
        model_files=["config.json", "model.safetensors"],
    )

    K8sService("nereidforge").create_inference_service(spec)

    script = _isvc_manifest(captured)["spec"]["predictor"]["model"]["command"][2]
    assert "prefix-caching" not in script
    assert "enforce-eager" not in script


@pytest.mark.parametrize(
    "gpu,expected_image",
    [
        ("nvidia", "vllm/vllm-openai:v0.36.0"),
        ("amd", "vllm/vllm-openai-rocm:v0.36.0"),
        ("intel", "vllm/vllm-openai-xpu:v0.36.0"),
        ("rocm", "vllm/vllm-openai-rocm:v0.36.0"),  # vendor alias
    ],
)
def test_vllm_image_resolved_per_vendor(monkeypatch, gpu, expected_image):
    """With no explicit image, the accelerator vendor picks the vLLM image.

    This prevents the historical NVIDIA-only CUDA image from being scheduled on
    AMD or Intel silicon, where it cannot load.
    """
    captured = {}

    def fake_submit(pipeline, **kwargs):
        """Capture the deploy pipeline arguments without contacting KFP."""
        captured.update(kwargs)
        return "run-llm-vend"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-vend-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/vend/",
        runtime_type="kserve-vllm",
        gpu=gpu,
        model_files=["config.json", "model.safetensors"],
    )

    K8sService("nereidforge").create_inference_service(spec)

    image = _isvc_manifest(captured)["spec"]["predictor"]["model"]["image"]
    assert image == expected_image


def test_vllm_options_rejected_for_non_huggingface_runtime(monkeypatch) -> None:
    """vLLM options are refused on any runtime that is not HuggingFace/vLLM."""
    spec = InferenceServiceSpec(
        name="model-ov-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/ov/",
        runtime_type="openvino",
        artifact_format="openvino_ir",
        gpu="cpu",
        vllm_options={"max_num_seqs": 64},
    )

    with pytest.raises(ValueError, match="vllm_options apply only"):
        K8sService("nereidforge").create_inference_service(spec)


def test_s3_prefix_is_encoded_before_sigv4_download(monkeypatch) -> None:
    """User-controlled model/version names cannot break the signed object URL."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the generated manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-llm-encoded"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.download_url_base", "http://s3.test",
    )
    spec = InferenceServiceSpec(
        name="model-encoded-v1",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/llm #?/",
        runtime_image="vllm/vllm-openai:v0.36.0",
        runtime_type="kserve-vllm",
        gpu="nvidia",
        model_files=["config.json", "weights/model.safetensors"],
    )

    K8sService("nereidforge").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    container = manifest["spec"]["predictor"]["model"]
    files = json.loads(_plain_env(container)["NF_MODEL_FILES"])
    assert files["config.json"]["url"] == (
        "http://s3.test/nereidforge/models/demo/llm%20%23%3F/config.json"
    )
    assert files["weights/model.safetensors"]["url"] == (
        "http://s3.test/nereidforge/models/demo/llm%20%23%3F/"
        "weights/model.safetensors"
    )


def test_openai_cluster_url_uses_knative_default_predictor_route() -> None:
    """In-cluster clients receive the KServe default predictor Service DNS name."""
    assert openai_endpoint_info(
        "model-demo-v1", "nereidforge", "llm.example.com", True,
    ) == {
        "openai_base_url": "http://llm.example.com/v1",
        "openai_cluster_url": (
            "http://model-demo-v1-predictor-default."
            "nereidforge.svc.cluster.local/v1"
        ),
        "openai_model": "model",
    }
    assert openai_endpoint_info("model", "nereidforge", "", False) == {}


def test_invalid_cpu_quantity_is_rejected_before_kfp_submission(monkeypatch) -> None:
    """Malformed scheduler quantities fail locally instead of reaching the cluster."""
    monkeypatch.setattr(
        "app.clients.k8s.cluster_ops.submit_pipeline",
        lambda *_args, **_kwargs: pytest.fail("KFP must not receive an invalid manifest"),
    )
    spec = InferenceServiceSpec(
        name="model-bad-resource",
        namespace="nereidforge",
        model_uri="s3://nereidforge/models/demo/bad/",
        runtime_type="kserve-vllm",
        cpu_request="sixteen",
        model_files=["config.json", "model.safetensors"],
    )
    with pytest.raises(ValueError, match="cpu_request"):
        K8sService("nereidforge").create_inference_service(spec)


def test_worker_expands_s3_bundle_and_records_its_size(monkeypatch) -> None:
    """The worker passes exact objects and total bytes without ONNX conversion."""
    captured = {}

    class _Dataset:
        """Capture task progress without a database or task queue."""

        def set_async_task_progress(self, *_args) -> None:
            """Accept a progress update."""

        def complete_async_task(self, _task_id) -> None:
            """Accept terminal task completion."""

    def fake_create(_self, spec) -> str:
        """Capture the fully resolved deployment spec."""
        captured["spec"] = spec
        return "deployed via kfp run run-llm-3"

    monkeypatch.setattr(K8sService, "create_inference_service", fake_create)
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.available",
        property(lambda _self: True),
    )
    readiness = {}

    def fake_wait(_self, _name, _namespace, *, timeout, interval, cancel_check=None):
        """Capture the independent post-KFP readiness allowance."""
        readiness["timeout"] = timeout
        readiness["interval"] = interval

    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.wait_until_ready", fake_wait,
    )
    objects = [
        {"name": "tokenizer.json", "size": 50},
        {"name": "config.json", "size": 100},
        {"name": "model.safetensors", "size": 12_000_000_000},
    ]
    worker = types.SimpleNamespace(
        s3=types.SimpleNamespace(list_files_in_dir=lambda _uri: objects),
        dataset=_Dataset(),
        models=types.SimpleNamespace(mark_deployed=lambda *_args, **_kwargs: None),
        _check_deploy_cancellation=lambda _task_id, _run_id="": None,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "llm-v3",
        "ns": "nereidforge",
        "is_name": "model-llm-v3",
        "runtime_type": "kserve-vllm",
        "runtime_image": "vllm/vllm-openai:v0.36.0",
        "model_uri": "s3://nereidforge/models/demo/llm-v3/",
        "artifact_format": "huggingface",
        "gpu": "nvidia",
        "node": "gpu-a",
    }

    Worker._deploy_model(worker, types.SimpleNamespace(id="task-llm-3"), params)

    spec = captured["spec"]
    assert spec.model_files == ["config.json", "model.safetensors", "tokenizer.json"]
    assert spec.model_size_bytes == 12_000_000_150
    assert spec.model_file_sizes == {
        "config.json": 100,
        "model.safetensors": 12_000_000_000,
        "tokenizer.json": 50,
    }
    assert spec.node == "gpu-a"
    assert spec.cpu_request == "8"
    assert spec.memory_request == "32Gi"
    assert readiness == {"timeout": 120 * 60, "interval": 5}


def test_gguf_worker_default_memory_fits_a_worker_host(monkeypatch) -> None:
    """The CPU-only RPC predictor defaults to 16Gi, not vLLM's 32Gi."""
    captured = {}

    class _Dataset:
        """Capture task progress without a database or task queue."""

        def set_async_task_progress(self, *_args) -> None:
            """Accept a progress update."""

        def complete_async_task(self, _task_id) -> None:
            """Accept terminal task completion."""

    def fake_create(_self, spec) -> str:
        """Capture the fully resolved deployment spec."""
        captured["spec"] = spec
        return "deployed via kfp run run-gguf-4"

    monkeypatch.setattr(K8sService, "create_inference_service", fake_create)
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.available",
        property(lambda _self: True),
    )
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.wait_until_ready",
        lambda _self, _name, _namespace, **_kwargs: None,
    )
    objects = [{"name": "model.gguf", "size": 123}]
    worker = types.SimpleNamespace(
        s3=types.SimpleNamespace(list_files_in_dir=lambda _uri: objects),
        dataset=_Dataset(),
        models=types.SimpleNamespace(mark_deployed=lambda *_args, **_kwargs: None),
        _check_deploy_cancellation=lambda _task_id, _run_id="": None,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "gguf-v1",
        "ns": "nereidforge",
        "is_name": "model-gguf-v1",
        "runtime_type": "kserve-llama-cpp-rpc",
        "runtime_image": "ghcr.io/nereidai/inference-model-server-llama-cpp:0.0.0-dev",
        "model_uri": "s3://nereidforge/models/demo/gguf-v1/",
        "artifact_format": "gguf",
        "gpu": "cpu",
        "node": "amd-9060xt",
        "primary_file": "model.gguf",
        "rpc_servers": ["rpc-a.llm-serving.svc.cluster.local:50052"],
        "llama_cpp_options": {
            "parallel": 4,
            "threads": 12,
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 2,
        },
    }

    Worker._deploy_model(worker, types.SimpleNamespace(id="task-gguf-4"), params)

    spec = captured["spec"]
    assert spec.node == "amd-9060xt"
    assert spec.cpu_request == "8"
    assert spec.memory_request == "16Gi"
    assert spec.llama_cpp_options == params["llama_cpp_options"]


def test_rpc_endpoint_normalization_accepts_only_literal_host_ports() -> None:
    """RPC arguments cannot carry URLs, paths, shell tokens, or duplicates."""
    from app.services.serving import normalize_rpc_endpoints

    assert normalize_rpc_endpoints([
        "Worker-A.LAN:50052",
        "worker-a.lan:50052",
        "[2001:db8::1]:50052",
    ]) == ["worker-a.lan:50052", "[2001:db8::1]:50052"]
    with pytest.raises(ValueError, match="at least one"):
        normalize_rpc_endpoints([], required=True)
    for bad in (
        "http://worker:50052", "worker:50052/path", "worker:0",
        "worker:65536", "worker:50052 --evil", "10.0.0.1", "[not-ip]:50052",
    ):
        with pytest.raises(ValueError):
            normalize_rpc_endpoints([bad])


def test_llama_cpp_option_whitelist_rejects_unsafe_or_ignored_values() -> None:
    """Structured options cannot smuggle CLI text or unrelated draft lengths."""
    from app.services.serving import normalize_llama_cpp_options

    assert normalize_llama_cpp_options(None) == {}
    assert normalize_llama_cpp_options({
        "parallel": 8,
        "cache_type_k": "Q8_0",
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 2,
    }) == {
        "parallel": 8,
        "cache_type_k": "q8_0",
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 2,
    }
    invalid_cases = [
        {"parallel": 0},
        {"threads": 65},
        {"ubatch_size": True},
        {"cache_type_k": "q4_0 --evil"},
        {"flash_attn": "sometimes"},
        {"unknown": "value"},
        {"spec_draft_n_max": 2},
        {"spec_type": "ngram-simple", "spec_draft_n_max": 2},
    ]
    for options in invalid_cases:
        with pytest.raises(ValueError):
            normalize_llama_cpp_options(options)


def test_llama_cpp_api_key_normalization_contract() -> None:
    """The opt-in key is trimmed and restricted to a strict charset/length."""
    from app.services.serving import normalize_llama_cpp_options

    assert normalize_llama_cpp_options(
        {"api_key": "  nf-Ab1._-x  "},
    ) == {"api_key": "nf-Ab1._-x"}
    assert normalize_llama_cpp_options(
        {"api_key": "a" * 128},
    ) == {"api_key": "a" * 128}
    # Explicit null means "no key" (the request model also excludes None).
    assert normalize_llama_cpp_options({"api_key": None}) == {}
    invalid_cases = [
        {"api_key": ""},
        {"api_key": "   "},
        {"api_key": "a" * 129},
        {"api_key": "has space"},
        {"api_key": "semi;drop"},
        {"api_key": "slash/a"},
        {"api_key": "dollar$"},
        {"api_key": "new\nline"},
        {"api_key": 123},
        {"api_key": True},
        {"api_key": ["nf-x"]},
    ]
    for options in invalid_cases:
        with pytest.raises(ValueError):
            normalize_llama_cpp_options(options)


def test_metadata_redaction_and_public_task_params_mask_api_key() -> None:
    """Readable metadata and task-status JSON never carry the raw key."""
    from app.services.dataset import public_async_task_params
    from app.services.serving import redact_llama_cpp_options_for_metadata

    assert redact_llama_cpp_options_for_metadata(
        {"parallel": 4, "api_key": "nf-secret-value"},
    ) == {"parallel": 4}
    assert redact_llama_cpp_options_for_metadata(None) == {}

    stored = {
        "model_id": "model-id",
        "llama_cpp_options": {"parallel": 4, "api_key": "nf-secret-value"},
    }
    public = public_async_task_params(stored)
    assert public["llama_cpp_options"] == {"parallel": 4, "api_key": "***"}
    # The stored worker params remain untouched.
    assert stored["llama_cpp_options"]["api_key"] == "nf-secret-value"


def test_llama_cpp_spec_contract_covers_all_draft_and_ngram_types() -> None:
    """Every spec type accepts only its applicable draft/ngram knobs."""
    from typing import get_args

    from app.services.serving import LlamaCppSpecType, normalize_llama_cpp_options

    assert len(get_args(LlamaCppSpecType)) == 13

    # A complete external-drafter configuration canonicalizes as expected.
    options = normalize_llama_cpp_options({
        "spec_type": "draft-dflash2",
        "spec_draft_model_file": " dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ",
        "spec_draft_n_max": 15,
        "spec_draft_ngl": 999,
        "spec_draft_threads": 4,
        "spec_draft_threads_batch": 2,
        "spec_draft_cache_type_k": "Q8_0",
        "spec_draft_cache_type_v": "q4_0",
    })
    assert options == {
        "spec_type": "draft-dflash2",
        "spec_draft_model_file": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "spec_draft_n_max": 15,
        "spec_draft_ngl": 999,
        "spec_draft_threads": 4,
        "spec_draft_threads_batch": 2,
        "spec_draft_cache_type_k": "q8_0",
        "spec_draft_cache_type_v": "q4_0",
    }

    # ngram-mod sizing, ngram-simple sizing, and MTP draft length each pass.
    assert normalize_llama_cpp_options({
        "spec_type": "ngram-mod",
        "spec_ngram_mod_n_min": 48,
        "spec_ngram_mod_n_max": 64,
        "spec_ngram_mod_n_match": 24,
    }) == {
        "spec_type": "ngram-mod",
        "spec_ngram_mod_n_min": 48,
        "spec_ngram_mod_n_max": 64,
        "spec_ngram_mod_n_match": 24,
    }
    assert normalize_llama_cpp_options({
        "spec_type": "ngram-simple",
        "spec_ngram_simple_size_n": 12,
    }) == {"spec_type": "ngram-simple", "spec_ngram_simple_size_n": 12}
    assert normalize_llama_cpp_options({
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 2,
    }) == {"spec_type": "draft-mtp", "spec_draft_n_max": 2}

    invalid_cases = [
        # External drafters require their companion GGUF file.
        {"spec_type": "draft-dflash2"},
        {"spec_type": "draft-eagle3"},
        {"spec_type": "draft-lilicorr"},
        {"spec_type": "draft-dspark"},
        # draft-mtp and the ngram modes never take a drafter file.
        {"spec_type": "draft-mtp", "spec_draft_model_file": "a.gguf"},
        {"spec_type": "ngram-map-k", "spec_draft_model_file": "a.gguf"},
        # Draft options on inapplicable spec types.
        {"spec_type": "none", "spec_draft_ngl": 5},
        {"spec_type": "ngram-simple", "spec_draft_n_max": 2},
        {"spec_type": "draft-mtp", "spec_draft_ngl": 5},
        {"spec_type": "ngram-cache", "spec_draft_cache_type_k": "q8_0"},
        # Wrong-mode ngram knobs.
        {"spec_type": "ngram-mod", "spec_ngram_simple_size_n": 8},
        {"spec_type": "ngram-simple", "spec_ngram_mod_n_match": 8},
        {"spec_type": "draft-dflash2", "spec_ngram_mod_n_min": 8},
        # Reversed mod window.
        {"spec_type": "ngram-mod", "spec_ngram_mod_n_min": 64, "spec_ngram_mod_n_max": 32},
        # Out-of-range values.
        {
            "spec_type": "draft-dflash2",
            "spec_draft_model_file": "a.gguf",
            "spec_draft_n_max": 17,
        },
        {
            "spec_type": "draft-dflash2",
            "spec_draft_model_file": "a.gguf",
            "spec_draft_ngl": 1000,
        },
        {
            "spec_type": "draft-dflash2",
            "spec_draft_model_file": "a.gguf",
            "spec_draft_ngl": -2,
        },
        {
            "spec_type": "draft-dflash2",
            "spec_draft_model_file": "a.gguf",
            "spec_draft_threads": 0,
        },
        {"spec_type": "ngram-mod", "spec_ngram_mod_n_match": 0},
        {"spec_type": "ngram-mod", "spec_ngram_mod_n_min": 257},
        # Traversal, separator, and extension violations.
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "../evil.gguf"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a/b.gguf"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a\\b.gguf"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "/etc/passwd.gguf"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a\x00.gguf"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "model.bin"},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": ""},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": 42},
        {"spec_type": "draft-dflash2", "spec_draft_model_file": "a" * 256 + ".gguf"},
        # Unknown spec type token and draft KV enum violation.
        {"spec_type": "draft-gptj"},
        {
            "spec_type": "draft-dflash2",
            "spec_draft_model_file": "a.gguf",
            "spec_draft_cache_type_k": "q2_k",
        },
    ]
    for options in invalid_cases:
        with pytest.raises(ValueError):
            normalize_llama_cpp_options(options)


def test_llama_cpp_spec_type_lists_follow_upstream_combination_rules() -> None:
    """Arrays and comma strings canonicalize to one upstream --spec-type list."""
    from app.services.serving import normalize_llama_cpp_options

    assert normalize_llama_cpp_options({
        "spec_type": ["ngram-mod", "ngram-map-k4v"],
        "spec_ngram_mod_n_min": 48,
        "spec_ngram_mod_n_max": 64,
        "spec_ngram_mod_n_match": 24,
    }) == {
        "spec_type": "ngram-mod,ngram-map-k4v",
        "spec_ngram_mod_n_min": 48,
        "spec_ngram_mod_n_max": 64,
        "spec_ngram_mod_n_match": 24,
    }
    assert normalize_llama_cpp_options({
        "spec_type": "ngram-mod,ngram-simple",
        "spec_ngram_mod_n_match": 24,
        "spec_ngram_simple_size_n": 12,
    }) == {
        "spec_type": "ngram-mod,ngram-simple",
        "spec_ngram_mod_n_match": 24,
        "spec_ngram_simple_size_n": 12,
    }
    assert normalize_llama_cpp_options({
        "spec_type": ["draft-simple", "ngram-mod"],
        "spec_draft_model_file": "drafter.gguf",
        "spec_draft_threads": 4,
        "spec_ngram_mod_n_match": 24,
    }) == {
        "spec_type": "draft-simple,ngram-mod",
        "spec_draft_model_file": "drafter.gguf",
        "spec_draft_threads": 4,
        "spec_ngram_mod_n_match": 24,
    }

    # Upstream short-circuits to none when it encounters the exclusive token.
    assert normalize_llama_cpp_options({
        "spec_type": ["ngram-mod", "none"],
    }) == {"spec_type": "none"}

    invalid_cases = [
        {"spec_type": ["draft-dflash", "draft-dflash2"]},
        {"spec_type": "draft-dspark,draft-lilicorr"},
        {
            "spec_type": ["none", "ngram-mod"],
            "spec_ngram_mod_n_match": 24,
        },
        {"spec_type": ["ngram-mod", 3]},
        {"spec_type": 42},
        {"spec_type": ["ngram-mod", "draft-gptj"]},
    ]
    for options in invalid_cases:
        with pytest.raises(ValueError):
            normalize_llama_cpp_options(options)


def test_spec_draft_model_file_validation_rejects_paths_and_non_gguf() -> None:
    """The standalone filename validator mirrors the deploy whitelist."""
    from app.services.serving import normalize_spec_draft_model_file

    assert normalize_spec_draft_model_file(" Drafter.gguf ") == "Drafter.gguf"
    assert normalize_spec_draft_model_file("a" * 250 + ".gguf") == "a" * 250 + ".gguf"
    for bad in (
        "", "  ", "../a.gguf", "a/b.gguf", "a\\b.gguf", "/a.gguf",
        "a.gguf\x00", "model.bin", None, 42, "a" * 256 + ".gguf",
    ):
        with pytest.raises(ValueError):
            normalize_spec_draft_model_file(bad)


def test_gguf_rpc_manifest_uses_selected_object_and_external_workers(monkeypatch) -> None:
    """The RPC main Pod downloads one GGUF and never requests a local GPU."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the GGUF manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-gguf-1"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.download_url_base", "http://s3.test",
    )
    spec = InferenceServiceSpec(
        name="model-gguf-v1",
        namespace="tenant-a",
        model_uri="s3://nereidforge/models/demo/gguf-v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker-a.lan:50052", "10.0.0.8:50052"],
        max_model_len=8192,
        llama_cpp_options={
            "parallel": 8,
            "threads": 12,
            "ubatch_size": 256,
            "cache_type_k": "q8_0",
            "cache_type_v": "q4_0",
            "flash_attn": "off",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 2,
        },
        cpu_request="8",
        memory_request="32Gi",
        model_files=["nested/model-q4.gguf"],
        model_file_sizes={"nested/model-q4.gguf": 4_000_000_000},
        model_size_bytes=4_000_000_000,
    )

    K8sService("tenant-a").create_inference_service(spec)

    manifests = _submitted_manifests(captured)
    runtime = next(item for item in manifests if item["kind"] == "ServingRuntime")
    assert runtime["metadata"]["name"] == "nereidforge-llama-cpp-rpc"
    assert runtime["spec"]["supportedModelFormats"] == [{
        "name": "gguf", "autoSelect": False,
    }]
    manifest = _isvc_manifest(captured)
    predictor = manifest["spec"]["predictor"]
    # Custom containers bypass KServe's multi-model ModelSpec detection, which
    # otherwise injects an agent with a duplicate /mnt/models volume mount.
    assert "model" not in predictor
    model = predictor["containers"][0]
    assert model["name"] == "kserve-container"
    assert model["resources"] == {
        "requests": {
            "cpu": "8", "memory": "32Gi", "ephemeral-storage": "4000000000",
        },
        "limits": {"cpu": "8", "memory": "32Gi"},
    }
    env = _plain_env(model)
    assert env["NF_MODEL_RELATIVE_PATH"] == "nested/model-q4.gguf"
    assert env["NF_RPC_SERVERS"] == "worker-a.lan:50052,10.0.0.8:50052"
    assert env["NF_MAX_MODEL_LEN"] == "8192"
    files = json.loads(env["NF_MODEL_FILES"])
    assert files["nested/model-q4.gguf"]["url"] == (
        "http://s3.test/nereidforge/models/demo/gguf-v1/nested/model-q4.gguf"
    )
    assert files["nested/model-q4.gguf"]["size"] == 4_000_000_000
    script = model["command"][2]
    assert script.startswith("set -eu\n")
    assert "python3 - <<'PY'" in script
    assert "rpc preflight: waiting for RPC endpoint(s)" in script
    assert "/app/llama-server" in script
    assert '--rpc "$NF_RPC_SERVERS"' in script
    assert "--n-gpu-layers 99" in script
    assert '--ctx-size "$NF_MAX_MODEL_LEN"' in script
    for expected in (
        "--parallel 8",
        "--threads 12",
        "--ubatch-size 256",
        "--cache-type-k q8_0",
        "--cache-type-v q4_0",
        "--flash-attn off",
        "--spec-type draft-mtp",
        "--spec-draft-n-max 2",
    ):
        assert expected in script
    assert "--tensor-parallel-size" not in script
    assert predictor["annotations"]["serving.knative.dev/progress-deadline"] == "120m"


def test_rpc_preflight_accepts_open_tcp_endpoint() -> None:
    """The embedded preflight exits successfully when every endpoint accepts TCP."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    env = os.environ.copy()
    env.update({
        "NF_RPC_SERVERS": f"127.0.0.1:{port}",
        "NF_RPC_PREFLIGHT_TIMEOUT": "2",
        "NF_RPC_PREFLIGHT_INTERVAL": "0",
    })
    try:
        result = subprocess.run(
            [sys.executable, "-c", k8s_module._RPC_PREFLIGHT_PY],
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    finally:
        listener.close()
    assert result.returncode == 0, result.stderr
    assert "connected to 1 RPC endpoint(s)" in result.stdout


def test_rpc_preflight_fails_after_timeout_when_worker_closed() -> None:
    """A closed Worker port fails loudly instead of allowing CPU fallback."""
    reserved = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    reserved.bind(("127.0.0.1", 0))
    closed_port = reserved.getsockname()[1]
    reserved.close()
    env = os.environ.copy()
    env.update({
        "NF_RPC_SERVERS": f"127.0.0.1:{closed_port}",
        "NF_RPC_PREFLIGHT_TIMEOUT": "1",
        "NF_RPC_PREFLIGHT_INTERVAL": "0.05",
    })
    result = subprocess.run(
        [sys.executable, "-c", k8s_module._RPC_PREFLIGHT_PY],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    assert "RPC endpoint(s) unreachable after 1s" in result.stderr
    assert "refusing to start llama-server" in result.stderr


def test_rpc_preflight_rejects_invalid_endpoint_and_empty_list_is_noop() -> None:
    """Malformed endpoint grammar is a configuration failure; empty list is local mode."""
    env = os.environ.copy()
    env["NF_RPC_SERVERS"] = "worker-no-port"
    invalid = subprocess.run(
        [sys.executable, "-c", k8s_module._RPC_PREFLIGHT_PY],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert invalid.returncode == 2
    assert "invalid RPC endpoint" in invalid.stderr

    env["NF_RPC_SERVERS"] = ""
    empty = subprocess.run(
        [sys.executable, "-c", k8s_module._RPC_PREFLIGHT_PY],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert empty.returncode == 0


def test_generated_gguf_shell_exits_before_server_when_rpc_unreachable(
    monkeypatch,
) -> None:
    """The complete /bin/sh launcher honors preflight failure under errexit."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the generated GGUF manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-gguf-preflight"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-gguf-preflight",
        namespace="tenant-a",
        model_uri="s3://bucket/models/demo/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["127.0.0.1:1"],
        model_files=["model.gguf"],
    )
    K8sService("tenant-a").create_inference_service(spec)
    manifest = _isvc_manifest(captured)
    script = manifest["spec"]["predictor"]["containers"][0]["command"][2]
    env = os.environ.copy()
    env.update({
        "NF_RPC_SERVERS": "127.0.0.1:1",
        "NF_RPC_PREFLIGHT_TIMEOUT": "1",
        "NF_RPC_PREFLIGHT_INTERVAL": "0.05",
    })
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    assert "refusing to start llama-server" in result.stderr
    assert "exec /app/llama-server" not in result.stderr


def test_gguf_rpc_manifest_passes_drafter_file_through_environment(monkeypatch) -> None:
    """The user-selected drafter filename reaches the command only via env."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the GGUF manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-gguf-2"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.download_url_base", "http://s3.test",
    )
    spec = InferenceServiceSpec(
        name="model-gguf-dflash",
        namespace="tenant-a",
        model_uri="s3://nereidforge/models/demo/gguf-v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker-a.lan:50052"],
        llama_cpp_options={
            "spec_type": ["draft-dflash2", "ngram-simple"],
            "spec_draft_model_file": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "spec_draft_n_max": 15,
            "spec_draft_ngl": 999,
            "spec_draft_cache_type_k": "q4_0",
            "spec_ngram_simple_size_n": 12,
        },
        cpu_request="8",
        memory_request="32Gi",
        model_files=["model-q4.gguf"],
    )

    K8sService("tenant-a").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    predictor = manifest["spec"]["predictor"]
    model = predictor["containers"][0]
    env = _plain_env(model)
    assert env["NF_SPEC_DRAFT_MODEL_FILE"] == (
        "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    )
    script = model["command"][2]
    assert '--spec-draft-model "/mnt/models/$NF_SPEC_DRAFT_MODEL_FILE"' in script
    assert "--spec-type draft-dflash2,ngram-simple" in script
    assert "--spec-draft-n-max 15" in script
    assert "--spec-draft-ngl 999" in script
    assert "--spec-draft-type-k q4_0" in script
    assert "--spec-ngram-simple-size-n 12" in script
    # The filename never appears raw in the shell command text.
    assert "dflash-Muse" not in script
    assert "--tensor-parallel-size" not in script


def test_gguf_rpc_manifest_injects_api_key_via_env_and_health_probe(monkeypatch) -> None:
    """The key reaches llama.cpp only through env plus a shell variable ref."""
    captured = {}
    api_key = "nf-0123456789abcdef0123456789abcdef"

    def fake_submit(_pipeline, **kwargs):
        """Capture the GGUF manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-gguf-key"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-gguf-key",
        namespace="tenant-a",
        model_uri="s3://nereidforge/models/demo/gguf-v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker-a.lan:50052"],
        llama_cpp_options={"api_key": api_key},
        cpu_request="8",
        memory_request="16Gi",
        model_files=["model-q4.gguf"],
    )

    K8sService("tenant-a").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    model = manifest["spec"]["predictor"]["containers"][0]
    env = _plain_env(model)
    assert env["NF_LLAMA_API_KEY"] == api_key
    script = model["command"][2]
    assert '--api-key "$NF_LLAMA_API_KEY"' in script
    # The raw secret must not be baked into the static shell command text.
    assert api_key not in script
    # /v1/models requires the key in llama.cpp v1.2; the probe must use the
    # public /health endpoint so the authenticated revision can become Ready.
    assert model["startupProbe"]["httpGet"]["path"] == "/health"
    assert model["readinessProbe"]["httpGet"]["path"] == "/health"


def test_gguf_rpc_manifest_without_api_key_keeps_historical_probe(monkeypatch) -> None:
    """Default-off deploys emit no key env/args and keep the /v1/models probe."""
    captured = {}

    def fake_submit(_pipeline, **kwargs):
        """Capture the GGUF manifest without contacting KFP."""
        captured.update(kwargs)
        return "run-gguf-nokey"

    monkeypatch.setattr("app.clients.k8s.cluster_ops.submit_pipeline", fake_submit)
    spec = InferenceServiceSpec(
        name="model-gguf-nokey",
        namespace="tenant-a",
        model_uri="s3://nereidforge/models/demo/gguf-v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker-a.lan:50052"],
        llama_cpp_options={"parallel": 4},
        cpu_request="8",
        memory_request="16Gi",
        model_files=["model-q4.gguf"],
    )

    K8sService("tenant-a").create_inference_service(spec)

    manifest = _isvc_manifest(captured)
    model = manifest["spec"]["predictor"]["containers"][0]
    env = _plain_env(model)
    assert "NF_LLAMA_API_KEY" not in env
    script = model["command"][2]
    assert "--api-key" not in script
    assert model["startupProbe"]["httpGet"]["path"] == "/v1/models"
    assert model["readinessProbe"]["httpGet"]["path"] == "/v1/models"


def test_gguf_deploy_route_redacts_api_key_from_version_metadata() -> None:
    """Task params keep the key for the worker; mark_deploying gets a copy."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.helpers import get_svc
    from app.api.routers.models import router
    from app.core.auth import Claims, require_auth

    class _CapturingModel:
        """Minimal model service capturing the mark_deploying kwargs."""

        def __init__(self) -> None:
            self.metadata_kwargs: dict = {}

        def get_model(self, _tenant: str, _name: str) -> dict:
            """Return the stable model identity used in task parameters."""
            return {"id": "model-id", "name": "demo", "framework": "gguf"}

        def get_version(self, *_args) -> dict:
            """Return a deployable GGUF version."""
            return {
                "status": "ready",
                "file_path": "s3://bucket/demo/gguf-v1/model.gguf",
                "metadata": {
                    "artifact_format": "gguf",
                    "artifact_capabilities": ["deploy"],
                    "primary_file": "model.gguf",
                    "bundle_uri": "s3://bucket/demo/gguf-v1/",
                },
            }

        def mark_deploying(self, *args, **kwargs) -> None:
            """Capture the lifecycle call without a database."""
            self.metadata_kwargs = kwargs

    class _RouteDB:
        """Capture queued AsyncTask objects without a real session."""

        def __init__(self) -> None:
            self.tasks: list = []

        def add(self, task) -> None:
            """Queue one ORM task object."""
            self.tasks.append(task)

        def commit(self) -> None:
            """Simulate a successful transaction commit."""

    model = _CapturingModel()
    db = _RouteDB()
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_svc] = lambda: types.SimpleNamespace(
        model=model,
        s3=types.SimpleNamespace(),
        db=db,
        admin=types.SimpleNamespace(get_system_config=lambda: {}),
    )
    app.dependency_overrides[require_auth] = lambda: Claims(
        subject="tester", issuer="nereidforge", tenant_id="default", roles=["user"],
    )
    client = TestClient(app)
    api_key = "nf-RouteSecret_01.2-ok"

    response = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
                "runtime_type": "kserve-llama-cpp-rpc",
            "rpc_selection": "manual",
            "rpc_servers": ["worker-a.lan:50052"],
            "llama_cpp_options": {"parallel": 4, "api_key": api_key},
        },
        headers={"X-Tenant-Id": "default"},
    )
    assert response.status_code == 200, response.text

    # The worker queue params retain the full credential for manifest build.
    task_params = db.tasks[0].params
    assert task_params["llama_cpp_options"]["api_key"] == api_key
    assert task_params["llama_cpp_options"]["parallel"] == 4

    # Readable version metadata gets a redacted copy without the raw key.
    metadata_options = model.metadata_kwargs["llama_cpp_options"]
    assert metadata_options == {"parallel": 4}
    assert "api_key" not in metadata_options

    # Strict validation still runs at the route boundary (HTTP 400).
    rejected = client.post(
        "/api/v1/models/demo/versions/gguf-v1/deploy",
        json={
            "gpu": "cpu",
                "runtime_type": "kserve-llama-cpp-rpc",
            "rpc_selection": "manual",
            "rpc_servers": ["worker-a.lan:50052"],
            "llama_cpp_options": {"api_key": "bad key with spaces"},
        },
        headers={"X-Tenant-Id": "default"},
    )
    assert rejected.status_code == 400, rejected.text


def test_gguf_rpc_predictor_pins_to_worker_node_without_gpu_request() -> None:
    """CPU-only llama.cpp predictors accept a hard hostname selector."""
    spec = InferenceServiceSpec(
        name="model-gguf-pinned",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["rpc-a.llm-serving.svc.cluster.local:50052"],
        node="amd-9060xt",
        model_files=["model.gguf"],
    )

    manifest = K8sService("nereidforge")._isvc_manifest(spec)
    predictor = manifest["spec"]["predictor"]
    assert predictor["nodeSelector"] == {"kubernetes.io/hostname": "amd-9060xt"}
    container = predictor["containers"][0]
    assert "amd.com/gpu" not in container["resources"]["requests"]
    assert "amd.com/gpu" not in container["resources"]["limits"]


def test_gguf_rpc_predictor_candidate_nodes_use_required_affinity() -> None:
    """Multiple candidate nodes render a required hostname In-list affinity."""
    spec = InferenceServiceSpec(
        name="model-gguf-candidates",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["rpc-a.llm-serving.svc.cluster.local:50052"],
        nodes=["nuc", "amd-9060xt", "nuc"],
        model_files=["model.gguf"],
    )

    manifest = K8sService("nereidforge")._isvc_manifest(spec)
    predictor = manifest["spec"]["predictor"]
    assert "nodeSelector" not in predictor
    assert predictor["affinity"] == {
        "nodeAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [{
                    "matchExpressions": [{
                        "key": "kubernetes.io/hostname",
                        "operator": "In",
                        "values": ["amd-9060xt", "nuc"],
                    }],
                }],
            },
        },
    }


def test_manifest_rejects_node_and_nodes_together() -> None:
    """A hard single-node pin and a candidate list are mutually exclusive."""
    spec = InferenceServiceSpec(
        name="model-gguf-conflict",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["rpc-a.llm-serving.svc.cluster.local:50052"],
        node="nuc",
        nodes=["amd-9060xt"],
        model_files=["model.gguf"],
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        K8sService("nereidforge")._isvc_manifest(spec)


def test_direct_gguf_uri_downloads_from_its_parent_prefix(monkeypatch) -> None:
    """Legacy direct-file versions still produce a safe object download root."""
    monkeypatch.setattr(
        "app.clients.k8s.config.serving.download_url_base", "http://s3.test",
    )
    spec = InferenceServiceSpec(
        name="model-gguf-direct",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/model.gguf",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker:50052"],
        model_files=["model.gguf"],
        model_file_sizes={"model.gguf": 123},
        model_size_bytes=123,
    )

    manifest = K8sService("nereidforge")._isvc_manifest(spec)
    env = _plain_env(manifest["spec"]["predictor"]["containers"][0])
    files = json.loads(env["NF_MODEL_FILES"])
    assert files["model.gguf"]["url"] == (
        "http://s3.test/bucket/models/demo/model.gguf"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"rpc_servers": []},
        {"rpc_servers": ["bad endpoint"]},
        {"gpu": "nvidia"},
        {"gpu_count": 2},
        {"tensor_parallel_size": 1},
        {"artifact_format": "huggingface"},
    ],
)
def test_invalid_gguf_rpc_layout_is_rejected_before_submission(changes) -> None:
    """RPC topology and artifact mismatches fail locally with no KFP run."""
    base = dict(
        name="model-gguf-invalid",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-llama-cpp-rpc",
        artifact_format="gguf",
        rpc_servers=["worker:50052"],
        model_files=["model.gguf"],
    )
    base.update(changes)
    spec = InferenceServiceSpec(**base)
    with pytest.raises(ValueError):
        K8sService("nereidforge")._isvc_manifest(spec)


def test_invalid_predictor_node_name_is_rejected_before_submission() -> None:
    """Node selector text cannot bypass DNS-subdomain validation."""
    spec = InferenceServiceSpec(
        name="model-vllm-node",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/v1/",
        runtime_type="kserve-vllm",
        artifact_format="huggingface",
        gpu="nvidia",
        node="gpu-a/../../etc",
        model_files=["config.json"],
    )
    with pytest.raises(ValueError, match="valid Kubernetes node name"):
        K8sService("nereidforge")._isvc_manifest(spec)


def test_rpc_worker_directory_is_normalized_and_validated() -> None:
    """Administrator suggestions use the same endpoint grammar as deployment."""
    from app.services.serving import normalize_rpc_worker_directory

    assert normalize_rpc_worker_directory([{
        "endpoint": "Worker-A.LAN:50052",
        "label": "RTX box",
        "node": "gpu-a",
        "vendor": " NVIDIA ",
        "backend": " CUDA ",
    }]) == [{
        "endpoint": "worker-a.lan:50052",
        "label": "RTX box",
        "node": "gpu-a",
        "vendor": "nvidia",
        "backend": "cuda",
        "device_group": "worker-a.lan:50052",
        "gpu_count": 1,
    }]
    # Both entries must be otherwise valid, otherwise the first entry's own
    # profile validation fails before the duplicate is ever reached.
    with pytest.raises(ValueError, match="duplicate RPC Worker"):
        normalize_rpc_worker_directory([
            {"endpoint": "worker:50052", "vendor": "amd", "backend": "vulkan"},
            {"endpoint": "worker:50052", "vendor": "amd", "backend": "hip"},
        ])
    with pytest.raises(ValueError, match="must be a list"):
        normalize_rpc_worker_directory("worker:50052")


def test_rpc_worker_gpu_count_defaults_and_validates() -> None:
    """gpu_count defaults to one and must be a positive integer for GPU vendors."""
    from app.services.serving import normalize_rpc_worker_directory

    base = {"endpoint": "worker:50052", "vendor": "amd", "backend": "hip"}
    assert normalize_rpc_worker_directory([base])[0]["gpu_count"] == 1
    entry = normalize_rpc_worker_directory([{**base, "gpu_count": 2}])[0]
    assert entry["gpu_count"] == 2
    invalid = [
        ({"gpu_count": 0}, "at least 1"),
        ({"gpu_count": "2"}, "must be an integer"),
        ({"gpu_count": True}, "must be an integer"),
        ({"vendor": "cpu", "backend": "cpu", "gpu_count": 2}, "only valid for GPU vendors"),
    ]
    for fields, expected in invalid:
        with pytest.raises(ValueError, match=expected):
            normalize_rpc_worker_directory([{**base, **fields}])


def test_rpc_worker_profile_metadata_is_normalized_and_validated() -> None:
    """Backend profiles carry stable vendor/backend/device-group identity."""
    from app.services.serving import normalize_rpc_worker_directory

    entry = normalize_rpc_worker_directory([{
        "endpoint": "RPC-XPU-VULKAN.llm-serving.svc:50052",
        "label": "Arc B580 Vulkan",
        "node": "ultra9",
        "vendor": " Intel ",
        "backend": " VULKAN ",
        "device_group": " ultra9/arc-b580-0 ",
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-xpu-vulkan",
    }])[0]
    assert entry["endpoint"] == "rpc-xpu-vulkan.llm-serving.svc:50052"
    assert entry["vendor"] == "intel"
    assert entry["backend"] == "vulkan"
    assert entry["device_group"] == "ultra9/arc-b580-0"

    # An entry without a declared vendor is rejected, not defaulted to a
    # placeholder: the vendor is what makes the rest of the contract decidable.
    with pytest.raises(ValueError, match="vendor is required"):
        normalize_rpc_worker_directory([{"endpoint": "legacy:50052"}])

    # Every vendor may run Vulkan; the native stack is vendor-private.
    from app.services.serving import (
        RPC_BACKEND_BY_VENDOR,
        RPC_WORKER_VENDORS,
        normalize_rpc_worker_directory,
        validate_rpc_vendor_backend,
    )

    assert set(RPC_BACKEND_BY_VENDOR) == set(RPC_WORKER_VENDORS)
    assert RPC_BACKEND_BY_VENDOR["amd"] == frozenset({"vulkan", "hip"})
    assert RPC_BACKEND_BY_VENDOR["nvidia"] == frozenset({"vulkan", "cuda"})
    assert RPC_BACKEND_BY_VENDOR["intel"] == frozenset({"vulkan", "sycl"})
    assert RPC_BACKEND_BY_VENDOR["cpu"] == frozenset({"cpu"})

    # The pairing check is the enforcement point for both the API and the
    # directory: an impossible combination never becomes stored state.
    validate_rpc_vendor_backend("amd", "hip")
    validate_rpc_vendor_backend("amd", "vulkan")
    with pytest.raises(ValueError, match="cannot use backend"):
        validate_rpc_vendor_backend("amd", "sycl")
    with pytest.raises(ValueError, match="cannot use backend"):
        validate_rpc_vendor_backend("nvidia", "hip")
    with pytest.raises(ValueError, match="cannot use backend"):
        validate_rpc_vendor_backend("intel", "cuda")
    with pytest.raises(ValueError, match="cannot use backend"):
        validate_rpc_vendor_backend("cpu", "vulkan")

    valid_profile = {"vendor": "amd", "backend": "vulkan"}
    invalid_cases = [
        ({}, "vendor is required"),
        ({"backend": "vulkan"}, "vendor is required"),
        ({"vendor": "qualcomm"}, "vendor"),
        (valid_profile | {"backend": "opencl"}, "backend"),
        (valid_profile | {"backend": "sycl"}, "cannot use backend"),
        ({"vendor": "nvidia", "backend": "hip"}, "cannot use backend"),
        ({"vendor": "intel", "backend": "cuda"}, "cannot use backend"),
        (valid_profile | {"device_group": "bad group!"}, "device_group"),
    ]
    for fields, expected in invalid_cases:
        with pytest.raises(ValueError, match=expected):
            normalize_rpc_worker_directory([{
                "endpoint": "worker:50052",
                **fields,
            }])


def test_rpc_worker_deployment_bindings_are_normalized_and_validated() -> None:
    """Managed entries copy explicit coordinates and reject ambiguous bindings."""
    from app.services.serving import normalize_rpc_worker_directory

    assert normalize_rpc_worker_directory([{
        "endpoint": "RPC-A.llm-serving.svc:50052",
        "vendor": "amd",
        "backend": "hip",
        "deployment_namespace": " llm-serving ",
        "deployment_name": "rpc-a",
    }]) == [{
        "endpoint": "rpc-a.llm-serving.svc:50052",
        "label": "",
        "node": "",
        "vendor": "amd",
        "backend": "hip",
        "device_group": "rpc-a.llm-serving.svc:50052",
        "gpu_count": 1,
        "deployment_namespace": "llm-serving",
        "deployment_name": "rpc-a",
        "service": "rpc-a",
    }]

    # A binding test is only about the binding: every entry carries a valid
    # vendor/backend pair so profile validation cannot mask the case below.
    profile = {"vendor": "amd", "backend": "hip"}
    invalid = [
        {"deployment_namespace": "llm-serving"},
        {"deployment_name": "rpc-a"},
        {"service": "rpc-a"},
    ]
    for fields in invalid:
        with pytest.raises(ValueError):
            normalize_rpc_worker_directory([{
                "endpoint": "worker:50052", **profile, **fields,
            }])

    with pytest.raises(ValueError, match="duplicate RPC Worker Deployment"):
        normalize_rpc_worker_directory([
            {
                "endpoint": "worker-a:50052",
                **profile,
                "deployment_namespace": "llm-serving",
                "deployment_name": "shared",
            },
            {
                "endpoint": "worker-b:50052",
                **profile,
                "deployment_namespace": "llm-serving",
                "deployment_name": "shared",
            },
        ])

    for field in ("deployment_namespace", "service"):
        with pytest.raises(ValueError, match=f"{field} must be a valid Kubernetes DNS label"):
            normalize_rpc_worker_directory([{
                "endpoint": "worker:50052",
                **profile,
                "deployment_namespace": "llm-serving",
                "deployment_name": "rpc-a",
                field: "bad.name",
            }])


def test_rpc_worker_directory_system_config_is_validated_before_save() -> None:
    """Invalid directory entries never replace the persisted platform config."""
    from app.services.admin import AdminService

    class Row:
        """Hold the platform JSON value."""

        value = {"name": "Platform"}

    row = Row()

    class DB:
        """Return the platform row and record commits."""

        def __init__(self) -> None:
            self.commits = 0

        def get(self, _model, key):
            """Return the row only for the platform settings key."""
            return row if key == "platform" else None

        def commit(self) -> None:
            """Record a successful save."""
            self.commits += 1

    db = DB()
    service = AdminService(db)
    saved = service.update_system_config({"model_rpc_workers": [{
        "endpoint": "worker-a.lan:50052", "label": "RTX", "node": "gpu-a",
        "vendor": "nvidia", "backend": "cuda",
    }]})
    assert saved["model_rpc_workers"][0]["endpoint"] == "worker-a.lan:50052"
    assert db.commits == 1
    with pytest.raises(ValueError, match="invalid RPC endpoint"):
        service.update_system_config({"model_rpc_workers": [{
            "endpoint": "https://worker-a.lan:50052",
        }]})
    # A missing profile is refused too: the whole replacement is rejected and
    # the previously stored directory stays untouched.
    with pytest.raises(ValueError, match="vendor is required"):
        service.update_system_config({"model_rpc_workers": [{
            "endpoint": "worker-b.lan:50052",
        }]})
    assert len(row.value["model_rpc_workers"]) == 1
    assert db.commits == 1


def test_vllm_rejects_gguf_before_submission() -> None:
    """A GGUF file cannot be sent through the HuggingFace/vLLM launch contract."""
    spec = InferenceServiceSpec(
        name="model-vllm-gguf",
        namespace="nereidforge",
        model_uri="s3://bucket/models/demo/model.gguf",
        runtime_type="kserve-vllm",
        artifact_format="gguf",
        gpu="nvidia",
        model_files=["model.gguf"],
    )
    with pytest.raises(ValueError, match="GGUF"):
        K8sService("nereidforge")._isvc_manifest(spec)


def test_worker_gguf_deploy_downloads_only_primary_and_passes_rpc(monkeypatch) -> None:
    """A repository with several GGUF quantizations deploys just the chosen one."""
    captured = {}

    class _Dataset:
        """Accept worker progress updates without a task database."""

        def set_async_task_progress(self, *_args) -> None:
            """Accept progress."""

        def complete_async_task(self, _task_id) -> None:
            """Accept completion."""

    def fake_create(_self, spec) -> str:
        """Capture the resolved deployment spec."""
        captured["spec"] = spec
        return "deployed via kfp run run-gguf-worker"

    monkeypatch.setattr(K8sService, "create_inference_service", fake_create)
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.available", property(lambda _self: True),
    )
    monkeypatch.setattr(
        "app.clients.k8s.K8sServingReader.wait_until_ready",
        lambda *_args, **_kwargs: None,
    )
    objects = [
        {"name": "q8/model-q8.gguf", "size": 8_000_000_000},
        {"name": "q4/model-q4.gguf", "size": 4_000_000_000},
        {"name": "README.md", "size": 200},
    ]
    worker = types.SimpleNamespace(
        s3=types.SimpleNamespace(list_files_in_dir=lambda _uri: objects),
        dataset=_Dataset(),
        models=types.SimpleNamespace(mark_deployed=lambda *_args, **_kwargs: None),
        _check_deploy_cancellation=lambda _task_id, _run_id="": None,
    )
    params = {
        "tenant": "default",
        "model_id": "model-id",
        "version": "gguf-v1",
        "ns": "nereidforge",
        "is_name": "model-gguf-v1",
        "runtime_type": "kserve-llama-cpp-rpc",
        "model_uri": "s3://nereidforge/models/demo/gguf-v1/",
        "artifact_format": "gguf",
        "primary_file": "q4/model-q4.gguf",
        "rpc_servers": ["worker:50052"],
        "gpu": "cpu",
    }

    Worker._deploy_model(worker, types.SimpleNamespace(id="task-gguf-1"), params)

    spec = captured["spec"]
    assert spec.model_files == ["q4/model-q4.gguf"]
    assert spec.model_size_bytes == 4_000_000_000
    assert spec.model_file_sizes == {"q4/model-q4.gguf": 4_000_000_000}
    assert spec.artifact_format == "gguf"
    assert spec.rpc_servers == ["worker:50052"]
