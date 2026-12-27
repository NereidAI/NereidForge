# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Builder-owned Dockerfile and no-publication build-environment contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BUILDERS = ROOT / "builders"
DEVELOPMENT_WORKFLOW = ROOT / ".github" / "workflows" / "publish-dev.yml"
STAMP_SCRIPT = ROOT / "scripts" / "stamp-dev-image.sh"
ROCM_STORAGE_SCRIPT = ROOT / "scripts" / "prepare-rocm-buildkit-storage.sh"


def job_block(text: str, name: str) -> str:
    match = re.search(
        rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [a-z][a-z0-9-]*:\n|\Z)",
        text,
    )
    if not match:
        raise AssertionError(f"workflow job not found: {name}")
    return match.group(1)


def output_block(text: str, name: str) -> list[str]:
    match = re.search(
        rf"(?ms)^{re.escape(name)}<<([A-Z0-9_]+)\n(.*?)^\1$",
        text,
    )
    if not match:
        raise AssertionError(f"multiline output not found: {name}")
    return match.group(2).splitlines()


def xpu_copy_instructions() -> list[str]:
    source = (BUILDERS / "trainer-torch" / "Dockerfile.xpu").read_text(
        encoding="utf-8"
    )
    copies = re.findall(r"(?ms)^COPY[ \t]+.*?(?=^[A-Z#]|\Z)", source)
    if not copies:
        raise AssertionError("the XPU trainer must declare COPY inputs")
    return copies


class BuilderDockerfileContractTest(unittest.TestCase):
    def test_xpu_copy_sources_exist_without_docker(self):
        """The offline gate catches missing PR #34 COPY inputs before Buildx runs."""
        for instruction in xpu_copy_instructions():
            tokens = shlex.split(instruction.replace("\\\n", " "))
            self.assertEqual("COPY", tokens[0])
            self.assertGreaterEqual(len(tokens), 3, instruction)
            for source in tokens[1:-1]:
                self.assertFalse(source.startswith("--"), instruction)
                self.assertTrue((BUILDERS / source).exists(), source)

    def test_xpu_dockerfile_copy_sources_build_from_scratch_in_clean_checkout(self):
        """Enforce PR #34 with Buildx, without pulling a base or installing packages."""
        if os.environ.get("NF_REQUIRE_BUILDX") != "1":
            self.skipTest("run make -C builders verify-buildx for the mandatory Buildx check")
        if not shutil.which("docker"):
            self.fail("docker with buildx is required for the clean-checkout context check")
        available = subprocess.run(
            ["docker", "buildx", "version"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if available.returncode != 0:
            self.fail(
                "docker with buildx is required for the clean-checkout context check: "
                + available.stdout
                + available.stderr
            )

        with tempfile.TemporaryDirectory() as directory:
            dockerfile = Path(directory) / "Dockerfile.copy-context"
            dockerfile.write_text(
                "FROM scratch\n" + "".join(xpu_copy_instructions()), encoding="utf-8"
            )
            result = subprocess.run(
                [
                    "docker",
                    "buildx",
                    "build",
                    "--file",
                    str(dockerfile),
                    "--progress=plain",
                    "--pull=false",
                    "builders",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_xpu_base_torch_version_pin_and_metadata_match_trainer(self):
        """Preserve PR #35: one +xpu pin and consistent runtime/distribution metadata."""
        base = (BUILDERS / "trainer-xpu" / "Dockerfile").read_text(encoding="utf-8")
        trainer = (BUILDERS / "trainer-torch" / "Dockerfile.xpu").read_text(
            encoding="utf-8"
        )
        pattern = r"(?m)^ARG TORCH_VERSION=([0-9.]+)$"
        base_version = re.search(pattern, base)
        trainer_version = re.search(pattern, trainer)
        self.assertIsNotNone(base_version, "the base must pin its torch version")
        self.assertIsNotNone(trainer_version, "the trainer must constrain the same torch")
        self.assertEqual(base_version.group(1), trainer_version.group(1))
        # Uniform trainer-torch convergence: all four vendor variants pin
        # torch 2.14.1 (the rocm7.2 wheel index ceiling); an accidental
        # downgrade in either XPU Dockerfile must fail this offline gate.
        self.assertEqual("2.14.1", base_version.group(1))
        tv_match = re.search(
            r"(?m)^ARG TORCHVISION_VERSION=([0-9.]+\+xpu)$", trainer
        )
        self.assertIsNotNone(tv_match, "the XPU trainer must pin torchvision+xpu")
        self.assertEqual("0.29.1+xpu", tv_match.group(1))
        self.assertIn("torch==${TORCH_VERSION}+xpu", base)
        self.assertIn("torch==${TORCH_VERSION}+xpu", trainer)
        self.assertIn("importlib.metadata.version('torch')", base)
        self.assertIn("expected = '${TORCH_VERSION}+xpu'", base)
        self.assertIn(
            "assert importlib.metadata.version('torch') == expected",
            base,
        )

    def test_builder_legacy_build_entrypoints_exclude_pre_release_tags(self):
        """Docker-only changes must retain NF/pre version-channel isolation."""
        entrypoints = (
            "kfp-pipelines/docker/build-evaluator.sh",
            "kfp-pipelines/docker/build-images.sh",
            "kfp-pipelines/docker/build-optimizer.sh",
            "kfp-pipelines/docker/resume-build.sh",
        )
        for relative in entrypoints:
            with self.subTest(entrypoint=relative):
                lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
                lookups = [line for line in lines if "describe --tags --exact-match" in line]
                self.assertTrue(lookups)
                for line in lookups:
                    self.assertIn("--exclude 'pre-nereidforge/v*'", line)

    def test_cuda_build_checks_do_not_require_a_gpu_on_the_runner(self):
        for relative_path in (
            "trainer-torch/Dockerfile.cu",
            "trainer-llm-cu/Dockerfile",
        ):
            text = (BUILDERS / relative_path).read_text(encoding="utf-8")
            self.assertIn("torch._C._cuda_getArchFlags().split()", text)
            self.assertIn("'sm_120'", text)
            self.assertNotIn("arches=torch.cuda.get_arch_list()", text)

    def test_trainer_torch_variants_share_the_uniform_torch_2_14_1_pin(self):
        """Convergence gate: cpu/cu/rocm/xpu all ship torch 2.14.1.

        2.14.1 is the highest uniform pin because the rocm7.2 wheel index
        tops out there; an accidental downgrade of any vendor variant must
        fail this offline gate before a runner starts. ROCm and XPU exact
        pins have their own dedicated tests above/below.
        """
        cpu = (BUILDERS / "trainer-torch" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        self.assertIn("ARG TORCH_VERSION=2.14.1", cpu)
        self.assertIn("ARG TORCHVISION_VERSION=0.29.1", cpu)
        cu = (BUILDERS / "trainer-torch" / "Dockerfile.cu").read_text(
            encoding="utf-8"
        )
        # The CUDA vision trainer keeps base-carried torch on purpose (a pip
        # reinstall could swap in a CPU build), so the pin is the base tag.
        cu13_base = "pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel"
        self.assertIn(f"ARG BASE_IMAGE={cu13_base}", cu)
        self.assertIn("torch.__version__.startswith('2.14.1')", cu)
        self.assertIn("torchvision.__version__.startswith('0.29.1')", cu)
        # The paddle and LLM CUDA trainers share the same CUDA 13.0 /
        # torch 2.14.1 base: PaddlePaddle GPU wheels are selected as cp312
        # builds from the cu129 index and LLaMA-Factory 0.9.5 accepts
        # torch>=2.4. A downgrade of either must fail this offline gate.
        for relative_path in (
            "trainer-paddle/Dockerfile.cu",
            "trainer-llm-cu/Dockerfile",
        ):
            text = (BUILDERS / relative_path).read_text(encoding="utf-8")
            self.assertIn(f"ARG BASE_IMAGE={cu13_base}", text)
            self.assertNotIn("2.8.0-cuda12.8", text)
        # The shell resolver must carry both coordinates: the shared CUDA
        # base and its vision-trainer alias.
        config = (ROOT / "scripts" / "lib" / "config.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'IMG_PYTORCH_CUDA="{cu13_base}"', config)
        self.assertIn(f'IMG_PYTORCH_CUDA_TORCH="{cu13_base}"', config)

    def test_cu13_base_pip_installs_opt_out_of_pep668_externally_managed(self):
        """The Ubuntu 24.04 / py3.12 CUDA 13 base carries EXTERNALLY-MANAGED.

        A plain system pip install fails with
        'error: externally-managed-environment' (PEP 668), observed on the
        first real cache-warm build after the torch 2.14.1 convergence.
        Every system-wide pip install in the CUDA trainer must therefore
        pass --break-system-packages. The legacy cu12.8 base is Ubuntu
        22.04 and needs no flag.
        """
        cu = (BUILDERS / "trainer-torch" / "Dockerfile.cu").read_text(
            encoding="utf-8"
        )
        # Join backslash continuations so each shell instruction is one line,
        # then keep the logical lines that invoke pip install.
        logical_lines = cu.replace("\\\n", " ").splitlines()
        pip_installs = [
            line
            for line in logical_lines
            if "pip install" in line and not line.lstrip().startswith("#")
        ]
        self.assertTrue(pip_installs, "the CUDA trainer must contain pip installs")
        for install in pip_installs:
            self.assertIn(
                "--break-system-packages",
                install,
                f"PEP 668: every pip install needs --break-system-packages: {install[:80]}",
            )

    def test_cuda13_llm_and_paddle_pip_installs_opt_out_of_pep668(self):
        """The CUDA 13.0 / Python 3.12 bases ship EXTERNALLY-MANAGED, so
        every pip install in the LLM and Paddle CUDA builders must pass
        --break-system-packages, and both must fail fast off Python 3.12
        (the Paddle cu129 wheel selection is cp312)."""
        for relative_path in (
            "trainer-llm-cu/Dockerfile",
            "trainer-paddle/Dockerfile.cu",
        ):
            text = (BUILDERS / relative_path).read_text(encoding="utf-8")
            logical_lines = text.replace("\\\n", " ").splitlines()
            pip_installs = [
                line
                for line in logical_lines
                if "pip install" in line and not line.lstrip().startswith("#")
            ]
            self.assertTrue(pip_installs, relative_path)
            for install in pip_installs:
                self.assertIn(
                    "--break-system-packages",
                    install,
                    f"PEP 668: {relative_path}: {install[:80]}",
                )
            self.assertIn("(3, 12)", text, relative_path)
        llm = (BUILDERS / "trainer-llm-cu" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        self.assertIn("torch.__version__.startswith('2.14.1')", llm)
        # torch+cu130 needs the R580 driver floor (CUDA 13.0); the 575 floor
        # is only valid for the Paddle image's bundled CUDA 12.9 runtime.
        self.assertIn("driver >= 580", llm)
        paddle = (BUILDERS / "trainer-paddle" / "Dockerfile.cu").read_text(
            encoding="utf-8"
        )
        self.assertIn("cp312", paddle)
        self.assertNotIn("(3, 11)", paddle)

    def test_rocm_trainers_pin_an_rdna4_capable_stack_without_a_gpu(self):
        """ROCm 7.2 is the first release with gfx1200 userspace (pit 329).

        Both ROCm Dockerfiles must fail the build when their torch wheel or
        base image no longer carries an RDNA4 gfx1200 code object. The
        coverage gate is a static libtorch_hip.so fat-binary scan, not
        torch.cuda.get_arch_list(): the AMD base image's torch build returns
        an empty arch list without a GPU and would make a correct image fail
        in GPU-free CI, whereas the fat binary always embeds the compiled gfx
        identifiers. The same upstream base coordinate must appear in every
        single-source copy: inventory dev_build args, both publication
        workflows and the shell resolver config.
        """
        base_tag = (
            "rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0"
        )
        vision = (
            BUILDERS / "trainer-torch" / "Dockerfile.rocm"
        ).read_text(encoding="utf-8")
        llm = (BUILDERS / "trainer-llm-rocm" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        for text, name in ((vision, "trainer-torch-rocm"), (llm, "trainer-llm-rocm")):
            with self.subTest(image=name):
                self.assertIn(f"ARG BASE_IMAGE={base_tag}", text)
                # Static, device-independent RDNA4 coverage gate.
                self.assertIn("libtorch_hip.so", text)
                self.assertIn(r"grep -a -oE 'gfx[0-9]{3,4}'", text)
                self.assertIn("grep -qx 'gfx1200'", text)
                # The get_arch_list() API is empty without a GPU on the AMD
                # base build and must never gate a GPU-free image build again.
                self.assertNotIn("torch.cuda.get_arch_list", text)
                self.assertNotIn("rocm6.3", text)
        # The vision image force-reinstalls a matched +rocm7.2 wheel pair.
        self.assertIn("ARG TORCH_VERSION=2.14.1", vision)
        self.assertIn("ARG TORCHVISION_VERSION=0.29.1", vision)
        self.assertIn('"torch==${TORCH_VERSION}+rocm7.2"', vision)
        self.assertIn(
            '"torchvision==${TORCHVISION_VERSION}+rocm7.2"', vision
        )
        inventory = json.loads(
            (BUILDERS / "image-inventory.json").read_text(encoding="utf-8")
        )
        for image in inventory["images"]:
            if image["name"] in ("trainer-torch-rocm", "trainer-llm-rocm"):
                with self.subTest(inventory=image["name"]):
                    self.assertIn(
                        f"BASE_IMAGE={base_tag}",
                        image.get("dev_build", {}).get("args", []),
                    )
        for workflow in ("ci.yml", "publish-images.yml"):
            text = (
                ROOT / ".github" / "workflows" / workflow
            ).read_text(encoding="utf-8")
            self.assertIn(base_tag, text)
            self.assertNotIn("rocm6.3", text)
        dev_workflow = DEVELOPMENT_WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("TORCH_ROCM_INDEX: ${{ vars.TORCH_ROCM_INDEX }}", dev_workflow)
        self.assertNotIn("vars.TORCH_ROCM_INDEX ||", dev_workflow)
        self.assertNotIn("rocm6.3", dev_workflow)
        config_sh = (ROOT / "scripts" / "lib" / "config.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'IMG_ROCM_PYTORCH="{base_tag}"', config_sh)

    def test_paddle_cuda_uses_the_official_package_index_not_a_file_url(self):
        text = (BUILDERS / "trainer-paddle" / "Dockerfile.cu").read_text(
            encoding="utf-8"
        )
        self.assertIn('--index-url "${PADDLE_GPU_INDEX}"', text)
        self.assertIn('"paddlepaddle-gpu==3.3.1"', text)
        self.assertNotIn("PADDLE_GPU_WHEEL", text)

    def test_paddle_cuda_build_uses_compat_driver_only_during_builds(self):
        text = (BUILDERS / "trainer-paddle" / "Dockerfile.cu").read_text(
            encoding="utf-8"
        )
        compat = 'export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}";'
        self.assertGreaterEqual(text.count(compat), 3)
        self.assertNotIn("ENV LD_LIBRARY_PATH=/usr/local/cuda/compat", text)
        self.assertIn(
            "pip uninstall --break-system-packages -y torch torchvision torchaudio torchelastic triton",
            text,
        )
        self.assertEqual(text.count("pip check"), 2)
        self.assertIn("rm -rf /opt/nf-trainer-sdk && pip check", text)
        self.assertIn('repo_dir="$(python -c', text)
        self.assertIn('os.path.dirname(paddlex.__file__),"repo_manager","repos"', text)
        self.assertNotIn(
            "mkdir -p /usr/local/lib/python3.11/site-packages/paddlex/repo_manager/repos",
            text,
        )
        opencv = '"opencv-python==4.5.5.64"'
        opencv_contrib = '"opencv-contrib-python==4.10.0.84"'
        self.assertIn(opencv, text)
        self.assertIn(opencv_contrib, text)
        self.assertLess(text.index(opencv), text.index(opencv_contrib))
        self.assertIn('hasattr(cv2, "ximgproc")', text)

    def stamp(self, platforms: str) -> str:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "github-output"
            environment = os.environ.copy()
            environment.update(
                IMMUTABLE="0.0.0-dev-abcdef1",
                EXTRA_BUILD_ARGS="BASE_IMAGE=example/base:@IMMUTABLE@",
                PLATFORMS=platforms,
                GITHUB_SHA="abcdef1234567890",
                GITHUB_OUTPUT=str(output),
            )
            subprocess.run(
                ["bash", str(STAMP_SCRIPT)],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            return output.read_text(encoding="utf-8")

    def test_stamp_exports_platform_appropriate_annotations(self):
        single = self.stamp("linux/amd64")
        annotations = output_block(single, "annotations")
        self.assertEqual(len(annotations), 5)
        self.assertTrue(all(line.startswith("manifest:") for line in annotations))
        self.assertFalse(any(line.startswith("index") for line in annotations))
        self.assertIn(
            "BASE_IMAGE=example/base:0.0.0-dev-abcdef1",
            output_block(single, "build_args"),
        )

        multiple = self.stamp("linux/amd64,linux/arm64")
        self.assertTrue(
            all(
                line.startswith("index,manifest:")
                for line in output_block(multiple, "annotations")
            )
        )
        workflow = DEVELOPMENT_WORKFLOW.read_text(encoding="utf-8")
        for job_name in ("publish-base", "publish-dependent"):
            job = job_block(workflow, job_name)
            self.assertIn("bash scripts/stamp-dev-image.sh", job)
            self.assertIn("annotations: ${{ steps.stamp.outputs.annotations }}", job)
            self.assertNotIn("index,manifest:org.opencontainers", job)

    def test_llama_cpp_server_source_runtime_and_network_contract(self):
        """test_llama_cpp_server_source_runtime_and_network_contract pins the
        immutable upstream revision and the exact predictor runtime contract.

        The image is only the external-RPC main server: it must expose the
        executable and shared libraries under /app, retain /bin/sh and the
        Python standard-library downloader modules, and avoid UI asset or
        regional-network downloads during the build.
        """
        text = (BUILDERS / "inference-model-server-llama-cpp" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        self.assertIn("ARG LLAMA_CPP_VERSION=v1.2.0", text)
        self.assertIn(
            "ARG LLAMA_CPP_COMMIT=7b923e60af99239b876f33c192b736623ab573cf",
            text,
        )
        self.assertIn(
            "ARG LLAMA_CPP_REPOSITORY=https://github.com/ggml-org/llama.cpp",
            text,
        )
        self.assertIn(
            "ARG LLAMA_CPP_SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c"
            "85afb9c0f69a986a422fc0",
            text,
        )
        self.assertIn("sha256sum -c -", text)
        self.assertIn("-iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'NOTICE*'", text)
        self.assertIn("-exec cp --parents {} /opt/llama-cpp-licenses/ \\;", text)
        self.assertIn(
            "COPY --from=build /opt/llama-cpp-licenses/ /licenses/upstream/",
            text,
        )
        for option in (
            "-DLLAMA_BUILD_IS_DEV=OFF",
            "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_NATIVE=OFF",
            "-DGGML_RPC=ON",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DLLAMA_OPENSSL=OFF",
        ):
            self.assertIn(option, text)
        self.assertIn(
            "COPY --from=build /tmp/llama-cpp-build/bin/llama-server /app/llama-server",
            text,
        )
        self.assertIn(
            "COPY --from=build /tmp/llama-cpp-build/bin/lib*.so* /app/lib/",
            text,
        )
        self.assertIn("ENV LD_LIBRARY_PATH=/app/lib", text)
        self.assertIn("ca-certificates libgomp1 libstdc++6", text)
        self.assertIn("test -x /bin/sh", text)
        self.assertIn(
            "python3 -c 'import datetime, hashlib, hmac, json, os, pathlib, "
            "shutil, urllib.request'",
            text,
        )
        self.assertNotRegex(text, r"(?m)^(?:ENTRYPOINT|CMD)\b")
        self.assertNotIn("rpc-server", text)
        self.assertIn('ARG APT_MIRROR=""', text)
        lowered = text.lower()
        for forbidden in (
            "aliyun",
            "npmmirror",
            "tuna.tsinghua",
            "hf-mirror.com",
            "goproxy.cn",
            "download.pytorch.org",
        ):
            self.assertNotIn(forbidden, lowered)
        self.assertNotRegex(
            text,
            r"(?i)(?:http_proxy|https_proxy|pip_index_url|pip_trusted_host)"
            r"\s*=\s*https?://",
        )

        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn(
            "inference/model-server-llama-cpp $(VERSION)", makefile
        )
        self.assertIn("build-llama-cpp:", makefile)
        build_script = (BUILDERS / "build.sh").read_text(encoding="utf-8")
        self.assertIn(
            "inference-model-server-llama-cpp) TARGET=\"build-llama-cpp\" ;;",
            build_script,
        )
        workflow = (ROOT / ".github" / "workflows" / "publish-images.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "ghcr.io/nereidai/inference-model-server-llama-cpp:", workflow
        )

    def test_release_dockerfiles_retain_standard_oci_annotation_labels(self):
        inventory = json.loads(
            (BUILDERS / "image-inventory.json").read_text(encoding="utf-8")
        )
        for image in inventory["images"]:
            with self.subTest(image=image["name"]):
                text = (ROOT / image["dockerfile"]).read_text(encoding="utf-8")
                for key in ("version", "revision", "created", "source"):
                    self.assertIn(f"org.opencontainers.image.{key}", text)
                self.assertIn('org.opencontainers.image.version="${VERSION}"', text)
                self.assertIn('org.opencontainers.image.revision="${GIT_SHA}"', text)
                self.assertIn('org.opencontainers.image.created="${BUILD_DATE}"', text)

    def prepare_rocm_storage(
        self,
        root_source,
        temporary_source,
        available_kb,
        strict_findmnt=False,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary_dir = root / "bin"
            binary_dir.mkdir()
            commands = {
                "findmnt": """#!/usr/bin/env bash
for target do :; done
if [[ "$FAKE_STRICT_FINDMNT" == true && "$target" == /mnt &&
      "$FAKE_TEMPORARY_SOURCE" == "$FAKE_ROOT_SOURCE" && " $* " != *" --target "* ]]; then
  exit 1
fi
case "$target" in
  /) printf '%s\\n' "$FAKE_ROOT_SOURCE" ;;
  /mnt) printf '%s\\n' "$FAKE_TEMPORARY_SOURCE" ;;
  *) exit 1 ;;
esac
""",
                "df": """#!/usr/bin/env bash
if [[ "${1:-}" == -Pk ]]; then
  echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'
  printf 'filesystem 209715200 1024 %s 1%% %s\\n' "$FAKE_AVAILABLE_KB" "$2"
else
  echo 'Filesystem Size Used Avail Use% Mounted on'
  echo 'filesystem 145G 32G 113G 22% /'
fi
""",
                "sudo": """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_SUDO_LOG"
""",
            }
            for name, content in commands.items():
                path = binary_dir / name
                path.write_text(content, encoding="utf-8")
                path.chmod(0o755)
            sudo_log = root / "sudo.log"
            environment = os.environ.copy()
            environment.update(
                PATH=f"{binary_dir}:{environment['PATH']}",
                FAKE_ROOT_SOURCE=root_source,
                FAKE_TEMPORARY_SOURCE=temporary_source,
                FAKE_AVAILABLE_KB=str(available_kb),
                FAKE_STRICT_FINDMNT=str(strict_findmnt).lower(),
                FAKE_SUDO_LOG=str(sudo_log),
            )
            result = subprocess.run(
                ["bash", str(ROCM_STORAGE_SCRIPT)],
                cwd=ROOT,
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )
            operations = sudo_log.read_text(encoding="utf-8").splitlines()
            return result, operations

    def test_rocm_storage_accepts_a_large_shared_root_filesystem(self):
        result, operations = self.prepare_rocm_storage(
            "/dev/mapper/cow-root",
            "/dev/mapper/cow-root",
            113 * 1024 * 1024,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("/mnt shares the root filesystem", result.stdout)
        self.assertEqual(operations, ["docker image prune --all --force"])

    def test_rocm_storage_resolves_a_shared_mnt_by_target_path(self):
        result, operations = self.prepare_rocm_storage(
            "/dev/root",
            "/dev/root",
            110 * 1024 * 1024,
            strict_findmnt=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("/mnt shares the root filesystem", result.stdout)
        self.assertEqual(operations, ["docker image prune --all --force"])

    def test_rocm_storage_moves_to_an_independent_temporary_disk(self):
        result, operations = self.prepare_rocm_storage(
            "/dev/mapper/cow-root",
            "/dev/sdb1",
            48 * 1024 * 1024,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Using the independent /mnt filesystem", result.stdout)
        self.assertIn("systemctl stop docker.socket docker.service containerd.service", operations)
        self.assertIn("mount --bind /mnt/nf-docker /var/lib/docker", operations)
        self.assertIn("mount --bind /mnt/nf-containerd /var/lib/containerd", operations)
        self.assertIn("systemctl start containerd.service docker.service", operations)

    def test_rocm_storage_fails_closed_without_48_gib_on_selected_filesystem(self):
        for label, temporary_source, storage_path in (
            ("shared root", "/dev/mapper/cow-root", "/"),
            ("independent temporary", "/dev/sdb1", "/mnt"),
        ):
            with self.subTest(layout=label):
                result, operations = self.prepare_rocm_storage(
                    "/dev/mapper/cow-root",
                    temporary_source,
                    48 * 1024 * 1024 - 1,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"at least 48 GiB free at {storage_path}", result.stdout)
                self.assertEqual(operations, ["docker image prune --all --force"])

    def test_large_rocm_build_prepares_storage_before_buildx(self):
        workflow = DEVELOPMENT_WORKFLOW.read_text(encoding="utf-8")
        job = job_block(workflow, "publish-base")
        # Dynamic matrices have no per-entry matrix.name condition; the step
        # gates on actual rocm membership in the inventory-derived selection.
        self.assertIn(
            "if: contains(fromJSON(needs.preflight.outputs.selected), "
            "'trainer-torch-rocm')",
            job,
        )
        self.assertIn("Prepare ROCm BuildKit storage", job)
        self.assertIn("run: bash scripts/prepare-rocm-buildkit-storage.sh", job)
        self.assertLess(
            job.index("Prepare ROCm BuildKit storage"),
            job.index("uses: docker/setup-buildx-action@v4"),
        )


if __name__ == "__main__":
    unittest.main()
