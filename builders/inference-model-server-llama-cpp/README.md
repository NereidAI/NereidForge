<!-- Copyright (C) 2026 NereidAI; SPDX-License-Identifier: Apache-2.0 -->

# inference/model-server-llama-cpp

CPU-only llama.cpp **main predictor** image for NF GGUF deployments that use
external `ggml-rpc` worker endpoints.

- `/app/llama-server` is built from llama.cpp `v1.2.0`, commit
  `7b923e60af99239b876f33c192b736623ab573cf`, with `GGML_RPC=ON`.
  The source archive's SHA-256 is
  `f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0`
  and is verified before extraction.
- `/app/lib` carries the shared llama/ggml libraries copied from the build.
- `/bin/sh` and `python3` come from the public `python:3.14-slim` runtime base.
  The NF predictor uses Python's standard library for SigV4 model download.
- The image does **not** run `rpc-server`, start a worker, or create Kubernetes
  objects. RPC endpoints are supplied by the user and passed to
  `llama-server --rpc ...` by the NF deployment manifest.

There is no image entrypoint: NF runs its downloader and then invokes
`/app/llama-server` with the validated model, port, context, and RPC arguments.
The build disables tests, examples, the unified app, OpenSSL, and both chat-UI
provisioning paths, so configuration does not download UI assets.

## Build

```bash
make build-llama-cpp
```

`BASE_IMAGE` is overridable as `LLAMA_CPP_BASE_IMAGE`; the upstream source
repository, version label, commit, and archive SHA-256 are Dockerfile build
arguments. When overriding the commit, also supply the matching
`LLAMA_CPP_SHA256`. The defaults use only public upstream sources and
empty-default `APT_MIRROR` handling. Local builds carry the usual three tags
and never push. GHCR publication is owned by the tag-triggered
`publish-images.yml` workflow.
