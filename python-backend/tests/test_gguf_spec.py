# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the GGUF MTP probe and the vLLM option whitelist.

These cover the two new backend primitives added for the deploy-time runtime
contract:
  * ``app.services.gguf_meta`` — a bounded, never-raising reader that decides
    whether a GGUF carries the target model's own MTP/nextn heads so the deploy
    dialog can auto-select the ``draft-mtp`` speculative strategy.
  * ``app.services.serving.normalize_vllm_options`` — the structured whitelist
    that keeps free-form text out of the ``vllm serve`` command line.

The parser tests reconstruct minimal GGUF buffers (header + one metadata KV +
tensor-info entries, no weight bytes) so they exercise the exact byte layout
the probe walks without depending on a real multi-gigabyte artifact.
"""
from __future__ import annotations

import struct

import pytest

from app.services.gguf_meta import has_mtp_heads, probe_gguf
from app.services.serving import normalize_vllm_options


def _build_gguf(version: int, tensor_names: list[str]) -> bytes:
    """Assemble a minimal valid GGUF buffer with the given tensor names.

    The buffer contains the magic, version, a single string metadata KV, and one
    tensor-info entry per name (type I8, 1-D shape, offset 0). No weight bytes
    follow, which is exactly what the probe reads.
    """
    buf = bytearray(b"GGUF")
    buf += struct.pack("<I", version)
    if version == 4:
        buf += struct.pack("<Q", 1)          # metadata_kv_count
        buf += struct.pack("<Q", len(tensor_names))  # tensor_count
    else:
        buf += struct.pack("<Q", len(tensor_names))  # tensor_count
        buf += struct.pack("<Q", 1)          # metadata_kv_count
    # One metadata KV: general.architecture = "qwen4" (string type 7).
    name = b"general.architecture"
    buf += struct.pack("<Q", len(name))
    buf += name
    buf += struct.pack("<I", 7)
    value = b"qwen4"
    buf += struct.pack("<Q", len(value))
    buf += value
    for tensor_name in tensor_names:
        raw = tensor_name.encode("utf-8")
        buf += struct.pack("<Q", len(raw))
        buf += raw
        buf += struct.pack("<I", 0)   # tensor type (I8, dummy)
        buf += struct.pack("<I", 1)   # shape rank
        buf += struct.pack("<Q", 4)   # shape dimension
        buf += struct.pack("<Q", 0)   # data offset (weights never read)
    return bytes(buf)


_PLAIN = ["blk.0.attn_q.weight", "blk.1.attn_q.weight", "output.norm.weight"]
_MTP = _PLAIN + ["blk.40.nextn.shared_head.weight", "blk.40.nextn.mlp.weight"]


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize(
    "names,expect_mtp",
    [(_PLAIN, False), (_MTP, True)],
)
def test_probe_parses_supported_versions(version, names, expect_mtp):
    """v2/v3/v4 headers parse and MTP detection matches the tensor names."""
    probe = probe_gguf(_build_gguf(version, names))
    assert probe.complete, "a full minimal buffer must be complete"
    assert probe.tensor_count == len(names)
    assert probe.tensor_names == names
    assert has_mtp_heads(probe) == expect_mtp


@pytest.mark.parametrize("version", [2, 3, 4])
def test_truncated_buffer_is_incomplete_and_never_trusts_mtp(version):
    """A buffer cut mid tensor table reports incomplete and never claims MTP.

    This is the core defensive property: the deploy dialog must fall back to the
    manual checkbox rather than enabling draft-mtp on a half-read tensor table
    where a head could sit past the read boundary. As the buffer shrinks (larger
    cut) completeness must be monotonic — once incomplete it stays incomplete,
    and an incomplete probe never surfaces MTP heads.
    """
    data = _build_gguf(version, _MTP)
    saw_incomplete = False
    for cut in range(1, len(data)):
        probe = probe_gguf(data[:-cut])
        if probe.complete:
            assert not saw_incomplete, (
                f"cut={cut}: completeness flipped back to True after an earlier "
                "incomplete cut"
            )
        else:
            # A half-read tensor table must never enable draft-mtp.
            assert not has_mtp_heads(probe), f"cut={cut}: MTP claimed on truncated buffer"
            saw_incomplete = True
    assert saw_incomplete, "the truncation sweep never produced an incomplete probe"


@pytest.mark.parametrize(
    "buffer,expect_error",
    [
        (b"NOTGGUF" + b"\x00" * 20, "missing GGUF magic"),
        (b"GG", "buffer shorter than GGUF header"),
        (b"GGUF" + struct.pack("<I", 3) + b"\x00" * 4, "header truncated (need 24 bytes)"),
        (b"GGUF" + struct.pack("<I", 99) + b"\x00" * 20, "unsupported GGUF version 99"),
    ],
)
def test_probe_never_raises_on_corrupt_input(buffer, expect_error):
    """Malformed or truncated headers degrade to a flagged error, not an exception."""
    probe = probe_gguf(buffer)
    assert probe.error == expect_error
    assert not probe.complete


def test_normalize_vllm_options_accepts_valid_set():
    """A fully specified, in-range option set round-trips with canonical values."""
    values = {
        "gpu_memory_utilization": 0.85,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 8192,
        "enable_prefix_caching": True,
        "enforce_eager": False,
        "dtype": "Auto",  # case-insensitive enum
        "swap_space": 8,
        "distributed_executor_backend": "MP",
        "kv_cache_dtype": "FP8_E4M3",
        "quantization": "awq_marlin",
    }
    assert normalize_vllm_options(values) == {
        "gpu_memory_utilization": 0.85,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 8192,
        "enable_prefix_caching": True,
        "enforce_eager": False,
        "dtype": "auto",
        "swap_space": 8,
        "distributed_executor_backend": "mp",
        "kv_cache_dtype": "fp8_e4m3",
        "quantization": "awq_marlin",
    }


def test_normalize_vllm_options_empty_is_defaults():
    """None and empty mappings both mean upstream/runtime defaults."""
    assert normalize_vllm_options(None) == {}
    assert normalize_vllm_options({}) == {}


@pytest.mark.parametrize(
    "values",
    [
        {"unknown": "value"},                       # unrecognized key
        {"gpu_memory_utilization": 1.5},            # > 1
        {"gpu_memory_utilization": 0.0},            # <= 0
        {"gpu_memory_utilization": True},           # bool not a number
        {"max_num_seqs": 0},                        # < 1
        {"max_num_seqs": True},                     # bool not int
        {"max_num_batched_tokens": 1_048_577},      # above cap
        {"swap_space": -1},                         # negative
        {"dtype": "fp16x"},                          # not in whitelist
        {"kv_cache_dtype": "int4"},                 # not in whitelist
        {"quantization": "awq --evil"},             # smuggled CLI text
        {"distributed_executor_backend": "slurm"},  # not in whitelist
        {"enable_prefix_caching": "yes"},           # not a real bool
        {"enforce_eager": 1},                       # int not bool
    ],
)
def test_normalize_vllm_options_rejects_unsafe_values(values):
    """Every rejected case raises ValueError; nothing reaches the command line."""
    with pytest.raises(ValueError):
        normalize_vllm_options(values)
