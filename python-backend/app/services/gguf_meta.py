# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Minimal, defensive GGUF header/metadata/tensor-name reader.

This module exists solely to answer one question before a llama.cpp deployment
is queued: does this GGUF carry the target model's own MTP/nextn multi-token
prediction heads? If it does, the ``draft-mtp`` speculative-decoding strategy
can reuse them and no companion drafter GGUF has to be downloaded, staged, or
budgeted for VRAM.

Scope and invariants:
  * Only the GGUF header, metadata KV pairs, and the tensor *info* table (name,
    type, shape, offset) are parsed. The weight bytes that follow the info table
    are never touched, so probing a multi-gigabyte model reads a bounded prefix
    instead of the whole object.
  * Parsing is best-effort and must never raise: a truncated buffer, an unknown
    version, or a corrupt header yields a ``GgufProbe`` with ``complete=False``
    or ``error`` set, and the caller falls back to the manual "model has an MTP
    head" checkbox rather than failing the deploy.
  * MTP detection is a heuristic on tensor *names* (``nextn``/``mtp`` tokens);
    it proves the heads are present in the file, not that this particular
    llama.cpp build will activate them.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

# GGUF magic is the four ASCII bytes "GGUF" at offset 0.
_GGUF_MAGIC = b"GGUF"
# Scalar type ids -> byte width, used to skip metadata values without decoding
# them. STRING (7) and ARRAY (8) are variable-length and handled separately.
_SCALAR_WIDTH = {
    0: 1,   # I8
    1: 2,   # I16
    2: 4,   # I32
    3: 8,   # I64
    4: 4,   # F32
    5: 8,   # F64
    6: 1,   # BOOL (v2 only)
    9: 1,   # U8
    10: 2,  # U16
    11: 4,  # U32
    12: 8,  # U64
    13: 2,  # F16 (v3)
    14: 2,  # BF16 (v3)
}
# Tensor-name tokens that mark a multi-token prediction head. Matched case
# insensitively; "nextn" is the DeepSeek/GLM/Qwen spelling and "mtp" is the
# Megatron spelling.
_MTP_TOKENS = ("nextn", "mtp")


@dataclass
class GgufProbe:
    """Result of a best-effort GGUF header/tensor-name probe.

    ``tensor_names`` holds every tensor name parsed before truncation or error;
    ``complete`` is True only when the whole info table was present in the
    buffer. ``mtp_tensor_names`` is the subset whose names contain an MTP token.
    """

    version: int = 0
    tensor_count: int = 0
    metadata_kv_count: int = 0
    tensor_names: list[str] = field(default_factory=list)
    mtp_tensor_names: list[str] = field(default_factory=list)
    complete: bool = False
    error: str = ""


def _skip_metadata_value(data: bytes, offset: int, type_id: int) -> int:
    """Advance ``offset`` past one metadata value of ``type_id``.

    Returns the offset after the value. Raises ``IndexError``/``struct.error``
    when the buffer ends mid-value; callers catch this and mark the probe
    incomplete. STRING and ARRAY values are walked by their own length headers.
    """
    if offset + 8 > len(data):
        raise IndexError("metadata value header truncated")
    if type_id == 7:  # STRING: u64 length then UTF-8 bytes
        (name_len,) = struct.unpack_from("<Q", data, offset)
        end = offset + 8 + name_len
        if end > len(data):
            raise IndexError("metadata string truncated")
        return end
    if type_id == 8:  # ARRAY: u64 count, u32 element type, then elements
        (array_len,) = struct.unpack_from("<Q", data, offset)
        element_type = struct.unpack_from("<I", data, offset + 8)[0]
        offset += 12
        if element_type == 7:
            for _ in range(array_len):
                (name_len,) = struct.unpack_from("<Q", data, offset)
                offset += 8 + name_len
                if offset > len(data):
                    raise IndexError("metadata string array truncated")
        else:
            width = _SCALAR_WIDTH.get(element_type)
            if width is None:
                raise IndexError(f"unknown array element type {element_type}")
            offset += array_len * width
            if offset > len(data):
                raise IndexError("metadata scalar array truncated")
        return offset
    width = _SCALAR_WIDTH.get(type_id)
    if width is None:
        raise IndexError(f"unknown metadata type {type_id}")
    end = offset + width
    if end > len(data):
        raise IndexError("metadata scalar truncated")
    return end


def _read_tensor_name(data: bytes, offset: int) -> tuple[str, int]:
    """Parse one tensor info entry and return its name plus the next offset.

    An entry is u64 name length, UTF-8 name, u32 type, u32 shape rank, the shape
    dimensions (u64 each), and the u64 data offset. Only the name is returned;
    the remaining fields are consumed solely to locate the following entry.

    Every advance is validated against ``len(data)`` before it is applied, so a
    buffer cut mid-entry raises ``IndexError`` instead of silently returning a
    truncated-but-"complete" parse. This matters because ``has_mtp_heads`` must
    never trust an incomplete tensor table: a head could sit past the read
    boundary, and a false "complete" would wrongly enable draft-mtp.
    """
    if offset + 8 > len(data):
        raise IndexError("tensor name length truncated")
    (name_len,) = struct.unpack_from("<Q", data, offset)
    offset += 8
    if offset + name_len > len(data):
        raise IndexError("tensor name truncated")
    name = data[offset:offset + name_len].decode("utf-8", "replace")
    offset += name_len
    if offset + 4 > len(data):
        raise IndexError("tensor type field truncated")
    offset += 4
    if offset + 4 > len(data):
        raise IndexError("tensor shape rank truncated")
    (shape_rank,) = struct.unpack_from("<I", data, offset)
    offset += 4
    if offset + shape_rank * 8 > len(data):
        raise IndexError("tensor shape dimensions truncated")
    offset += shape_rank * 8
    if offset + 8 > len(data):
        raise IndexError("tensor data offset truncated")
    offset += 8  # data offset (unused: weights are never read)
    return name, offset


def probe_gguf(data: bytes) -> GgufProbe:
    """Probe a GGUF byte buffer for its version and tensor names.

    ``data`` must start at byte 0 of the file. The function never raises: a bad
    magic, unknown version, truncated header, or buffer cut mid-entry is
    reported through ``GgufProbe.error``/``complete`` so callers can degrade to
    manual configuration. When the caller read a bounded prefix, ``complete``
    is False if the tensor info table did not fit, while ``tensor_names`` still
    carries every name parsed so far (enough for MTP detection).
    """
    probe = GgufProbe()
    if len(data) < 8:
        probe.error = "buffer shorter than GGUF header"
        return probe
    if data[:4] != _GGUF_MAGIC:
        probe.error = "missing GGUF magic"
        return probe
    probe.version = struct.unpack_from("<I", data, 4)[0]
    # Every supported layout (v2/v3/v4) reads two u64 counts at offsets 8 and
    # 16, so a usable header is 24 bytes. Refuse a shorter buffer here instead
    # of letting unpack_from raise outside the parse try/except (the module
    # contract is to never raise).
    if len(data) < 24:
        probe.error = "header truncated (need 24 bytes)"
        return probe
    # v4 swaps the two header counts; v2/v3 keep tensor_count first. v1 is a
    # legacy layout this probe does not attempt.
    if probe.version == 4:
        probe.metadata_kv_count = struct.unpack_from("<Q", data, 8)[0]
        probe.tensor_count = struct.unpack_from("<Q", data, 16)[0]
        offset = 24
    elif probe.version in (2, 3):
        probe.tensor_count = struct.unpack_from("<Q", data, 8)[0]
        probe.metadata_kv_count = struct.unpack_from("<Q", data, 16)[0]
        offset = 24
    else:
        probe.error = f"unsupported GGUF version {probe.version}"
        return probe
    try:
        for _ in range(probe.metadata_kv_count):
            (name_len,) = struct.unpack_from("<Q", data, offset)
            offset += 8 + name_len
            type_id = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            offset = _skip_metadata_value(data, offset, type_id)
        for _ in range(probe.tensor_count):
            name, offset = _read_tensor_name(data, offset)
            probe.tensor_names.append(name)
        probe.complete = True
    except (IndexError, struct.error):
        probe.complete = False
    probe.mtp_tensor_names = [
        name for name in probe.tensor_names
        if any(token in name.lower() for token in _MTP_TOKENS)
    ]
    return probe


def has_mtp_heads(probe: GgufProbe) -> bool:
    """Return whether the probe found at least one MTP/nextn tensor.

    A truncated probe (``complete=False``) is never trusted: without the full
    tensor table a head could sit past the read boundary, so the caller must
    fall back to the manual checkbox instead of assuming "no MTP".
    """
    if not probe.complete:
        return False
    return bool(probe.mtp_tensor_names)
