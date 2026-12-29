"""Minimal synthetic GGUF v3 binary builder for unit tests."""

from __future__ import annotations

import struct
from typing import Any, List, Sequence, Tuple

TYPE_UINT8 = 0
TYPE_INT32 = 5
TYPE_FLOAT32 = 6
TYPE_BOOL = 7
TYPE_STRING = 8
TYPE_ARRAY = 9
TYPE_UINT32 = 4
TYPE_UINT64 = 10


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_value(vtype: int, value: Any) -> bytes:
    if vtype == TYPE_UINT8:
        return struct.pack("<B", value)
    if vtype == TYPE_UINT32:
        return struct.pack("<I", value)
    if vtype == TYPE_INT32:
        return struct.pack("<i", value)
    if vtype == TYPE_FLOAT32:
        return struct.pack("<f", value)
    if vtype == TYPE_BOOL:
        return struct.pack("<?", bool(value))
    if vtype == TYPE_UINT64:
        return struct.pack("<Q", value)
    if vtype == TYPE_STRING:
        return _pack_string(str(value))
    if vtype == TYPE_ARRAY:
        elem_type, items = value
        parts = [struct.pack("<IQ", elem_type, len(items))]
        for item in items:
            parts.append(_pack_value(elem_type, item))
        return b"".join(parts)
    raise ValueError(f"Unsupported test value type: {vtype}")


def build_gguf_bytes(
    metadata: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[Tuple[str, Sequence[int], int, int]] = (),
    *,
    version: int = 3,
    magic: bytes = b"GGUF",
) -> bytes:
    """Builds a minimal synthetic GGUF v2/v3 header with optional tensor directory."""
    parts: List[bytes] = [
        magic,
        struct.pack("<IQQ", version, len(tensors), len(metadata)),
    ]
    for key, vtype, value in metadata:
        parts.append(_pack_string(key))
        parts.append(struct.pack("<I", vtype))
        parts.append(_pack_value(vtype, value))
    for name, dims, ttype, offset in tensors:
        parts.append(_pack_string(name))
        parts.append(struct.pack("<I", len(dims)))
        for dim in dims:
            parts.append(struct.pack("<Q", dim))
        parts.append(struct.pack("<IQ", ttype, offset))
    return b"".join(parts)
