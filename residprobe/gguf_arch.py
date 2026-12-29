"""Pure-stdlib GGUF v2/v3 header parser and architecture classifier.

Classifies dense transformers, hybrid Gated-DeltaNet / linear-attention models
(e.g. Qwen3.5 / Qwen3.8 / Qwen4 recurrent + attention interleaving), and sparse
mixture-of-experts (MoE) models (e.g. Qwen4-35B-A3B), reporting per-layer block
kinds, layer count, hidden dimension, and expert counts without reading tensor
payloads or importing third-party dependencies.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value type IDs (little-endian uint32).
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<?", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}

# Defensive caps so malformed headers cannot exhaust memory.
_MAX_STRING_BYTES = 16 * 1024 * 1024
_MAX_ARRAY_KEEP = 512
_MAX_ARRAY_ELEMENTS = 16 * 1024 * 1024
_MAX_TENSOR_DIMS = 16
_MAX_HEADER_COUNT = 2_000_000
_MAX_LAYERS = 100_000

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

_DELTANET_MARKERS = (
    "ssm_",
    "deltanet",
    "delta_net",
    "gated_delta",
    "linear_attn",
    "shortconv",
    "recurrent",
)

_FULL_ATTN_MARKERS = (
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_qk",
)

_MOE_MARKERS = (
    "_exps.",
    "ffn_gate_inp",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_inp_shexp",
    "ffn_gate_shexp",
    "exp_probs_b",
    "router",
    "experts",
    "moe.",
)

_DENSE_FFN_MARKERS = (
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)

_DELTANET_ARCH_HINTS = (
    "qwen35",
    "qwen38",
    "qwen3next",
    "qwen4",
    "deltanet",
    "gated_delta",
    "mamba",
    "rwkv",
    "hyena",
    "jamba",
)


class GGUFParseError(ValueError):
    """Raised when a GGUF file header is malformed, truncated, or unsupported."""


@dataclass(frozen=True)
class LayerInfo:
    """Classified block structure for a single transformer layer."""

    index: int
    attention_kind: str
    ffn_kind: str
    tensor_names: Tuple[str, ...] = ()

    @property
    def block_kinds(self) -> Tuple[str, str]:
        return (self.attention_kind, self.ffn_kind)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "attention_kind": self.attention_kind,
            "ffn_kind": self.ffn_kind,
            "block_kinds": [self.attention_kind, self.ffn_kind],
            "tensor_count": len(self.tensor_names),
        }


@dataclass(frozen=True)
class GGUFArchitectureReport:
    """Summary of a GGUF model's architecture and per-layer block layout."""

    path: str
    gguf_version: int
    raw_architecture: str
    architecture: str
    is_hybrid_deltanet: bool
    is_sparse_moe: bool
    layer_count: int
    hidden_dim: Optional[int]
    expert_count: Optional[int]
    expert_used_count: Optional[int]
    full_attn_interval: Optional[int]
    head_count: Optional[int]
    head_count_kv: Optional[int]
    tensor_count: int
    layers: Tuple[LayerInfo, ...]
    metadata_keys: Tuple[str, ...]
    is_split_shard: bool = False
    split_index: Optional[int] = None
    split_count: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "gguf_version": self.gguf_version,
            "raw_architecture": self.raw_architecture,
            "architecture": self.architecture,
            "is_hybrid_deltanet": self.is_hybrid_deltanet,
            "is_sparse_moe": self.is_sparse_moe,
            "layer_count": self.layer_count,
            "hidden_dim": self.hidden_dim,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "full_attn_interval": self.full_attn_interval,
            "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "tensor_count": self.tensor_count,
            "block_kind_counts": self._block_kind_counts(),
            "layers": [layer.to_dict() for layer in self.layers],
            "metadata_keys": list(self.metadata_keys),
            "is_split_shard": self.is_split_shard,
            "split_index": self.split_index,
            "split_count": self.split_count,
        }

    def _block_kind_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for layer in self.layers:
            for kind in layer.block_kinds:
                counts[kind] = counts.get(kind, 0) + 1
        return counts


def _read_exact(stream: BinaryIO, n: int, context: str) -> bytes:
    if n < 0:
        raise GGUFParseError(f"Negative read length for {context}: {n}")
    data = stream.read(n)
    if len(data) != n:
        raise GGUFParseError(
            f"Unexpected EOF while reading {context} (needed {n} bytes, got {len(data)})"
        )
    return data


def _read_u32(stream: BinaryIO, context: str) -> int:
    return int(struct.unpack("<I", _read_exact(stream, 4, context))[0])


def _read_u64(stream: BinaryIO, context: str) -> int:
    return int(struct.unpack("<Q", _read_exact(stream, 8, context))[0])


def _read_string(stream: BinaryIO, context: str, *, keep: bool = True) -> str:
    length = _read_u64(stream, f"{context} length")
    if length > _MAX_STRING_BYTES:
        raise GGUFParseError(f"String length too large for {context}: {length}")
    raw = _read_exact(stream, length, context)
    if not keep:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFParseError(f"Invalid UTF-8 in {context}: {exc}") from exc


def _discard_bytes(stream: BinaryIO, length: int, context: str) -> None:
    """Advance *stream* by *length* bytes, verifying EOF bounds on all streams."""
    if length < 0:
        raise GGUFParseError(f"Negative skip length for {context}: {length}")
    if length == 0:
        return
    if stream.seekable():
        pos = stream.tell()
        end = stream.seek(0, os.SEEK_END)
        if pos + length > end:
            raise GGUFParseError(
                f"Unexpected EOF skipping {context} (needed {length} bytes)"
            )
        stream.seek(pos + length, os.SEEK_SET)
        return
    remaining = length
    chunk_size = 65536
    while remaining > 0:
        chunk = stream.read(min(remaining, chunk_size))
        if not chunk:
            raise GGUFParseError(
                f"Unexpected EOF skipping {context} (needed {length} bytes, {remaining} remaining)"
            )
        remaining -= len(chunk)


def _skip_value(stream: BinaryIO, vtype: int, key: str, depth: int) -> None:
    """Skips a metadata value without retaining large payloads in memory."""
    if depth > 4:
        raise GGUFParseError(f"Metadata array nesting too deep for {key!r}")
    if vtype in _SCALAR_FMT:
        _, size = _SCALAR_FMT[vtype]
        _read_exact(stream, size, f"metadata[{key}]")
        return
    if vtype == _TYPE_STRING:
        length = _read_u64(stream, f"metadata[{key}] string length")
        if length > _MAX_STRING_BYTES:
            raise GGUFParseError(f"String too large in metadata[{key}]: {length}")
        _discard_bytes(stream, length, f"string metadata[{key}]")
        return
    if vtype == _TYPE_ARRAY:
        elem_type = _read_u32(stream, f"metadata[{key}] array elem type")
        count = _read_u64(stream, f"metadata[{key}] array count")
        if count > _MAX_ARRAY_ELEMENTS:
            raise GGUFParseError(f"Array count too large in metadata[{key}]: {count}")
        if elem_type in _SCALAR_FMT:
            _, size = _SCALAR_FMT[elem_type]
            _discard_bytes(stream, count * size, f"array metadata[{key}]")
            return
        for _ in range(count):
            _skip_value(stream, elem_type, key, depth + 1)
        return
    raise GGUFParseError(f"Unsupported GGUF metadata type {vtype} for key {key!r}")


def _read_value(stream: BinaryIO, vtype: int, key: str, depth: int = 0) -> Any:
    if depth > 4:
        raise GGUFParseError(f"Metadata array nesting too deep for {key!r}")
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(stream, size, f"metadata[{key}]"))[0]
    if vtype == _TYPE_STRING:
        return _read_string(stream, f"metadata[{key}]", keep=True)
    if vtype == _TYPE_ARRAY:
        elem_type = _read_u32(stream, f"metadata[{key}] array elem type")
        count = _read_u64(stream, f"metadata[{key}] array count")
        if count > _MAX_ARRAY_ELEMENTS:
            raise GGUFParseError(f"Array count too large in metadata[{key}]: {count}")
        if count > _MAX_ARRAY_KEEP:
            # Avoid holding large vocabularies/merges in RAM.
            if elem_type in _SCALAR_FMT:
                _, size = _SCALAR_FMT[elem_type]
                _discard_bytes(stream, count * size, f"large array metadata[{key}]")
            else:
                for _ in range(count):
                    _skip_value(stream, elem_type, key, depth + 1)
            return None
        return [_read_value(stream, elem_type, key, depth + 1) for _ in range(count)]
    raise GGUFParseError(f"Unsupported GGUF metadata type {vtype} for key {key!r}")


def parse_gguf_header(
    source: Union[str, os.PathLike[str], BinaryIO],
) -> Tuple[int, Dict[str, Any], List[Tuple[str, Tuple[int, ...], int, int]]]:
    """Reads version, metadata KV dict, and tensor directory from a GGUF header.

    Large metadata arrays (for example ``tokenizer.ggml.tokens``) are validated
    and skipped with value ``None`` so inspecting large GGUF files stays fast
    and lightweight.

    Returns ``(version, metadata, tensors)`` where each tensor entry is
    ``(name, dims, tensor_type, offset)``.
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fh:
            return _parse_stream(fh)
    return _parse_stream(source)


def _parse_stream(
    stream: BinaryIO,
) -> Tuple[int, Dict[str, Any], List[Tuple[str, Tuple[int, ...], int, int]]]:
    magic = _read_exact(stream, 4, "magic")
    if magic != GGUF_MAGIC:
        raise GGUFParseError(f"Invalid GGUF magic bytes: {magic!r} (expected {GGUF_MAGIC!r})")

    version = _read_u32(stream, "version")
    if version not in SUPPORTED_VERSIONS:
        raise GGUFParseError(
            f"Unsupported GGUF version {version} (supported: {SUPPORTED_VERSIONS})"
        )

    tensor_count = _read_u64(stream, "tensor_count")
    kv_count = _read_u64(stream, "kv_count")
    if tensor_count > _MAX_HEADER_COUNT:
        raise GGUFParseError(f"Tensor count exceeds safety limit: {tensor_count}")
    if kv_count > _MAX_HEADER_COUNT:
        raise GGUFParseError(f"Metadata KV count exceeds safety limit: {kv_count}")

    metadata: Dict[str, Any] = {}
    for idx in range(kv_count):
        key = _read_string(stream, f"metadata key #{idx}", keep=True)
        vtype = _read_u32(stream, f"metadata[{key}] value type")
        value = _read_value(stream, vtype, key)
        metadata[key] = value

    tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for idx in range(tensor_count):
        name = _read_string(stream, f"tensor[{idx}] name", keep=True)
        n_dims = _read_u32(stream, f"tensor[{name}] n_dims")
        if n_dims > _MAX_TENSOR_DIMS:
            raise GGUFParseError(f"Tensor {name!r} has excessive n_dims={n_dims}")
        dims = tuple(_read_u64(stream, f"tensor[{name}] dim[{d}]") for d in range(n_dims))
        tensor_type = _read_u32(stream, f"tensor[{name}] type")
        offset = _read_u64(stream, f"tensor[{name}] offset")
        tensors.append((name, dims, tensor_type, offset))

    return version, metadata, tensors


def _as_optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def _meta_get(metadata: Dict[str, Any], raw_arch: str, *suffixes: str) -> Any:
    for suffix in suffixes:
        key = f"{raw_arch}.{suffix}" if raw_arch else suffix
        if key in metadata and metadata[key] is not None:
            return metadata[key]
    return None


def _classify_layer_attention(
    index: int,
    suffixes: Sequence[str],
    layer_types_meta: Optional[Sequence[Any]],
    full_attn_interval: Optional[int],
    raw_arch_low: str,
) -> str:
    lower_names = [s.lower() for s in suffixes]
    has_deltanet = any(
        any(marker in name for marker in _DELTANET_MARKERS) for name in lower_names
    )
    has_full_attn = any(
        name in _FULL_ATTN_MARKERS or name.startswith("attn_q.") or name.startswith("attn_k.")
        for name in lower_names
    )

    if has_deltanet:
        return "linear_deltanet"
    if has_full_attn:
        return "full_attn"

    if layer_types_meta is not None and index < len(layer_types_meta):
        entry = str(layer_types_meta[index]).lower()
        if any(tok in entry for tok in ("linear", "delta", "ssm", "recurrent")):
            return "linear_deltanet"
        if any(tok in entry for tok in ("full", "attn", "attention")):
            return "full_attn"

    if full_attn_interval is not None and full_attn_interval > 1:
        if (index + 1) % full_attn_interval == 0:
            return "full_attn"
        return "linear_deltanet"

    if any(hint in raw_arch_low for hint in ("deltanet", "gated_delta", "mamba")):
        return "linear_deltanet"
    return "full_attn"


def _classify_layer_ffn(
    suffixes: Sequence[str],
    expert_count: Optional[int],
    raw_arch_low: str,
) -> str:
    lower_names = [s.lower() for s in suffixes]
    has_moe = any(any(marker in name for marker in _MOE_MARKERS) for name in lower_names)
    if has_moe:
        return "moe_ffn"
    has_dense = any(
        name in _DENSE_FFN_MARKERS or name.startswith(("ffn_gate.", "ffn_up.", "ffn_down."))
        for name in lower_names
    )
    if has_dense:
        return "dense_ffn"
    if (expert_count is not None and expert_count > 1) or "moe" in raw_arch_low:
        return "moe_ffn"
    return "dense_ffn"


def inspect_gguf(
    source: Union[str, os.PathLike[str], BinaryIO],
    *,
    display_path: Optional[str] = None,
) -> GGUFArchitectureReport:
    """Inspects a GGUF file and classifies its architecture and per-layer blocks."""
    path_str = display_path if display_path is not None else (
        os.fspath(source) if isinstance(source, (str, os.PathLike)) else "<stream>"
    )
    version, metadata, tensors = parse_gguf_header(source)

    layer_tensors: Dict[int, List[str]] = {}
    for name, _dims, _ttype, _offset in tensors:
        match = _BLK_RE.match(name)
        if match:
            idx = int(match.group(1))
            layer_tensors.setdefault(idx, []).append(match.group(2))

    split_index = _as_optional_int(metadata.get("split.no"))
    split_count = _as_optional_int(metadata.get("split.count"))
    has_split_meta = split_index is not None or split_count is not None

    raw_arch_val = metadata.get("general.architecture")
    has_raw_arch = isinstance(raw_arch_val, str) and bool(raw_arch_val.strip())

    if not has_raw_arch:
        if has_split_meta:
            raw_arch = "split_shard"
            raw_arch_low = raw_arch
            layers: List[LayerInfo] = []
            for idx in sorted(layer_tensors.keys()):
                suffixes = tuple(sorted(layer_tensors[idx]))
                attn_kind = _classify_layer_attention(
                    idx, suffixes, None, None, raw_arch_low
                )
                ffn_kind = _classify_layer_ffn(suffixes, None, raw_arch_low)
                layers.append(
                    LayerInfo(
                        index=idx,
                        attention_kind=attn_kind,
                        ffn_kind=ffn_kind,
                        tensor_names=suffixes,
                    )
                )
            has_deltanet = any(layer.attention_kind == "linear_deltanet" for layer in layers)
            has_moe = any(layer.ffn_kind == "moe_ffn" for layer in layers)
            return GGUFArchitectureReport(
                path=path_str,
                gguf_version=version,
                raw_architecture=raw_arch,
                architecture="split_shard",
                is_hybrid_deltanet=has_deltanet,
                is_sparse_moe=has_moe,
                layer_count=len(layers),
                hidden_dim=None,
                expert_count=None,
                expert_used_count=None,
                full_attn_interval=None,
                head_count=None,
                head_count_kv=None,
                tensor_count=len(tensors),
                layers=tuple(layers),
                metadata_keys=tuple(sorted(metadata.keys())),
                is_split_shard=True,
                split_index=split_index,
                split_count=split_count,
            )

        if len(metadata) == 0 and len(tensors) > 0 and not layer_tensors:
            return GGUFArchitectureReport(
                path=path_str,
                gguf_version=version,
                raw_architecture="non_llm",
                architecture="non_llm",
                is_hybrid_deltanet=False,
                is_sparse_moe=False,
                layer_count=0,
                hidden_dim=None,
                expert_count=None,
                expert_used_count=None,
                full_attn_interval=None,
                head_count=None,
                head_count_kv=None,
                tensor_count=len(tensors),
                layers=(),
                metadata_keys=(),
                is_split_shard=False,
                split_index=None,
                split_count=None,
            )

        raise GGUFParseError("Missing or invalid 'general.architecture' metadata key")

    assert isinstance(raw_arch_val, str)
    raw_arch = raw_arch_val.strip()
    raw_arch_low = raw_arch.lower()
    is_split_shard = (split_count is not None and split_count > 1) or (
        split_index is not None and split_index > 0
    )

    block_count = _as_optional_int(_meta_get(metadata, raw_arch, "block_count"))
    if block_count is not None and block_count < 0:
        raise GGUFParseError(f"Invalid negative block_count: {block_count}")
    if block_count is not None and block_count > _MAX_LAYERS:
        raise GGUFParseError(f"block_count exceeds safety limit ({_MAX_LAYERS}): {block_count}")

    if layer_tensors:
        inferred_count = max(layer_tensors.keys()) + 1
        if inferred_count > _MAX_LAYERS:
            raise GGUFParseError(
                f"Inferred layer count exceeds safety limit ({_MAX_LAYERS}): {inferred_count}"
            )
        layer_count = max(block_count or 0, inferred_count)
    else:
        layer_count = block_count or 0

    hidden_dim = _as_optional_int(_meta_get(metadata, raw_arch, "embedding_length"))
    expert_count = _as_optional_int(_meta_get(metadata, raw_arch, "expert_count"))
    expert_used_count = _as_optional_int(_meta_get(metadata, raw_arch, "expert_used_count"))
    full_attn_interval = _as_optional_int(
        _meta_get(
            metadata,
            raw_arch,
            "full_attention_interval",
            "attention.full_attention_interval",
        )
    )
    head_count = _as_optional_int(_meta_get(metadata, raw_arch, "attention.head_count"))
    head_count_kv = _as_optional_int(_meta_get(metadata, raw_arch, "attention.head_count_kv"))

    layer_types_raw = _meta_get(
        metadata,
        raw_arch,
        "attention.layer_types",
        "layer_types",
    )
    layer_types_meta = layer_types_raw if isinstance(layer_types_raw, list) else None

    layers: List[LayerInfo] = []
    for idx in range(layer_count):
        suffixes = tuple(sorted(layer_tensors.get(idx, ())))
        attn_kind = _classify_layer_attention(
            idx, suffixes, layer_types_meta, full_attn_interval, raw_arch_low
        )
        ffn_kind = _classify_layer_ffn(suffixes, expert_count, raw_arch_low)
        layers.append(
            LayerInfo(
                index=idx,
                attention_kind=attn_kind,
                ffn_kind=ffn_kind,
                tensor_names=suffixes,
            )
        )

    has_deltanet = any(layer.attention_kind == "linear_deltanet" for layer in layers)
    has_full_attn = any(layer.attention_kind == "full_attn" for layer in layers)
    has_moe = any(layer.ffn_kind == "moe_ffn" for layer in layers) or (
        expert_count is not None and expert_count > 1
    )

    is_hybrid_deltanet = has_deltanet and (
        has_full_attn
        or (full_attn_interval is not None and full_attn_interval > 1)
        or any(hint in raw_arch_low for hint in _DELTANET_ARCH_HINTS)
    )
    if has_deltanet and not is_hybrid_deltanet:
        # Pure linear/DeltaNet without full attention still uses linear_deltanet blocks.
        is_hybrid_deltanet = True
    is_sparse_moe = has_moe

    if is_hybrid_deltanet and is_sparse_moe:
        architecture = "hybrid_deltanet_moe"
    elif is_hybrid_deltanet:
        architecture = "hybrid_deltanet"
    elif is_sparse_moe:
        architecture = "sparse_moe"
    else:
        architecture = "dense"

    return GGUFArchitectureReport(
        path=path_str,
        gguf_version=version,
        raw_architecture=raw_arch,
        architecture=architecture,
        is_hybrid_deltanet=is_hybrid_deltanet,
        is_sparse_moe=is_sparse_moe,
        layer_count=layer_count,
        hidden_dim=hidden_dim,
        expert_count=expert_count,
        expert_used_count=expert_used_count,
        full_attn_interval=full_attn_interval,
        head_count=head_count,
        head_count_kv=head_count_kv,
        tensor_count=len(tensors),
        layers=tuple(layers),
        metadata_keys=tuple(sorted(metadata.keys())),
        is_split_shard=is_split_shard,
        split_index=split_index,
        split_count=split_count,
    )
