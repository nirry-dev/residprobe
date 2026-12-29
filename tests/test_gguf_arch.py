"""Tests for residprobe.gguf_arch pure-stdlib GGUF header parser."""

from __future__ import annotations

import io
import os
import struct
import tempfile
import unittest

from residprobe.gguf_arch import GGUFParseError, inspect_gguf, parse_gguf_header
from tests._gguf_builder import (
    TYPE_ARRAY,
    TYPE_FLOAT32,
    TYPE_STRING,
    TYPE_UINT32,
    build_gguf_bytes,
)


class TestGGUFArch(unittest.TestCase):
    def _write_temp(self, payload: bytes) -> str:
        fd, path = tempfile.mkstemp(suffix=".gguf")
        os.close(fd)
        with open(path, "wb") as fh:
            fh.write(payload)
        self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
        return path

    def test_dense_qwen3_classification(self) -> None:
        tensors = [
            ("token_embd.weight", (1024, 151936), 0, 0),
            ("output.weight", (1024, 151936), 0, 1024),
        ]
        for layer in range(3):
            p = f"blk.{layer}."
            tensors.extend(
                [
                    (p + "attn_norm.weight", (1024,), 0, 0),
                    (p + "attn_q.weight", (1024, 1024), 0, 0),
                    (p + "attn_k.weight", (1024, 256), 0, 0),
                    (p + "attn_v.weight", (1024, 256), 0, 0),
                    (p + "attn_output.weight", (1024, 1024), 0, 0),
                    (p + "ffn_norm.weight", (1024,), 0, 0),
                    (p + "ffn_gate.weight", (1024, 3072), 0, 0),
                    (p + "ffn_up.weight", (1024, 3072), 0, 0),
                    (p + "ffn_down.weight", (3072, 1024), 0, 0),
                ]
            )
        meta = [
            ("general.architecture", TYPE_STRING, "qwen3"),
            ("qwen3.block_count", TYPE_UINT32, 3),
            ("qwen3.embedding_length", TYPE_UINT32, 1024),
            ("qwen3.attention.head_count", TYPE_UINT32, 8),
            ("qwen3.attention.head_count_kv", TYPE_UINT32, 2),
            ("qwen3.attention.layer_norm_rms_epsilon", TYPE_FLOAT32, 1e-6),
        ]
        path = self._write_temp(build_gguf_bytes(meta, tensors))
        report = inspect_gguf(path)

        self.assertEqual(report.gguf_version, 3)
        self.assertEqual(report.raw_architecture, "qwen3")
        self.assertEqual(report.architecture, "dense")
        self.assertFalse(report.is_hybrid_deltanet)
        self.assertFalse(report.is_sparse_moe)
        self.assertEqual(report.layer_count, 3)
        self.assertEqual(report.hidden_dim, 1024)
        self.assertEqual(report.head_count, 8)
        self.assertEqual(report.head_count_kv, 2)
        self.assertIsNone(report.expert_count)
        for idx, layer in enumerate(report.layers):
            self.assertEqual(layer.index, idx)
            self.assertEqual(layer.attention_kind, "full_attn")
            self.assertEqual(layer.ffn_kind, "dense_ffn")
            self.assertEqual(layer.block_kinds, ("full_attn", "dense_ffn"))

    def test_hybrid_deltanet_qwen35_interleaved(self) -> None:
        # 4 layers: 0,1,2 linear_deltanet + 3 full_attn (3:1 interleaving)
        tensors = [("token_embd.weight", (2048, 32000), 0, 0)]
        for layer in range(4):
            p = f"blk.{layer}."
            if layer in (0, 1, 2):
                tensors.extend(
                    [
                        (p + "attn_qkv.weight", (2048, 4096), 0, 0),
                        (p + "ssm_conv1d.weight", (4, 4096), 0, 0),
                        (p + "ssm_a", (32,), 0, 0),
                        (p + "ssm_alpha.weight", (2048, 32), 0, 0),
                        (p + "ssm_beta.weight", (2048, 32), 0, 0),
                        (p + "ssm_norm.weight", (128,), 0, 0),
                        (p + "ssm_out.weight", (2048, 2048), 0, 0),
                    ]
                )
            else:
                tensors.extend(
                    [
                        (p + "attn_q.weight", (2048, 2048), 0, 0),
                        (p + "attn_k.weight", (2048, 512), 0, 0),
                        (p + "attn_v.weight", (2048, 512), 0, 0),
                        (p + "attn_output.weight", (2048, 2048), 0, 0),
                    ]
                )
            tensors.extend(
                [
                    (p + "ffn_gate.weight", (2048, 6144), 0, 0),
                    (p + "ffn_up.weight", (2048, 6144), 0, 0),
                    (p + "ffn_down.weight", (6144, 2048), 0, 0),
                ]
            )
        meta = [
            ("general.architecture", TYPE_STRING, "qwen35"),
            ("qwen35.block_count", TYPE_UINT32, 4),
            ("qwen35.embedding_length", TYPE_UINT32, 2048),
            ("qwen35.full_attention_interval", TYPE_UINT32, 4),
        ]
        path = self._write_temp(build_gguf_bytes(meta, tensors))
        report = inspect_gguf(path)

        self.assertEqual(report.architecture, "hybrid_deltanet")
        self.assertTrue(report.is_hybrid_deltanet)
        self.assertFalse(report.is_sparse_moe)
        self.assertEqual(report.full_attn_interval, 4)
        self.assertEqual(
            [l.attention_kind for l in report.layers],
            ["linear_deltanet", "linear_deltanet", "linear_deltanet", "full_attn"],
        )
        self.assertEqual([l.ffn_kind for l in report.layers], ["dense_ffn"] * 4)
        as_dict = report.to_dict()
        self.assertEqual(as_dict["block_kind_counts"]["linear_deltanet"], 3)
        self.assertEqual(as_dict["block_kind_counts"]["full_attn"], 1)

    def test_sparse_moe_classification(self) -> None:
        tensors = []
        for layer in range(2):
            p = f"blk.{layer}."
            tensors.extend(
                [
                    (p + "attn_q.weight", (2048, 2048), 0, 0),
                    (p + "attn_k.weight", (2048, 512), 0, 0),
                    (p + "attn_v.weight", (2048, 512), 0, 0),
                    (p + "attn_output.weight", (2048, 2048), 0, 0),
                    (p + "ffn_gate_inp.weight", (2048, 128), 0, 0),
                    (p + "ffn_gate_exps.weight", (2048, 512, 128), 0, 0),
                    (p + "ffn_up_exps.weight", (2048, 512, 128), 0, 0),
                    (p + "ffn_down_exps.weight", (512, 2048, 128), 0, 0),
                ]
            )
        meta = [
            ("general.architecture", TYPE_STRING, "qwen3moe"),
            ("qwen3moe.block_count", TYPE_UINT32, 2),
            ("qwen3moe.embedding_length", TYPE_UINT32, 2048),
            ("qwen3moe.expert_count", TYPE_UINT32, 128),
            ("qwen3moe.expert_used_count", TYPE_UINT32, 8),
        ]
        report = inspect_gguf(io.BytesIO(build_gguf_bytes(meta, tensors)))

        self.assertEqual(report.architecture, "sparse_moe")
        self.assertFalse(report.is_hybrid_deltanet)
        self.assertTrue(report.is_sparse_moe)
        self.assertEqual(report.expert_count, 128)
        self.assertEqual(report.expert_used_count, 8)
        for layer in report.layers:
            self.assertEqual(layer.block_kinds, ("full_attn", "moe_ffn"))

    def test_hybrid_deltanet_plus_moe_qwen4_style(self) -> None:
        tensors = []
        for layer in range(4):
            p = f"blk.{layer}."
            if layer != 3:
                tensors.append((p + "ssm_conv1d.weight", (4, 2048), 0, 0))
            else:
                tensors.append((p + "attn_q.weight", (2048, 2048), 0, 0))
            tensors.extend(
                [
                    (p + "ffn_gate_inp.weight", (2048, 256), 0, 0),
                    (p + "ffn_gate_exps.weight", (2048, 512, 256), 0, 0),
                ]
            )
        meta = [
            ("general.architecture", TYPE_STRING, "qwen4"),
            ("qwen4.block_count", TYPE_UINT32, 4),
            ("qwen4.embedding_length", TYPE_UINT32, 2048),
            ("qwen4.expert_count", TYPE_UINT32, 256),
            ("qwen4.expert_used_count", TYPE_UINT32, 8),
            ("qwen4.full_attention_interval", TYPE_UINT32, 4),
        ]
        report = inspect_gguf(io.BytesIO(build_gguf_bytes(meta, tensors)))
        self.assertEqual(report.architecture, "hybrid_deltanet_moe")
        self.assertTrue(report.is_hybrid_deltanet)
        self.assertTrue(report.is_sparse_moe)
        self.assertEqual(report.expert_count, 256)
        self.assertEqual(report.expert_used_count, 8)
        self.assertEqual(report.layers[0].block_kinds, ("linear_deltanet", "moe_ffn"))
        self.assertEqual(report.layers[3].block_kinds, ("full_attn", "moe_ffn"))

    def test_large_array_skipped_cleanly(self) -> None:
        big_tokens = [0] * 600  # > _MAX_ARRAY_KEEP (512)
        meta = [
            ("general.architecture", TYPE_STRING, "qwen3"),
            ("qwen3.block_count", TYPE_UINT32, 1),
            ("tokenizer.ggml.token_type", TYPE_ARRAY, (TYPE_UINT32, big_tokens)),
        ]
        ver, parsed_meta, _ = parse_gguf_header(io.BytesIO(build_gguf_bytes(meta, ())))
        self.assertEqual(ver, 3)
        self.assertIsNone(parsed_meta["tokenizer.ggml.token_type"])
        self.assertEqual(parsed_meta["qwen3.block_count"], 1)

    def test_invalid_magic_rejected(self) -> None:
        raw = build_gguf_bytes([("general.architecture", TYPE_STRING, "qwen3")], magic=b"NOPE")
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(raw))

    def test_unsupported_version_rejected(self) -> None:
        raw = build_gguf_bytes([("general.architecture", TYPE_STRING, "qwen3")], version=99)
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(raw))

    def test_truncated_header_rejected(self) -> None:
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(b"GGUF\x03\x00"))

    def test_missing_architecture_metadata_rejected(self) -> None:
        raw = build_gguf_bytes([("qwen3.block_count", TYPE_UINT32, 2)])
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(raw))

    def test_bad_metadata_type_rejected(self) -> None:
        # Manually build a KV entry with unsupported type id 999.
        key = b"general.architecture"
        raw = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key))
            + key
            + struct.pack("<I", 999)
        )
        with self.assertRaises(GGUFParseError):
            parse_gguf_header(io.BytesIO(raw))

    def test_metadata_layer_types_fallback(self) -> None:
        meta = [
            ("general.architecture", TYPE_STRING, "custom_hybrid"),
            ("custom_hybrid.block_count", TYPE_UINT32, 3),
            ("custom_hybrid.attention.layer_types", TYPE_ARRAY, (TYPE_STRING, ["linear", "full", "linear"])),
        ]
        report = inspect_gguf(io.BytesIO(build_gguf_bytes(meta)))
        self.assertEqual(report.architecture, "hybrid_deltanet")
        self.assertEqual(
            [l.attention_kind for l in report.layers],
            ["linear_deltanet", "full_attn", "linear_deltanet"],
        )

    def test_split_continuation_shard_classified_sparsely(self) -> None:
        meta = [
            ("split.no", TYPE_UINT32, 1),
            ("split.count", TYPE_UINT32, 3),
            ("split.tensors.count", TYPE_UINT32, 4),
        ]
        tensors = [
            ("blk.36.ffn_gate_exps.weight", (2048, 512, 128), 0, 0),
            ("blk.36.ffn_up_exps.weight", (2048, 512, 128), 0, 0),
            ("blk.37.ssm_conv1d.weight", (4, 2048), 0, 0),
            ("blk.37.ffn_down_exps.weight", (512, 2048, 128), 0, 0),
        ]
        report = inspect_gguf(io.BytesIO(build_gguf_bytes(meta, tensors)))
        self.assertEqual(report.raw_architecture, "split_shard")
        self.assertEqual(report.architecture, "split_shard")
        self.assertTrue(report.is_split_shard)
        self.assertEqual(report.split_index, 1)
        self.assertEqual(report.split_count, 3)
        self.assertTrue(report.is_sparse_moe)
        self.assertTrue(report.is_hybrid_deltanet)
        self.assertEqual(report.layer_count, 2)
        self.assertEqual([layer.index for layer in report.layers], [36, 37])
        self.assertEqual(report.layers[0].ffn_kind, "moe_ffn")
        self.assertEqual(report.layers[1].attention_kind, "linear_deltanet")

    def test_headerless_non_llm_diffusion_gguf_classified(self) -> None:
        tensors = [
            ("double_blocks.0.img_attn.proj.weight", (3072, 3072), 0, 0),
            ("double_blocks.0.img_mlp.0.weight", (3072, 12288), 0, 0),
        ]
        report = inspect_gguf(io.BytesIO(build_gguf_bytes([], tensors)))
        self.assertEqual(report.raw_architecture, "non_llm")
        self.assertEqual(report.architecture, "non_llm")
        self.assertFalse(report.is_split_shard)
        self.assertFalse(report.is_hybrid_deltanet)
        self.assertFalse(report.is_sparse_moe)
        self.assertEqual(report.layer_count, 0)
        self.assertEqual(report.layers, ())
        self.assertEqual(report.tensor_count, 2)
        d = report.to_dict()
        self.assertEqual(d["architecture"], "non_llm")
        self.assertFalse(d["is_split_shard"])

    def test_non_seekable_stream_skips_large_array_and_string(self) -> None:
        class _NonSeekableBytesIO(io.RawIOBase):
            def __init__(self, data: bytes) -> None:
                self._buf = io.BytesIO(data)

            def readable(self) -> bool:
                return True

            def seekable(self) -> bool:
                return False

            def read(self, size: int = -1) -> bytes:
                return self._buf.read(size)

        big_tokens = [0] * 600
        big_strings = ["tok"] * 520
        meta = [
            ("general.architecture", TYPE_STRING, "qwen3"),
            ("qwen3.block_count", TYPE_UINT32, 1),
            ("tokenizer.ggml.token_type", TYPE_ARRAY, (TYPE_UINT32, big_tokens)),
            ("tokenizer.ggml.tokens", TYPE_ARRAY, (TYPE_STRING, big_strings)),
        ]
        raw = build_gguf_bytes(meta, ())
        ver, parsed_meta, _ = parse_gguf_header(_NonSeekableBytesIO(raw))
        self.assertEqual(ver, 3)
        self.assertIsNone(parsed_meta["tokenizer.ggml.token_type"])
        self.assertIsNone(parsed_meta["tokenizer.ggml.tokens"])

    def test_truncated_skipped_string_rejected(self) -> None:
        # Build a large string array (count > 512) whose first element claims 100 bytes
        # but hits EOF immediately.
        key = b"tokenizer.ggml.tokens"
        raw = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(key))
            + key
            + struct.pack("<IIQ", TYPE_ARRAY, TYPE_STRING, 600)
            + struct.pack("<Q", 100)
            + b"short"
        )
        with self.assertRaises(GGUFParseError):
            parse_gguf_header(io.BytesIO(raw))

    def test_excessive_layer_count_rejected(self) -> None:
        meta = [
            ("general.architecture", TYPE_STRING, "qwen3"),
            ("qwen3.block_count", TYPE_UINT32, 100_001),
        ]
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(build_gguf_bytes(meta)))

        tensors = [("blk.100000.attn_q.weight", (8, 8), 0, 0)]
        meta_small = [("general.architecture", TYPE_STRING, "qwen3")]
        with self.assertRaises(GGUFParseError):
            inspect_gguf(io.BytesIO(build_gguf_bytes(meta_small, tensors)))


if __name__ == "__main__":
    unittest.main()
