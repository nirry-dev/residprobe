"""Tests for residprobe.cli."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest

from residprobe.cli import main
from residprobe.recipes import build_recipe, save_recipe
from tests._gguf_builder import TYPE_STRING, TYPE_UINT32, build_gguf_bytes


class TestCLI(unittest.TestCase):
    def test_inspect_gguf_json_and_text(self) -> None:
        raw = build_gguf_bytes(
            [
                ("general.architecture", TYPE_STRING, "qwen35"),
                ("qwen35.block_count", TYPE_UINT32, 4),
                ("qwen35.embedding_length", TYPE_UINT32, 512),
                ("qwen35.full_attention_interval", TYPE_UINT32, 4),
            ],
            [
                ("blk.0.ssm_conv1d.weight", (4, 512), 0, 0),
                ("blk.1.ssm_conv1d.weight", (4, 512), 0, 0),
                ("blk.2.ssm_conv1d.weight", (4, 512), 0, 0),
                ("blk.3.attn_q.weight", (512, 512), 0, 0),
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = os.path.join(tmp, "tiny.gguf")
            with open(gguf_path, "wb") as fh:
                fh.write(raw)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["inspect-gguf", gguf_path, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["architecture"], "hybrid_deltanet")
            self.assertEqual(payload["layer_count"], 4)

            buf_text = io.StringIO()
            with contextlib.redirect_stdout(buf_text):
                rc2 = main(["inspect-gguf", gguf_path])
            self.assertEqual(rc2, 0)
            self.assertIn("hybrid_deltanet", buf_text.getvalue())

    def test_inspect_gguf_missing_file_returns_nonzero(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = main(["inspect-gguf", "nonexistent_file_xyz.gguf"])
        self.assertEqual(rc, 1)

    def test_validate_recipe_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "recipe.json")
            save_recipe(
                build_recipe([1.2, 2.3], base="m", layers_from="s", architecture="dense"),
                path,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["validate-recipe", path, "--expected-layers", "2", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])

            err = io.StringIO()
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc_bad = main(["validate-recipe", path, "--expected-layers", "5"])
            self.assertEqual(rc_bad, 1)


if __name__ == "__main__":
    unittest.main()
