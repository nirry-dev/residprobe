"""Tests for residprobe.cli."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from residprobe import __version__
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

    def test_version_flag_and_metadata_parity(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(__version__, buf.getvalue())

        repo_root = Path(__file__).resolve().parent.parent
        pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        citation_text = (repo_root / "CITATION.cff").read_text(encoding="utf-8")
        pyproject_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject_text)
        citation_match = re.search(r'(?m)^version:\s*["\']?([^"\'\r\n]+)["\']?', citation_text)
        self.assertIsNotNone(pyproject_match)
        self.assertIsNotNone(citation_match)
        assert pyproject_match is not None and citation_match is not None
        self.assertEqual(pyproject_match.group(1), __version__)
        self.assertEqual(citation_match.group(1).strip(), __version__)


if __name__ == "__main__":
    unittest.main()
