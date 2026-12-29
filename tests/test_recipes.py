"""Tests for residprobe.recipes builder and strict validator."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

from residprobe.recipes import (
    build_recipe,
    save_recipe,
    validate_recipe,
    validate_recipe_file,
)


class TestRecipes(unittest.TestCase):
    def test_build_and_validate_from_sequence(self) -> None:
        recipe = build_recipe(
            [10.12345, 20.5, 30.0],
            base="example-model-8b",
            layers_from="residprobe-test",
            architecture="dense",
        )
        self.assertEqual(
            recipe,
            {
                "base": "example-model-8b",
                "layerScales": {"0": 10.1235, "1": 20.5, "2": 30.0},
                "layersFrom": "residprobe-test",
                "architecture": "dense",
                "token_aggregation": "median_skip_token0",
            },
        )
        res = validate_recipe(recipe, expected_layers=3)
        self.assertTrue(res.ok)
        self.assertEqual(res.errors, ())
        self.assertEqual(res.layer_count, 3)
        self.assertAlmostEqual(res.min_scale or 0.0, 10.1235)
        self.assertAlmostEqual(res.max_scale or 0.0, 30.0)

    def test_build_from_unsorted_mapping(self) -> None:
        recipe = build_recipe(
            {2: 3.3, "0": 1.1, 1: 2.2},
            base="example-moe",
            layers_from="synthetic",
            architecture="sparse_moe",
        )
        self.assertEqual(list(recipe["layerScales"].keys()), ["0", "1", "2"])

    def test_rejects_missing_required_keys(self) -> None:
        res = validate_recipe({"base": "x", "layerScales": {"0": 1.0}})
        self.assertFalse(res.ok)
        self.assertTrue(any("layersFrom" in e for e in res.errors))
        self.assertTrue(any("architecture" in e for e in res.errors))
        self.assertTrue(any("token_aggregation" in e for e in res.errors))

    def test_rejects_non_positive_and_non_finite_values(self) -> None:
        for bad in (0.0, -1.5, math.nan, math.inf, True, "1.2"):
            recipe = {
                "base": "m",
                "layerScales": {"0": bad},
                "layersFrom": "s",
                "architecture": "dense",
                "token_aggregation": "median_skip_token0",
            }
            res = validate_recipe(recipe)
            self.assertFalse(res.ok, f"Expected rejection for {bad!r}")

    def test_rejects_non_contiguous_and_bad_keys(self) -> None:
        gap = {
            "base": "m",
            "layerScales": {"0": 1.0, "2": 2.0},
            "layersFrom": "s",
            "architecture": "dense",
            "token_aggregation": "median_skip_token0",
        }
        self.assertFalse(validate_recipe(gap).ok)
        self.assertTrue(validate_recipe(gap, require_contiguous=False).ok)

        leading_zero = dict(gap, layerScales={"00": 1.0})
        self.assertFalse(validate_recipe(leading_zero, require_contiguous=False).ok)

    def test_expected_layers_mismatch(self) -> None:
        recipe = build_recipe([1.0, 2.0], base="m", layers_from="s")
        self.assertFalse(validate_recipe(recipe, expected_layers=4).ok)

    def test_warns_on_unknown_architecture_and_extreme_range(self) -> None:
        recipe = build_recipe([0.01, 50.0], base="m", layers_from="s", architecture="custom_arch")
        res = validate_recipe(recipe)
        self.assertTrue(res.ok)
        self.assertEqual(len(res.warnings), 2)

    def test_build_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_recipe([], base="m", layers_from="s")
        with self.assertRaises(ValueError):
            build_recipe([1.0, -2.0], base="m", layers_from="s")
        with self.assertRaises(ValueError):
            build_recipe([1.0], base="", layers_from="s")
        with self.assertRaises(ValueError):
            build_recipe([1.0], base="m", layers_from="s", extra={"base": "override"})

    def test_save_and_validate_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "recipe.json")
            recipe = build_recipe([5.0, 6.0], base="m", layers_from="s")
            save_recipe(recipe, path)
            res = validate_recipe_file(path, expected_layers=2)
            self.assertTrue(res.ok)

            bad_path = os.path.join(tmp, "bad.json")
            with open(bad_path, "w", encoding="utf-8") as fh:
                fh.write("{not valid json")
            self.assertFalse(validate_recipe_file(bad_path).ok)
            self.assertFalse(validate_recipe_file(os.path.join(tmp, "missing.json")).ok)

    def test_validate_recipe_catalog_nirry_steering_schema(self) -> None:
        from residprobe.recipes import validate_recipe_catalog

        catalog = {
            "example-scalar.gguf": {
                "formula": "amount = dose * S / norm(W_down)",
                "layerScale": 9.5,
                "layers": [13, 14],
                "note": "calibrated scalar",
                "saved": 1793091041141,
            },
            "example-per-layer.gguf": {
                "formula": "amount = dose * S / norm(W_down)",
                "layerScale": None,
                "layers": [],
                "layerScales": {"0": 11.45, "1": 15.37},
                "layersFrom": "synthetic-measurement",
                "saved": 1793123353285,
            },
        }
        res = validate_recipe_catalog(catalog)
        self.assertTrue(res.ok, msg=str(res.errors))
        self.assertEqual(res.entry_count, 2)
        self.assertEqual(res.errors, ())

        bad_catalog = {
            "bad-scalar.gguf": {"layerScale": -1.0, "layers": [0]},
            "empty-entry.gguf": {"note": "missing both scales"},
        }
        bad_res = validate_recipe_catalog(bad_catalog)
        self.assertFalse(bad_res.ok)
        self.assertEqual(bad_res.entry_count, 2)
        self.assertGreaterEqual(len(bad_res.errors), 2)

        self.assertFalse(validate_recipe_catalog({}).ok)
        self.assertFalse(validate_recipe_catalog([]).ok)

    def test_huge_int_scale_overflow_rejected(self) -> None:
        huge = 10**400
        recipe = {
            "base": "m",
            "layerScales": {"0": huge},
            "layersFrom": "s",
            "architecture": "dense",
            "token_aggregation": "median_skip_token0",
        }
        res = validate_recipe(recipe)
        self.assertFalse(res.ok)
        self.assertTrue(any("finite" in e for e in res.errors))

        with self.assertRaises(ValueError):
            build_recipe([huge], base="m", layers_from="s")

        from residprobe.recipes import validate_recipe_catalog

        cat_res = validate_recipe_catalog({"m.gguf": {"layerScales": {"0": huge}}})
        self.assertFalse(cat_res.ok)
        cat_scalar = validate_recipe_catalog({"m.gguf": {"layerScale": huge, "layers": [0]}})
        self.assertFalse(cat_scalar.ok)

    def test_invalid_utf8_recipe_and_catalog_return_invalid_result(self) -> None:
        from residprobe.recipes import validate_recipe_catalog

        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad_utf8.json")
            with open(bad, "wb") as fh:
                fh.write(b"\xff\xfe\x00\x01")
            res = validate_recipe_file(bad)
            self.assertFalse(res.ok)
            self.assertTrue(res.errors)

            cat_res = validate_recipe_catalog(bad)
            self.assertFalse(cat_res.ok)
            self.assertTrue(cat_res.errors)


if __name__ == "__main__":
    unittest.main()
