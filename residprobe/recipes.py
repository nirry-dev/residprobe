"""Builder and validator for ``steering-recipes.json``-compatible layerScales tables.

Schema:
    {
        "base": "<model identifier>",
        "layerScales": {"0": r_0, "1": r_1, ...},
        "layersFrom": "<measurement provenance>",
        "architecture": "dense" | "hybrid_deltanet" | "sparse_moe" | "hybrid_deltanet_moe",
        "token_aggregation": "median_skip_token0"
    }
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

REQUIRED_RECIPE_KEYS: Tuple[str, ...] = (
    "base",
    "layerScales",
    "layersFrom",
    "architecture",
    "token_aggregation",
)

KNOWN_ARCHITECTURES: Tuple[str, ...] = (
    "dense",
    "hybrid_deltanet",
    "sparse_moe",
    "hybrid_deltanet_moe",
)

_CANONICAL_INT_RE = re.compile(r"^(0|[1-9][0-9]*)$")


@dataclass(frozen=True)
class RecipeValidationResult:
    """Structured result returned by :func:`validate_recipe`."""

    ok: bool
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]
    layer_count: int
    architecture: Optional[str]
    token_aggregation: Optional[str]
    min_scale: Optional[float]
    max_scale: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "layer_count": self.layer_count,
            "architecture": self.architecture,
            "token_aggregation": self.token_aggregation,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
        }


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def build_recipe(
    layer_norms: Union[Mapping[Union[int, str], float], Sequence[float]],
    *,
    base: str,
    layers_from: str,
    architecture: str = "dense",
    token_aggregation: str = "median_skip_token0",
    decimals: int = 4,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds a validated ``steering-recipes.json``-compatible recipe dict."""
    if not isinstance(base, str) or not base.strip():
        raise ValueError("base must be a non-empty string")
    if not isinstance(layers_from, str) or not layers_from.strip():
        raise ValueError("layers_from must be a non-empty string")
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError("architecture must be a non-empty string")
    if not isinstance(token_aggregation, str) or not token_aggregation.strip():
        raise ValueError("token_aggregation must be a non-empty string")
    if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0 or decimals > 12:
        raise ValueError("decimals must be an integer between 0 and 12")

    indexed: Dict[int, float] = {}
    if isinstance(layer_norms, Mapping):
        for raw_key, raw_val in layer_norms.items():
            if isinstance(raw_key, bool):
                raise ValueError(f"Invalid layer key: {raw_key!r}")
            if isinstance(raw_key, int):
                idx = raw_key
            elif isinstance(raw_key, str) and _CANONICAL_INT_RE.match(raw_key):
                idx = int(raw_key)
            else:
                raise ValueError(f"Invalid layer key: {raw_key!r}")
            if idx < 0:
                raise ValueError(f"Layer index must be non-negative: {idx}")
            if not _is_real_number(raw_val) or not math.isfinite(float(raw_val)):
                raise ValueError(f"Layer {idx} scale must be a finite number, got {raw_val!r}")
            val = float(raw_val)
            if val <= 0.0:
                raise ValueError(f"Layer {idx} scale must be > 0, got {val!r}")
            indexed[idx] = round(val, decimals)
    elif isinstance(layer_norms, Sequence) and not isinstance(layer_norms, (str, bytes)):
        for idx, raw_val in enumerate(layer_norms):
            if not _is_real_number(raw_val) or not math.isfinite(float(raw_val)):
                raise ValueError(f"Layer {idx} scale must be a finite number, got {raw_val!r}")
            val = float(raw_val)
            if val <= 0.0:
                raise ValueError(f"Layer {idx} scale must be > 0, got {val!r}")
            indexed[idx] = round(val, decimals)
    else:
        raise TypeError("layer_norms must be a mapping or sequence of numbers")

    if not indexed:
        raise ValueError("layer_norms must not be empty")

    layer_scales = {str(idx): indexed[idx] for idx in sorted(indexed)}
    recipe: Dict[str, Any] = {
        "base": base.strip(),
        "layerScales": layer_scales,
        "layersFrom": layers_from.strip(),
        "architecture": architecture.strip(),
        "token_aggregation": token_aggregation.strip(),
    }
    if extra:
        for key, value in extra.items():
            if key in recipe:
                raise ValueError(f"extra field {key!r} conflicts with required recipe field")
            recipe[key] = value

    result = validate_recipe(recipe, require_contiguous=False)
    if not result.ok:
        raise ValueError("; ".join(result.errors))
    return recipe


def validate_recipe(
    recipe: Any,
    *,
    expected_layers: Optional[int] = None,
    require_contiguous: bool = True,
    allow_non_positive: bool = False,
) -> RecipeValidationResult:
    """Validates a steering recipe dictionary and returns structured diagnostics."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(recipe, Mapping):
        return RecipeValidationResult(
            ok=False,
            errors=("recipe must be a JSON object",),
            warnings=(),
            layer_count=0,
            architecture=None,
            token_aggregation=None,
            min_scale=None,
            max_scale=None,
        )

    for key in REQUIRED_RECIPE_KEYS:
        if key not in recipe:
            errors.append(f"missing required key: {key!r}")

    for str_key in ("base", "layersFrom", "architecture", "token_aggregation"):
        if str_key in recipe:
            val = recipe[str_key]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{str_key!r} must be a non-empty string")

    arch = recipe.get("architecture") if isinstance(recipe.get("architecture"), str) else None
    if arch is not None and arch.strip() and arch.strip() not in KNOWN_ARCHITECTURES:
        warnings.append(
            f"architecture {arch!r} is not in canonical set {list(KNOWN_ARCHITECTURES)}"
        )

    token_agg = (
        recipe.get("token_aggregation")
        if isinstance(recipe.get("token_aggregation"), str)
        else None
    )

    scales = recipe.get("layerScales")
    parsed_indices: list[int] = []
    parsed_values: list[float] = []
    if "layerScales" in recipe:
        if not isinstance(scales, Mapping):
            errors.append("'layerScales' must be a JSON object mapping layer index strings to floats")
        elif not scales:
            errors.append("'layerScales' must not be empty")
        else:
            for k, v in scales.items():
                if not isinstance(k, str) or not _CANONICAL_INT_RE.match(k):
                    errors.append(f"invalid layerScales key {k!r} (expected canonical integer string)")
                    continue
                idx = int(k)
                parsed_indices.append(idx)
                if not _is_real_number(v):
                    errors.append(f"layerScales[{k!r}] must be a number, got {type(v).__name__}")
                    continue
                fv = float(v)
                if not math.isfinite(fv):
                    errors.append(f"layerScales[{k!r}] must be finite, got {v!r}")
                    continue
                if not allow_non_positive and fv <= 0.0:
                    errors.append(f"layerScales[{k!r}] must be > 0, got {fv!r}")
                    continue
                parsed_values.append(fv)

            if require_contiguous and parsed_indices:
                sorted_idx = sorted(parsed_indices)
                expected = list(range(len(sorted_idx)))
                if sorted_idx != expected:
                    errors.append(
                        f"layerScales keys must be contiguous 0..{len(sorted_idx) - 1}, got {sorted_idx}"
                    )

            if expected_layers is not None and len(scales) != expected_layers:
                errors.append(
                    f"expected {expected_layers} layers in layerScales, got {len(scales)}"
                )

    min_scale = min(parsed_values) if parsed_values else None
    max_scale = max(parsed_values) if parsed_values else None
    if min_scale is not None and max_scale is not None and max_scale > 0 and min_scale > 0:
        if max_scale / min_scale > 1000.0:
            warnings.append(
                f"extreme layer scale dynamic range ({min_scale:.4g} .. {max_scale:.4g})"
            )

    return RecipeValidationResult(
        ok=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        layer_count=len(scales) if isinstance(scales, Mapping) else 0,
        architecture=arch.strip() if arch is not None and arch.strip() else None,
        token_aggregation=token_agg.strip() if token_agg is not None and token_agg.strip() else None,
        min_scale=min_scale,
        max_scale=max_scale,
    )


def load_recipe(path: Union[str, os.PathLike[str]]) -> Any:
    """Loads a recipe JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_recipe(recipe: Mapping[str, Any], path: Union[str, os.PathLike[str]]) -> None:
    """Validates and writes a recipe JSON file with UTF-8 encoding."""
    result = validate_recipe(recipe, require_contiguous=False)
    if not result.ok:
        raise ValueError("Cannot save invalid recipe: " + "; ".join(result.errors))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(recipe), fh, indent=2)
        fh.write("\n")


def validate_recipe_file(
    path: Union[str, os.PathLike[str]],
    *,
    expected_layers: Optional[int] = None,
    require_contiguous: bool = True,
    allow_non_positive: bool = False,
) -> RecipeValidationResult:
    """Loads and validates a recipe JSON file, capturing I/O and JSON errors cleanly."""
    try:
        data = load_recipe(path)
    except OSError as exc:
        return RecipeValidationResult(
            ok=False,
            errors=(f"failed to read recipe file: {exc}",),
            warnings=(),
            layer_count=0,
            architecture=None,
            token_aggregation=None,
            min_scale=None,
            max_scale=None,
        )
    except json.JSONDecodeError as exc:
        return RecipeValidationResult(
            ok=False,
            errors=(f"invalid JSON in recipe file: {exc}",),
            warnings=(),
            layer_count=0,
            architecture=None,
            token_aggregation=None,
            min_scale=None,
            max_scale=None,
        )
    return validate_recipe(
        data,
        expected_layers=expected_layers,
        require_contiguous=require_contiguous,
        allow_non_positive=allow_non_positive,
    )
