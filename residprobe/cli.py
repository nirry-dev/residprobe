"""Command-line interface for residprobe."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from . import __version__
from .gguf_arch import GGUFParseError, inspect_gguf
from .recipes import validate_recipe_catalog, validate_recipe_file


def _cmd_inspect_gguf(args: argparse.Namespace) -> int:
    try:
        report = inspect_gguf(args.file)
    except (OSError, GGUFParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(f"file: {report.path}")
    print(f"gguf_version: {report.gguf_version}")
    print(f"raw_architecture: {report.raw_architecture}")
    print(f"architecture: {report.architecture}")
    print(f"layers: {report.layer_count}")
    if report.hidden_dim is not None:
        print(f"hidden_dim: {report.hidden_dim}")
    if report.expert_count is not None:
        used = report.expert_used_count if report.expert_used_count is not None else "?"
        print(f"experts: {report.expert_count} (active: {used})")
    if report.full_attn_interval is not None:
        print(f"full_attn_interval: {report.full_attn_interval}")
    print("per_layer:")
    for layer in report.layers:
        print(f"  {layer.index:>3}: {layer.attention_kind} + {layer.ffn_kind}")
    return 0


def _cmd_validate_recipe(args: argparse.Namespace) -> int:
    if args.catalog:
        cat_result = validate_recipe_catalog(
            args.recipe,
            require_contiguous=not args.allow_sparse,
        )
        if args.json:
            print(json.dumps(cat_result.to_dict(), indent=2))
        else:
            status = "OK" if cat_result.ok else "INVALID"
            print(f"{status}: {cat_result.entry_count} catalog entries")
            for warning in cat_result.warnings:
                print(f"warning: {warning}", file=sys.stderr)
            for error in cat_result.errors:
                print(f"error: {error}", file=sys.stderr)
        return 0 if cat_result.ok else 1

    result = validate_recipe_file(
        args.recipe,
        expected_layers=args.expected_layers,
        require_contiguous=not args.allow_sparse,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        status = "OK" if result.ok else "INVALID"
        print(
            f"{status}: {result.layer_count} layers "
            f"(architecture={result.architecture}, token_aggregation={result.token_aggregation})"
        )
        for warning in result.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        for error in result.errors:
            print(f"error: {error}", file=sys.stderr)
    return 0 if result.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="residprobe",
        description="Inspect GGUF architectures and validate steering-recipes.json tables.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"residprobe {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect-gguf",
        help="Inspect a GGUF file header and classify per-layer block kinds.",
    )
    p_inspect.add_argument("file", help="Path to a .gguf file")
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON output")
    p_inspect.set_defaults(func=_cmd_inspect_gguf)

    p_val = sub.add_parser(
        "validate-recipe",
        help="Validate a steering-recipes.json-compatible layerScales file.",
    )
    p_val.add_argument("recipe", help="Path to a recipe JSON file")
    p_val.add_argument(
        "--expected-layers",
        type=int,
        default=None,
        help="Require an exact number of layer entries in layerScales",
    )
    p_val.add_argument(
        "--allow-sparse",
        action="store_true",
        help="Allow non-contiguous layer indices in layerScales",
    )
    p_val.add_argument(
        "--catalog",
        action="store_true",
        help="Validate a multi-model steering-recipes.json catalog file",
    )
    p_val.add_argument("--json", action="store_true", help="Emit JSON output")
    p_val.set_defaults(func=_cmd_validate_recipe)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
