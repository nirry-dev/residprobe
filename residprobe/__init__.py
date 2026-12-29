"""residprobe — GGUF architecture inspector & residual-stream hook extractor."""

from __future__ import annotations

from .gguf_arch import (
    GGUFArchitectureReport,
    GGUFParseError,
    LayerInfo,
    inspect_gguf,
    parse_gguf_header,
)
from .recipes import (
    CatalogValidationResult,
    KNOWN_ARCHITECTURES,
    REQUIRED_RECIPE_KEYS,
    RecipeValidationResult,
    build_recipe,
    load_recipe,
    save_recipe,
    validate_recipe,
    validate_recipe_catalog,
    validate_recipe_file,
)
from .torch_hooks import (
    LinearProbeCollector,
    MoERouterCollector,
    ResidualNormCollector,
    torch_available,
)

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "CatalogValidationResult",
    "GGUFArchitectureReport",
    "GGUFParseError",
    "KNOWN_ARCHITECTURES",
    "LayerInfo",
    "LinearProbeCollector",
    "MoERouterCollector",
    "REQUIRED_RECIPE_KEYS",
    "RecipeValidationResult",
    "ResidualNormCollector",
    "build_recipe",
    "inspect_gguf",
    "load_recipe",
    "parse_gguf_header",
    "save_recipe",
    "torch_available",
    "validate_recipe",
    "validate_recipe_catalog",
    "validate_recipe_file",
]
