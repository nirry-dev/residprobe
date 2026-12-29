# Changelog

All notable changes to `residprobe` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] — 2026-12-29

### Fixed
- `residprobe.gguf_arch.inspect_gguf`: classify split GGUF continuation shards
  (`split.no`/`split.count` without `general.architecture`) sparsely over their
  present `blk.<N>.*` tensors (`architecture="split_shard"`), and classify
  headerless diffusion/audio/vision GGUFs (empty metadata with non-`blk.`
  tensors) as `architecture="non_llm"` instead of raising `GGUFParseError`.
  Malformed headers missing `general.architecture` still fail closed.

### Added
- `residprobe.recipes.validate_recipe_catalog` (`CatalogValidationResult`) and
  `residprobe validate-recipe --catalog` for validating multi-model
  `steering-recipes.json` catalogs supporting both scalar `layerScale` +
  `layers` and per-layer `layerScales` entries.

## [0.1.0] — 2026-12-29

Initial release.

### Added
- `residprobe.gguf_arch`: pure-stdlib minimal GGUF v2/v3 header parser that
  classifies `dense`, `hybrid_deltanet`, `sparse_moe`, and `hybrid_deltanet_moe`
  architectures and reports per-layer block kinds (`full_attn`, `linear_deltanet`,
  `moe_ffn`, `dense_ffn`), layer count, hidden dimension, and expert counts.
- `residprobe.recipes`: builder and strict validator for
  `steering-recipes.json`-compatible `layerScales` tables (`base`,
  `layerScales`, `layersFrom`, `architecture`, `token_aggregation`).
- `residprobe.torch_hooks`: lazy-imported PyTorch forward-hook collectors for
  per-layer post-block residual L2 norm medians (skipping token 0 by default),
  MoE router Shannon entropy and top-k load-balance diagnostics, and linear-probe
  cosine/projection extraction with finite-value guards.
- `residprobe.cli`: `inspect-gguf` and `validate-recipe` commands (`residprobe`
  entry point and `python -m residprobe`).
