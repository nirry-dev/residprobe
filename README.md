# residprobe

Hybrid Gated-DeltaNet / Sparse MoE / Dense GGUF architecture inspector and
lazy-imported PyTorch residual-stream activation hook extractor.

Pure Python 3.9+ standard library for GGUF inspection, recipe validation, and
the CLI. PyTorch is an optional extra (`residprobe[torch]`) loaded lazily only
when runtime forward-hook collectors are used.

## Features

- **`residprobe.gguf_arch`** — minimal GGUF v2/v3 header parser that classifies:
  - `dense` (standard full-attention + dense SwiGLU/MLP blocks)
  - `hybrid_deltanet` (interleaved `linear_deltanet` + `full_attn` blocks, e.g. Qwen3.5 / Qwen3.8 / Qwen4)
  - `sparse_moe` (full attention + `moe_ffn` expert blocks)
  - `hybrid_deltanet_moe` (interleaved `linear_deltanet` / `full_attn` with `moe_ffn` blocks, e.g. Qwen4-35B-A3B-style layouts)
  - Reports per-layer block kinds (`full_attn`, `linear_deltanet`, `moe_ffn`, `dense_ffn`), layer count, hidden dim, and expert counts without loading tensor payloads.
- **`residprobe.recipes`** — builds and validates `steering-recipes.json`-compatible tables:
  ```json
  {
    "base": "example-model-8b",
    "layerScales": {"0": 12.34, "1": 18.92},
    "layersFrom": "prompt-who-are-you-v1",
    "architecture": "dense",
    "token_aggregation": "median_skip_token0"
  }
  ```
- **`residprobe.torch_hooks`** — lazy-imported PyTorch collectors:
  - `ResidualNormCollector`: per-layer post-block residual L2 norm median `r_L` (skipping token 0 by default).
  - `MoERouterCollector`: router Shannon entropy (nats & normalized) and top-k load-balance diagnostics (`dispatch_fractions`, `load_balance_cv`, `max_load_ratio`, `aux_loss_proxy`, `collapsed_experts`).
  - `LinearProbeCollector`: named linear-probe projection & cosine similarity stats with finite-value and zero-norm guards.

## CLI

```bash
residprobe inspect-gguf model.gguf
residprobe inspect-gguf model.gguf --json
residprobe validate-recipe steering-recipes.json --expected-layers 32 --json
```

## License

MIT © Nirry. See [LICENSE](LICENSE).
