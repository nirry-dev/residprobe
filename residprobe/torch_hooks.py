"""Lazy-imported PyTorch forward-hook collectors for residual-stream diagnostics.

Importing this module does NOT import ``torch``. Pure-stdlib users can import
``residprobe`` without PyTorch installed; ``torch`` is loaded on demand when a
collector is constructed or a tensor operation runs.

Collectors:
  - ``ResidualNormCollector``: per-layer post-block residual L2 norm median
    ``r_L`` (skipping token 0 by default, matching ``measure-resid.py``).
  - ``MoERouterCollector``: MoE router Shannon entropy (nats and normalized) and
    top-k load-balance diagnostics.
  - ``LinearProbeCollector``: linear-probe cosine similarity and unit-direction
    projection statistics with finite-value guards.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .recipes import build_recipe


def torch_available() -> bool:
    """Returns True if PyTorch can be imported without raising ImportError."""
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for residprobe.torch_hooks runtime hooks. "
            "Install with: pip install 'residprobe[torch]'"
        ) from exc
    return torch


def _extract_tensor(output: Any, torch: Any, *, key_candidates: Sequence[str]) -> Any:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    if isinstance(output, Mapping):
        for key in key_candidates:
            candidate = output.get(key)
            if torch.is_tensor(candidate):
                return candidate
    raise TypeError(
        f"Expected tensor, tensor-leading tuple/list, or dict with one of {list(key_candidates)}, "
        f"got {type(output).__name__}"
    )


def _normalize_token_matrix(
    tensor: Any,
    *,
    skip_token0: bool,
    allow_single_token_fallback: bool,
    label: str,
) -> Any:
    """Flattens ``(batch, seq, dim)`` or ``(seq, dim)`` to ``(n_tokens, dim)``."""
    if tensor.ndim == 2:
        # (seq, dim)
        seq_len = int(tensor.shape[0])
        if seq_len == 0:
            raise ValueError(f"{label} tensor has zero sequence length")
        if skip_token0:
            if seq_len <= 1:
                if allow_single_token_fallback:
                    return tensor
                raise ValueError(
                    f"Cannot skip token 0 for {label} when sequence length is {seq_len}"
                )
            return tensor[1:, :]
        return tensor
    if tensor.ndim == 3:
        # (batch, seq, dim)
        seq_len = int(tensor.shape[1])
        if seq_len == 0:
            raise ValueError(f"{label} tensor has zero sequence length")
        if skip_token0:
            if seq_len <= 1:
                if allow_single_token_fallback:
                    sliced = tensor
                else:
                    raise ValueError(
                        f"Cannot skip token 0 for {label} when sequence length is {seq_len}"
                    )
            else:
                sliced = tensor[:, 1:, :]
        else:
            sliced = tensor
        return sliced.reshape(-1, sliced.shape[-1])
    raise ValueError(
        f"Expected {label} tensor with rank 2 or 3, got shape {tuple(tensor.shape)}"
    )


class ResidualNormCollector:
    """Collects per-layer post-block residual L2 norms and computes median ``r_L``."""

    def __init__(
        self,
        layers: Optional[Sequence[Any]] = None,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        skip_token0: bool = True,
        allow_single_token_fallback: bool = False,
        strict_finite: bool = True,
    ) -> None:
        self.skip_token0 = skip_token0
        self.allow_single_token_fallback = allow_single_token_fallback
        self.strict_finite = strict_finite
        self._handles: List[Any] = []
        self._norms: Dict[int, List[float]] = {}
        self._non_finite_counts: Dict[int, int] = {}
        if layers is not None:
            self.attach(layers, layer_indices=layer_indices)

    def attach(
        self,
        layers: Sequence[Any],
        *,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> "ResidualNormCollector":
        _require_torch()
        if layer_indices is not None:
            if len(layer_indices) != len(layers):
                raise ValueError("layer_indices length must match layers length")
            indices = list(layer_indices)
        else:
            indices = list(range(len(layers)))

        for idx, module in zip(indices, layers):
            self._norms.setdefault(idx, [])
            self._non_finite_counts.setdefault(idx, 0)

            def _make_hook(layer_idx: int) -> Any:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    self.record(layer_idx, out)

                return _hook

            self._handles.append(module.register_forward_hook(_make_hook(idx)))
        return self

    def record(self, layer_idx: int, output: Any) -> None:
        torch = _require_torch()
        hidden = _extract_tensor(
            output,
            torch,
            key_candidates=("hidden_states", "last_hidden_state"),
        )
        with torch.no_grad():
            mat = _normalize_token_matrix(
                hidden.detach().to(device="cpu", dtype=torch.float64),
                skip_token0=self.skip_token0,
                allow_single_token_fallback=self.allow_single_token_fallback,
                label=f"layer {layer_idx} residual",
            )
            finite_mask = torch.isfinite(mat).all(dim=-1)
            n_bad = int((~finite_mask).sum().item())
            self._non_finite_counts[layer_idx] = self._non_finite_counts.get(layer_idx, 0) + n_bad
            if n_bad > 0 and self.strict_finite:
                raise ValueError(
                    f"Non-finite residual activations detected at layer {layer_idx} "
                    f"({n_bad} tokens)"
                )
            valid = mat[finite_mask]
            if valid.shape[0] > 0:
                norms = torch.linalg.vector_norm(valid, ord=2, dim=-1).tolist()
                self._norms.setdefault(layer_idx, []).extend(float(v) for v in norms)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        for key in list(self._norms):
            self._norms[key] = []
        for key in list(self._non_finite_counts):
            self._non_finite_counts[key] = 0

    def summary(self, *, decimals: int = 4) -> Dict[int, float]:
        """Returns median post-block residual L2 norm ``r_L`` per layer index."""
        out: Dict[int, float] = {}
        for idx in sorted(self._norms):
            vals = self._norms[idx]
            if not vals:
                raise ValueError(f"No valid residual norms recorded for layer {idx}")
            med = float(statistics.median(vals))
            if not math.isfinite(med):
                raise ValueError(f"Non-finite median residual norm at layer {idx}")
            out[idx] = round(med, decimals)
        return out

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "skip_token0": self.skip_token0,
            "layers": {
                str(idx): {
                    "median_norm": round(float(statistics.median(self._norms[idx])), 4)
                    if self._norms[idx]
                    else None,
                    "n_tokens": len(self._norms[idx]),
                    "n_non_finite": self._non_finite_counts.get(idx, 0),
                }
                for idx in sorted(self._norms)
            },
        }

    def to_recipe(
        self,
        *,
        base: str,
        layers_from: str,
        architecture: str = "dense",
        decimals: int = 4,
    ) -> Dict[str, Any]:
        token_agg = "median_skip_token0" if self.skip_token0 else "median_all_tokens"
        return build_recipe(
            self.summary(decimals=decimals),
            base=base,
            layers_from=layers_from,
            architecture=architecture,
            token_aggregation=token_agg,
            decimals=decimals,
        )

    def __enter__(self) -> "ResidualNormCollector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class MoERouterCollector:
    """Collects MoE router Shannon entropy and top-k load-balance diagnostics."""

    def __init__(
        self,
        routers: Optional[Sequence[Any]] = None,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        top_k: int = 2,
        skip_token0: bool = False,
        strict_finite: bool = True,
    ) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        self.top_k = top_k
        self.skip_token0 = skip_token0
        self.strict_finite = strict_finite
        self._handles: List[Any] = []
        self._stats: Dict[int, Dict[str, Any]] = {}
        if routers is not None:
            self.attach(routers, layer_indices=layer_indices)

    def attach(
        self,
        routers: Sequence[Any],
        *,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> "MoERouterCollector":
        _require_torch()
        if layer_indices is not None:
            if len(layer_indices) != len(routers):
                raise ValueError("layer_indices length must match routers length")
            indices = list(layer_indices)
        else:
            indices = list(range(len(routers)))

        for idx, module in zip(indices, routers):
            def _make_hook(layer_idx: int) -> Any:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    self.record(layer_idx, out)

                return _hook

            self._handles.append(module.register_forward_hook(_make_hook(idx)))
        return self

    def record(self, layer_idx: int, router_output: Any) -> None:
        torch = _require_torch()
        logits = _extract_tensor(
            router_output,
            torch,
            key_candidates=("router_logits", "logits", "gate_logits"),
        )
        with torch.no_grad():
            mat = _normalize_token_matrix(
                logits.detach().to(device="cpu", dtype=torch.float64),
                skip_token0=self.skip_token0,
                allow_single_token_fallback=False,
                label=f"layer {layer_idx} router logits",
            )
            num_experts = int(mat.shape[-1])
            if num_experts < self.top_k:
                raise ValueError(
                    f"top_k={self.top_k} exceeds num_experts={num_experts} at layer {layer_idx}"
                )
            finite_mask = torch.isfinite(mat).all(dim=-1)
            n_bad = int((~finite_mask).sum().item())
            if n_bad > 0 and self.strict_finite:
                raise ValueError(
                    f"Non-finite router logits detected at layer {layer_idx} ({n_bad} tokens)"
                )

            bucket = self._stats.get(layer_idx)
            if bucket is None:
                bucket = {
                    "num_experts": num_experts,
                    "entropies": [],
                    "prob_sum": [0.0] * num_experts,
                    "dispatch_counts": [0] * num_experts,
                    "n_tokens": 0,
                    "n_non_finite": 0,
                }
                self._stats[layer_idx] = bucket
            elif bucket["num_experts"] != num_experts:
                raise ValueError(
                    f"Inconsistent num_experts at layer {layer_idx}: "
                    f"expected {bucket['num_experts']}, got {num_experts}"
                )

            bucket["n_non_finite"] += n_bad
            valid = mat[finite_mask]
            if valid.shape[0] == 0:
                return

            log_probs = torch.log_softmax(valid, dim=-1)
            probs = torch.exp(log_probs)
            # Shannon entropy per token in nats; guard 0 * -inf cleanly.
            ent = -(probs * torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
            bucket["entropies"].extend(float(v) for v in ent.tolist())

            prob_totals = probs.sum(dim=0).tolist()
            for e in range(num_experts):
                bucket["prob_sum"][e] += float(prob_totals[e])

            topk_idx = torch.topk(probs, k=self.top_k, dim=-1).indices
            counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).tolist()
            for e in range(num_experts):
                bucket["dispatch_counts"][e] += int(counts[e])
            bucket["n_tokens"] += int(valid.shape[0])

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._stats.clear()

    def summary(self) -> Dict[int, Dict[str, Any]]:
        out: Dict[int, Dict[str, Any]] = {}
        for idx in sorted(self._stats):
            b = self._stats[idx]
            num_experts = int(b["num_experts"])
            n_tokens = int(b["n_tokens"])
            if n_tokens == 0:
                raise ValueError(f"No valid router tokens recorded for layer {idx}")
            entropies = b["entropies"]
            mean_ent = sum(entropies) / len(entropies)
            max_ent = math.log(num_experts) if num_experts > 1 else 0.0
            norm_ent = (mean_ent / max_ent) if max_ent > 0 else 0.0

            counts = [int(c) for c in b["dispatch_counts"]]
            total_slots = sum(counts)
            dispatch_fracs = [c / total_slots for c in counts]
            mean_probs = [p / n_tokens for p in b["prob_sum"]]

            ideal = total_slots / num_experts
            variance = sum((c - ideal) ** 2 for c in counts) / num_experts
            cv = (math.sqrt(variance) / ideal) if ideal > 0 else 0.0
            max_load_ratio = (max(counts) / ideal) if ideal > 0 else 0.0
            aux_loss_proxy = num_experts * sum(f * p for f, p in zip(dispatch_fracs, mean_probs))
            collapsed = sum(1 for c in counts if c == 0)

            out[idx] = {
                "num_experts": num_experts,
                "top_k": self.top_k,
                "n_tokens": n_tokens,
                "n_non_finite": int(b["n_non_finite"]),
                "mean_entropy_nats": mean_ent,
                "max_entropy_nats": max_ent,
                "normalized_entropy": norm_ent,
                "dispatch_counts": counts,
                "dispatch_fractions": dispatch_fracs,
                "mean_prob": mean_probs,
                "load_balance_cv": cv,
                "max_load_ratio": max_load_ratio,
                "aux_loss_proxy": aux_loss_proxy,
                "collapsed_experts": collapsed,
            }
        return out

    def __enter__(self) -> "MoERouterCollector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class LinearProbeCollector:
    """Extracts cosine similarity and projection statistics onto named probe vectors."""

    def __init__(
        self,
        probes: Mapping[str, Any],
        layers: Optional[Sequence[Any]] = None,
        *,
        layer_indices: Optional[Sequence[int]] = None,
        skip_token0: bool = True,
        strict_finite: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if not probes:
            raise ValueError("probes mapping must not be empty")
        self.skip_token0 = skip_token0
        self.strict_finite = strict_finite
        self.eps = float(eps)
        self._handles: List[Any] = []
        self._unit_probes: Dict[str, Any] = {}
        self._probe_dim: Optional[int] = None
        self._init_probes(probes)
        self._records: Dict[int, Dict[str, Dict[str, Any]]] = {}
        if layers is not None:
            self.attach(layers, layer_indices=layer_indices)

    def _init_probes(self, probes: Mapping[str, Any]) -> None:
        torch = _require_torch()
        for name, raw_vec in probes.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Probe name must be a non-empty string, got {name!r}")
            vec = (
                raw_vec.detach().to(device="cpu", dtype=torch.float64)
                if torch.is_tensor(raw_vec)
                else torch.as_tensor(raw_vec, dtype=torch.float64, device="cpu")
            )
            if vec.ndim != 1 or vec.shape[0] == 0:
                raise ValueError(f"Probe {name!r} must be a non-empty 1-D vector")
            if not bool(torch.isfinite(vec).all().item()):
                raise ValueError(f"Probe {name!r} contains non-finite values")
            norm = float(torch.linalg.vector_norm(vec, ord=2).item())
            if norm <= self.eps:
                raise ValueError(f"Probe {name!r} has near-zero norm ({norm})")
            dim = int(vec.shape[0])
            if self._probe_dim is None:
                self._probe_dim = dim
            elif self._probe_dim != dim:
                raise ValueError(
                    f"Probe {name!r} has dim {dim}, expected {self._probe_dim}"
                )
            self._unit_probes[name.strip()] = vec / norm

    def attach(
        self,
        layers: Sequence[Any],
        *,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> "LinearProbeCollector":
        _require_torch()
        if layer_indices is not None:
            if len(layer_indices) != len(layers):
                raise ValueError("layer_indices length must match layers length")
            indices = list(layer_indices)
        else:
            indices = list(range(len(layers)))

        for idx, module in zip(indices, layers):
            def _make_hook(layer_idx: int) -> Any:
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    self.record(layer_idx, out)

                return _hook

            self._handles.append(module.register_forward_hook(_make_hook(idx)))
        return self

    def record(self, layer_idx: int, output: Any) -> None:
        torch = _require_torch()
        hidden = _extract_tensor(
            output,
            torch,
            key_candidates=("hidden_states", "last_hidden_state"),
        )
        with torch.no_grad():
            mat = _normalize_token_matrix(
                hidden.detach().to(device="cpu", dtype=torch.float64),
                skip_token0=self.skip_token0,
                allow_single_token_fallback=False,
                label=f"layer {layer_idx} probe input",
            )
            if int(mat.shape[-1]) != self._probe_dim:
                raise ValueError(
                    f"Activation hidden dim {int(mat.shape[-1])} does not match "
                    f"probe dim {self._probe_dim} at layer {layer_idx}"
                )
            finite_mask = torch.isfinite(mat).all(dim=-1)
            n_bad = int((~finite_mask).sum().item())
            if n_bad > 0 and self.strict_finite:
                raise ValueError(
                    f"Non-finite activations detected at layer {layer_idx} ({n_bad} tokens)"
                )
            valid = mat[finite_mask]
            norms = torch.linalg.vector_norm(valid, ord=2, dim=-1) if valid.shape[0] > 0 else None
            nonzero_mask = (norms > self.eps) if norms is not None else None
            n_zero = int((~nonzero_mask).sum().item()) if nonzero_mask is not None else 0

            layer_bucket = self._records.setdefault(layer_idx, {})
            for name, unit_vec in self._unit_probes.items():
                entry = layer_bucket.setdefault(
                    name,
                    {
                        "projections": [],
                        "cosines": [],
                        "n_non_finite": 0,
                        "n_zero_norm": 0,
                    },
                )
                entry["n_non_finite"] += n_bad
                entry["n_zero_norm"] += n_zero
                if valid.shape[0] == 0:
                    continue
                proj = valid @ unit_vec
                entry["projections"].extend(float(v) for v in proj.tolist())
                if nonzero_mask is not None and bool(nonzero_mask.any().item()):
                    cos = proj[nonzero_mask] / norms[nonzero_mask]
                    cos = torch.clamp(cos, -1.0, 1.0)
                    entry["cosines"].extend(float(v) for v in cos.tolist())

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._records.clear()

    def summary(self) -> Dict[int, Dict[str, Dict[str, Any]]]:
        out: Dict[int, Dict[str, Dict[str, Any]]] = {}
        for idx in sorted(self._records):
            out[idx] = {}
            for name, entry in self._records[idx].items():
                projs: List[float] = entry["projections"]
                cosines: List[float] = entry["cosines"]
                if not projs:
                    raise ValueError(
                        f"No valid tokens recorded for probe {name!r} at layer {idx}"
                    )
                mean_proj = sum(projs) / len(projs)
                std_proj = statistics.pstdev(projs) if len(projs) > 1 else 0.0
                out[idx][name] = {
                    "n_tokens": len(projs),
                    "n_non_finite": int(entry["n_non_finite"]),
                    "n_zero_norm": int(entry["n_zero_norm"]),
                    "mean_projection": mean_proj,
                    "median_projection": float(statistics.median(projs)),
                    "std_projection": float(std_proj),
                    "mean_cosine": (sum(cosines) / len(cosines)) if cosines else None,
                    "median_cosine": float(statistics.median(cosines)) if cosines else None,
                }
        return out

    def __enter__(self) -> "LinearProbeCollector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()
