"""Tests for residprobe.torch_hooks (stdlib lazy-import + real CPU PyTorch hooks)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest

from residprobe.torch_hooks import (
    LinearProbeCollector,
    MoERouterCollector,
    ResidualNormCollector,
    torch_available,
)

# Guard against Windows PowerShell deleting CUDA_VISIBLE_DEVICES when set to ''.
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

_HAS_TORCH = torch_available()
if _HAS_TORCH:
    import torch
    import torch.nn as nn


class TestLazyImport(unittest.TestCase):
    def test_importing_residprobe_does_not_import_torch(self) -> None:
        code = (
            "import sys, residprobe, residprobe.torch_hooks; "
            "assert 'torch' not in sys.modules, 'torch was eagerly imported!'"
        )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed in this environment")
class TestTorchHooksCPU(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_dense_residual_norms_skip_token0(self) -> None:
        class TinyDenseBlock(nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.scale = scale

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * self.scale

        layers = nn.ModuleList([TinyDenseBlock(2.0), TinyDenseBlock(3.0)])
        # Token 0 has a huge outlier norm (1000.0) that MUST be skipped.
        x = torch.tensor(
            [
                [
                    [1000.0, 0.0, 0.0, 0.0],
                    [3.0, 4.0, 0.0, 0.0],   # norm 5
                    [6.0, 8.0, 0.0, 0.0],   # norm 10
                    [0.0, 0.0, 12.0, 5.0],  # norm 13
                ]
            ],
            dtype=torch.float32,
        )
        with ResidualNormCollector(layers, skip_token0=True) as col:
            h = x
            for layer in layers:
                h = layer(h)
            recipe = col.to_recipe(
                base="synthetic-dense",
                layers_from="unit-test",
                architecture="dense",
            )
            norms = col.summary()

        # Layer 0 norms (skip token 0): 10, 20, 26 -> median 20.0
        # Layer 1 norms (skip token 0): 30, 60, 78 -> median 60.0
        self.assertAlmostEqual(norms[0], 20.0, places=4)
        self.assertAlmostEqual(norms[1], 60.0, places=4)
        self.assertEqual(recipe["layerScales"], {"0": 20.0, "1": 60.0})
        self.assertEqual(recipe["token_aggregation"], "median_skip_token0")
        self.assertEqual(len(col._handles), 0)

    def test_hybrid_deltanet_tuple_output_and_dict_output(self) -> None:
        class GatedDeltaNetBlock(nn.Module):
            """Mimics a recurrent DeltaNet block returning (hidden_state, state_cache)."""

            def forward(self, x: torch.Tensor):
                # Simple deterministic gated recurrence over sequence dim.
                b, t, d = x.shape
                state = torch.zeros(b, d, dtype=x.dtype)
                outs = []
                for step in range(t):
                    state = 0.5 * state + x[:, step, :]
                    outs.append(state)
                return torch.stack(outs, dim=1), state

        class FullAttnBlock(nn.Module):
            def forward(self, x: torch.Tensor):
                return {"hidden_states": x * 1.5}

        blocks = nn.ModuleList([GatedDeltaNetBlock(), FullAttnBlock()])
        x = torch.ones(2, 4, 4, dtype=torch.float32)
        with ResidualNormCollector(blocks, skip_token0=True) as col:
            h = x
            for blk in blocks:
                out = blk(h)
                h = out[0] if isinstance(out, tuple) else out["hidden_states"]
            norms = col.summary()

        # At t=1: state=1.5*ones -> norm 3.0; t=2: 1.75 -> 3.5; t=3: 1.875 -> 3.75; median 3.5
        self.assertAlmostEqual(norms[0], 3.5, places=4)
        self.assertAlmostEqual(norms[1], 5.25, places=4)

    def test_residual_collector_edge_cases(self) -> None:
        col = ResidualNormCollector(skip_token0=True, strict_finite=True)
        with self.assertRaises(ValueError):
            col.record(0, torch.ones(1, 1, 4))  # seq_len == 1 cannot skip token 0

        nan_tensor = torch.tensor([[[1.0, 2.0], [float("nan"), 1.0]]])
        with self.assertRaises(ValueError):
            col.record(0, nan_tensor)

        col_lenient = ResidualNormCollector(skip_token0=True, strict_finite=False)
        mixed = torch.tensor([[[0.0, 0.0], [float("nan"), 1.0], [3.0, 4.0]]])
        col_lenient.record(0, mixed)
        self.assertAlmostEqual(col_lenient.summary()[0], 5.0, places=4)
        self.assertEqual(col_lenient.diagnostics()["layers"]["0"]["n_non_finite"], 1)

    def test_moe_router_entropy_and_load_balance(self) -> None:
        # 4 experts, 4 tokens, top_k=1.
        # Case A: uniform logits -> max entropy ln(4), collapsed experts check.
        # Case B: perfectly balanced peaked logits -> entropy ~0, CV=0, max_load_ratio=1.
        router_layer0 = nn.Identity()
        router_layer1 = nn.Identity()

        uniform = torch.zeros(1, 4, 4, dtype=torch.float32)
        balanced_peaked = torch.tensor(
            [
                [
                    [50.0, -50.0, -50.0, -50.0],
                    [-50.0, 50.0, -50.0, -50.0],
                    [-50.0, -50.0, 50.0, -50.0],
                    [-50.0, -50.0, -50.0, 50.0],
                ]
            ],
            dtype=torch.float32,
        )
        with MoERouterCollector([router_layer0, router_layer1], top_k=1) as col:
            router_layer0(uniform)
            router_layer1(balanced_peaked)
            summary = col.summary()

        s0 = summary[0]
        self.assertAlmostEqual(s0["mean_entropy_nats"], math.log(4), places=6)
        self.assertAlmostEqual(s0["normalized_entropy"], 1.0, places=6)

        s1 = summary[1]
        self.assertAlmostEqual(s1["mean_entropy_nats"], 0.0, places=6)
        self.assertEqual(s1["dispatch_counts"], [1, 1, 1, 1])
        self.assertAlmostEqual(s1["load_balance_cv"], 0.0, places=6)
        self.assertAlmostEqual(s1["max_load_ratio"], 1.0, places=6)
        self.assertAlmostEqual(s1["aux_loss_proxy"], 1.0, places=6)
        self.assertEqual(s1["collapsed_experts"], 0)

    def test_moe_router_detects_collapse_and_non_finite(self) -> None:
        # All 4 tokens routed to expert 0 (top_k=1 out of 4 experts).
        collapsed = torch.tensor(
            [[[10.0, -10.0, -10.0, -10.0]] * 4],
            dtype=torch.float32,
        )
        with MoERouterCollector(top_k=1) as col:
            col.record(0, collapsed)
            s = col.summary()[0]
        self.assertEqual(s["collapsed_experts"], 3)
        self.assertAlmostEqual(s["max_load_ratio"], 4.0, places=6)

        with self.assertRaises(ValueError):
            col.record(1, torch.tensor([[[float("inf"), 0.0, 0.0, 0.0]]]))

    def test_linear_probe_cosine_projection_and_guards(self) -> None:
        layer = nn.Identity()
        probes = {
            "hesitation": [2.0, 0.0, 0.0],  # non-unit vector; collector normalizes it
            "belief": [0.0, 3.0, 0.0],
        }
        # Token 0 skipped; tokens 1..3: aligned, zero-norm, orthogonal.
        x = torch.tensor(
            [
                [
                    [-999.0, 0.0, 0.0],
                    [5.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 4.0, 0.0],
                ]
            ],
            dtype=torch.float32,
        )
        with LinearProbeCollector(probes, [layer], skip_token0=True) as col:
            layer(x)
            res = col.summary()[0]

        hes = res["hesitation"]
        self.assertEqual(hes["n_tokens"], 3)
        self.assertEqual(hes["n_zero_norm"], 1)
        self.assertAlmostEqual(hes["mean_projection"], 5.0 / 3.0, places=6)
        self.assertAlmostEqual(hes["mean_cosine"], 0.5, places=6)

        bel = res["belief"]
        self.assertAlmostEqual(bel["mean_projection"], 4.0 / 3.0, places=6)
        self.assertAlmostEqual(bel["mean_cosine"], 0.5, places=6)

        # Reject bad probe vectors and mismatched hidden dim.
        with self.assertRaises(ValueError):
            LinearProbeCollector({"bad": [0.0, 0.0, 0.0]})
        with self.assertRaises(ValueError):
            LinearProbeCollector({"bad": [1.0, float("nan"), 0.0]})
        with self.assertRaises(ValueError):
            LinearProbeCollector({"a": [1.0, 0.0], "b": [1.0, 0.0, 0.0]})

        col2 = LinearProbeCollector({"hesitation": [1.0, 0.0, 0.0]}, skip_token0=True)
        with self.assertRaises(ValueError):
            col2.record(0, torch.ones(1, 3, 5))
        with self.assertRaises(ValueError):
            col2.record(0, torch.tensor([[[0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0]]]))


if __name__ == "__main__":
    unittest.main()
