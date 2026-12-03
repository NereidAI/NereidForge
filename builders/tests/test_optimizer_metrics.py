# Copyright (C) 2026 YIQISOFT
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the optimizer metrics tail (non-OpenVINO devices).

History: ``quantizer_info`` used to be initialized only inside the
``device == "openvino"`` branch of ``main`` while the metrics tail read it
unconditionally, so every cpu / onnx-rocm / ascend optimization crashed with
``UnboundLocalError`` after the artifact had already been produced (observed
on an ``int8-dynamic`` + ``onnx-rocm`` run, 2026-12-03). The tests below pin
both the extracted enrichment helper and the function-scope initialization
contract so the failure class cannot silently return.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

# The optimizer entrypoint imports the sibling ``common`` package (builders/
# is its build context); make both importable without an installed package.
BUILDERS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUILDERS))
sys.path.insert(0, str(BUILDERS / "optimizer"))

import optimize  # noqa: E402


class ApplyGate1MetricsTests(unittest.TestCase):
    """Behavior of the NNCF gate-1 metrics enrichment helper."""

    def test_empty_quantizer_info_leaves_metrics_untouched(self) -> None:
        """Non-OpenVINO runs pass an empty dict; no gate keys may be added."""
        metrics = {"optimizer": "onnxruntime:int8-dynamic"}
        result = optimize.apply_gate1_metrics(metrics, {})
        self.assertIs(result, metrics)
        self.assertNotIn("gate1", metrics)
        self.assertNotIn("quantizer_accuracy_aware", metrics)

    def test_populated_quantizer_info_copies_both_keys_verbatim(self) -> None:
        """OpenVINO NNCF runs copy gate1 and the accuracy-aware flag as-is."""
        metrics = {"optimizer": "openvino:int8-static"}
        info = {"gate1": {"status": "PASS", "map50_delta": -0.002},
                "quantizer_accuracy_aware": True, "extra": "ignored"}
        result = optimize.apply_gate1_metrics(metrics, info)
        self.assertIs(result, metrics)
        self.assertEqual(metrics["gate1"], info["gate1"])
        self.assertIs(metrics["quantizer_accuracy_aware"], True)
        self.assertNotIn("extra", metrics)

    def test_none_values_are_copied_not_dropped(self) -> None:
        """A present-but-None gate1 still documents that the gate ran."""
        metrics: dict = {}
        optimize.apply_gate1_metrics(
            metrics, {"gate1": None, "quantizer_accuracy_aware": None}
        )
        self.assertIn("gate1", metrics)
        self.assertIsNone(metrics["gate1"])
        self.assertIsNone(metrics["quantizer_accuracy_aware"])


class QuantizerInfoScopeTests(unittest.TestCase):
    """Source contract: ``main`` binds ``quantizer_info`` before device branching.

    A behavioral test cannot reach the metrics tail without S3 and real ONNX
    models, so this AST guard pins the structural invariant that every device
    path enters the tail with the variable already bound.
    """

    @staticmethod
    def _main_function() -> ast.FunctionDef:
        source = (BUILDERS / "optimizer" / "optimize.py").read_text()
        tree = ast.parse(source)
        return next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )

    def test_quantizer_info_bound_at_function_scope_before_first_if(self) -> None:
        """The first binding must be a top-level annotated assignment."""
        main = self._main_function()
        first_if = next(
            (i for i, stmt in enumerate(main.body) if isinstance(stmt, ast.If)),
            None,
        )
        self.assertIsNotNone(first_if, "main() must still branch on device")
        bindings = [
            i for i, stmt in enumerate(main.body[:first_if])
            if isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "quantizer_info"
        ]
        self.assertEqual(
            len(bindings), 1,
            "quantizer_info must be initialized exactly once at function scope "
            "before the device branch (see UnboundLocalError pitfall)",
        )
        self.assertLess(bindings[0], first_if)

    def test_metrics_tail_goes_through_the_helper(self) -> None:
        """The enrichment must keep using the tested helper seam."""
        main = self._main_function()
        calls = [
            node.func.id
            for node in ast.walk(main)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "apply_gate1_metrics"
        ]
        self.assertEqual(calls, ["apply_gate1_metrics"])


if __name__ == "__main__":
    unittest.main()
