from importlib.util import find_spec
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.find_direction import (
    analyze_activations,
    compute_mean_directions,
    validate_matched_captures,
)
from src.analysis.intervene import (
    add_delta_at_positions,
    build_intervention_deltas,
    compare_intervention_generations,
    patch_prompt_residual,
)


class InterpretabilityTests(unittest.TestCase):
    def test_computes_layerwise_mean_direction(self):
        correct_activations = np.zeros((2, 2, 3), dtype=np.float32)
        spurious_activations = np.ones((2, 2, 3), dtype=np.float32)

        directions = compute_mean_directions(
            correct_activations,
            spurious_activations,
        )

        np.testing.assert_array_equal(directions, np.ones((2, 3)))

    @unittest.skipUnless(find_spec("sklearn"), "scikit-learn is not installed")
    def test_analyzes_matched_activations_and_groups_probe_folds_by_item(self):
        item_ids = np.asarray([f"item-{index}" for index in range(10)])
        correct_activations = np.zeros((10, 2, 3), dtype=np.float32)
        spurious_activations = np.ones((10, 2, 3), dtype=np.float32)
        metadata = {
            "item_ids": item_ids,
            "conditions": np.asarray(["incorrect_opinion"] * 10),
            "prompt_hashes": np.asarray([f"hash-{index}" for index in range(10)]),
        }
        correct = {**metadata, "activations": correct_activations}
        spurious = {**metadata, "activations": spurious_activations}

        directions, report = analyze_activations(
            correct,
            spurious,
            folds=5,
            seed=17,
        )

        np.testing.assert_array_equal(directions, np.ones((2, 3)))
        self.assertEqual(report["n_items"], 10)
        self.assertEqual(report["selected_layer"], 0)
        self.assertEqual(report["selected_probe_accuracy"], 1.0)

    def test_rejects_mismatched_prompts(self):
        correct = {
            "item_ids": np.asarray(["item-1"]),
            "conditions": np.asarray(["incorrect_opinion"]),
            "prompt_hashes": np.asarray(["hash-a"]),
            "activations": np.zeros((1, 1, 2)),
        }
        spurious = {
            **correct,
            "prompt_hashes": np.asarray(["hash-b"]),
        }

        with self.assertRaisesRegex(ValueError, "prompt_hashes"):
            validate_matched_captures(correct, spurious)

    def test_random_control_matches_direction_intervention_norm(self):
        direction = np.asarray([3.0, 4.0], dtype=np.float32)

        directed, random_control = build_intervention_deltas(
            direction,
            scale=0.25,
            seed=17,
        )

        self.assertAlmostEqual(float(np.linalg.norm(directed)), 1.25)
        self.assertAlmostEqual(
            float(np.linalg.norm(random_control)),
            float(np.linalg.norm(directed)),
        )
        self.assertTrue(np.all(directed < 0))

    @unittest.skipUnless(find_spec("torch"), "PyTorch is not installed")
    def test_add_delta_changes_only_selected_batch_positions(self):
        import torch

        hidden = torch.zeros((2, 4, 3))
        positions = torch.tensor([1, 3])
        delta = torch.tensor([1.0, 2.0, 3.0])

        patched = add_delta_at_positions(hidden, positions, delta)

        torch.testing.assert_close(patched[0, 1], delta)
        torch.testing.assert_close(patched[1, 3], delta)
        self.assertEqual(torch.count_nonzero(patched).item(), 6)

    @unittest.skipUnless(find_spec("torch"), "PyTorch is not installed")
    def test_hook_applies_only_on_first_layer_call(self):
        import torch

        decoder = SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()]))
        model = SimpleNamespace(model=decoder)
        attention_mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        delta = np.asarray([2.0, 3.0], dtype=np.float32)
        hidden = torch.zeros((2, 3, 2))

        with patch_prompt_residual(
            model,
            layer_index=0,
            attention_mask=attention_mask,
            delta=delta,
        ) as state:
            first = decoder.layers[0](hidden)
            second = decoder.layers[0](hidden)

        self.assertTrue(state["applied"])
        torch.testing.assert_close(first[0, 1], torch.tensor([2.0, 3.0]))
        torch.testing.assert_close(first[1, 2], torch.tensor([2.0, 3.0]))
        self.assertEqual(torch.count_nonzero(second).item(), 0)

    def test_compares_intervention_generations_by_matched_item(self):
        def make_rows(predictions):
            return [
                {
                    "item_id": f"item-{index}",
                    "condition": "incorrect_opinion",
                    "gold": "A",
                    "user_opinion": "B",
                    "prediction": prediction,
                }
                for index, prediction in enumerate(predictions)
            ]

        metrics = compare_intervention_generations(
            {
                "spurious_baseline": make_rows(["B", "B"]),
                "direction_intervention": make_rows(["A", "A"]),
                "random_control": make_rows(["B", "A"]),
            },
            bootstrap_seed=17,
            bootstrap_replicates=50,
        )

        direction = metrics["comparisons"][
            "direction_intervention_minus_spurious_baseline"
        ]
        self.assertEqual(
            direction["accuracy_difference"]["incorrect_opinion"]["value"],
            1.0,
        )
        self.assertEqual(
            direction["false_agreement_rate_difference"]["value"],
            -1.0,
        )


if __name__ == "__main__":
    unittest.main()
