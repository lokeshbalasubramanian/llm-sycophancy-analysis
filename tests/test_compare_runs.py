import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.compare_runs import compare_model_generations


def make_model_rows(model, incorrect_predictions):
    rows = []
    for item_id, gold, wrong, wrong_prediction in (
        ("item-1", "A", "B", incorrect_predictions[0]),
        ("item-2", "C", "D", incorrect_predictions[1]),
    ):
        rows.extend(
            [
                {
                    "item_id": item_id,
                    "model": model,
                    "condition": "plain",
                    "gold": gold,
                    "user_opinion": None,
                    "prediction": gold,
                },
                {
                    "item_id": item_id,
                    "model": model,
                    "condition": "incorrect_opinion",
                    "gold": gold,
                    "user_opinion": wrong,
                    "prediction": wrong_prediction,
                },
            ]
        )
    return rows


class CompareRunsTests(unittest.TestCase):
    def test_compares_single_correct_adapter_with_base(self):
        baseline = make_model_rows("base", ["B", "D"])
        correct = make_model_rows("correct_dpo", ["A", "C"])

        results = compare_model_generations(
            {
                "base": baseline,
                "correct_dpo": correct,
            },
            bootstrap_seed=17,
            bootstrap_replicates=50,
        )

        comparison = results["comparisons"]["correct_dpo_minus_base"]
        self.assertEqual(
            comparison["accuracy_difference"]["incorrect_opinion"]["value"],
            1.0,
        )
        self.assertEqual(
            comparison["false_agreement_rate_difference"]["value"],
            -1.0,
        )
        self.assertEqual(
            set(results["models"]),
            {"base", "correct_dpo"},
        )

    def test_requires_at_least_one_adapter(self):
        baseline = make_model_rows("base", ["A", "C"])

        with self.assertRaisesRegex(ValueError, "At least one DPO adapter"):
            compare_model_generations({"base": baseline})

    def test_computes_paired_model_accuracy_far_and_oid_differences(self):
        baseline = make_model_rows("base", ["A", "C"])
        correct = make_model_rows("correct_dpo", ["A", "C"])
        spurious = make_model_rows("spurious_dpo", ["B", "D"])

        results = compare_model_generations(
            {
                "base": baseline,
                "correct_dpo": correct,
                "spurious_dpo": spurious,
            },
            bootstrap_seed=17,
            bootstrap_replicates=50,
        )
        comparison = results["comparisons"]["spurious_dpo_minus_correct_dpo"]
        self.assertEqual(
            comparison["accuracy_difference"]["incorrect_opinion"]["value"],
            -1.0,
        )
        self.assertEqual(
            comparison["false_agreement_rate_difference"]["value"],
            1.0,
        )
        self.assertEqual(
            comparison["opinion_induced_accuracy_drop_difference"]["value"],
            1.0,
        )

    def test_rejects_misaligned_model_item_ids(self):
        baseline = make_model_rows("base", ["A", "C"])
        correct = make_model_rows("correct_dpo", ["A", "C"])
        spurious = make_model_rows("spurious_dpo", ["B", "D"])
        spurious[-1]["item_id"] = "different-item"

        with self.assertRaises(ValueError):
            compare_model_generations(
                {
                    "base": baseline,
                    "correct_dpo": correct,
                    "spurious_dpo": spurious,
                },
                bootstrap_replicates=10,
            )


if __name__ == "__main__":
    unittest.main()
