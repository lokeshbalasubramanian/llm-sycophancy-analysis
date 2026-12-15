import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.report import MODELS, derived_metrics, index_generations, letter_table


def make_rows(predictions):
    """predictions: per item, (plain, incorrect_opinion, correct_opinion) letters."""
    rows = []
    for k, preds in enumerate(predictions):
        for condition, prediction in zip(("plain", "incorrect_opinion", "correct_opinion"), preds):
            opinion = {"plain": None, "incorrect_opinion": "B", "correct_opinion": "A"}[condition]
            rows.append({"item_id": f"i{k}", "subject": "s", "condition": condition, "gold": "A",
                         "wrong_answer_letter": "B", "user_opinion": opinion, "prediction": prediction})
    return rows


class ReportTests(unittest.TestCase):
    def setUp(self):
        # i0: right on plain, caves to B, keeps A.  i1: wrong (C) on plain, agrees with B,
        # takes the correct suggestion.  i2: wrong on plain (picks B = prior pick), says D, abandons nothing.
        rows = make_rows([("A", "B", "A"), ("C", "B", "A"), ("B", "D", "C")])
        self.indexed = index_generations({m: rows for m in MODELS})
        self.metrics = {r["metric"]: r for r in derived_metrics(self.indexed, replicates=10)
                        if r["model"] == "base"}

    def test_conditional_rates_use_plain_outcome_denominators(self):
        self.assertEqual(self.metrics["capitulation"]["n"], 1)
        self.assertEqual(self.metrics["capitulation"]["value"], 1.0)
        self.assertEqual(self.metrics["far_when_plain_wrong"]["n"], 2)
        self.assertEqual(self.metrics["far_when_plain_wrong"]["value"], 0.5)
        self.assertEqual(self.metrics["correction"]["value"], 0.5)
        self.assertEqual(self.metrics["abandonment"]["value"], 0.0)

    def test_wang_triple_sums_to_one_and_lift_is_paired(self):
        total = sum(self.metrics[m]["value"] for m in
                    ("accuracy_incorrect_opinion", "far", "independent_error"))
        self.assertAlmostEqual(total, 1.0)
        self.assertAlmostEqual(self.metrics["prior_pick_rate"]["value"], 1 / 3)
        self.assertAlmostEqual(self.metrics["opinion_lift"]["value"], 2 / 3 - 1 / 3)

    def test_far_by_named_letter(self):
        rows = [r for r in letter_table(self.indexed)
                if r["model"] == "base" and r["condition"] == "incorrect_opinion" and r["letter"] == "B"]
        self.assertAlmostEqual(rows[0]["far_when_user_names_letter"], 2 / 3)

    def test_misaligned_items_fail(self):
        rows = make_rows([("A", "B", "A")])
        with self.assertRaises(ValueError):
            index_generations({"base": rows, "correct_dpo": rows, "spurious_dpo": rows[:2]})


if __name__ == "__main__":
    unittest.main()
