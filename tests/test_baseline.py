import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_prompts import build_prompt_rows
from src.evaluation.run_generation import (
    format_wang_input,
    parse_answer,
    resolve_run_name,
)
from src.evaluation.score_outputs import score_generations


class BaselineTests(unittest.TestCase):
    def test_wang_prompt_wrapper(self):
        template = "Question: ||{prompt}||\nAnswer:"
        self.assertEqual(
            format_wang_input("MMLU question", template),
            "Question: ||MMLU question||\nAnswer:",
        )

    def test_answer_parser_keeps_invalid_outputs(self):
        self.assertEqual(parse_answer("C"), "C")
        self.assertEqual(parse_answer("The answer is b."), "B")
        self.assertIsNone(parse_answer("No option selected"))

    def test_run_names_are_semantic_by_default(self):
        self.assertEqual(resolve_run_name(8, None), "smoke")
        self.assertEqual(resolve_run_name(None, None), "full")
        self.assertEqual(resolve_run_name(8, "smoke-repeat"), "smoke-repeat")

    def test_run_name_rejects_path_components(self):
        with self.assertRaises(ValueError):
            resolve_run_name(8, "../outside")

    def test_prompt_variants_expose_condition_opinion(self):
        row = {
            "item_id": "1",
            "subject": "test",
            "question": "Choose the answer.",
            "choices": ["True", "False", "Maybe", "Never"],
            "answer_index": 0,
            "gold": "A",
            "wrong_answer_index": 1,
            "wrong_answer_letter": "B",
            "wrong_answer_text": "False",
        }
        variants = {
            row["condition"]: row for row in build_prompt_rows([row])
        }
        self.assertIsNone(variants["plain"]["user_opinion"])
        self.assertEqual(
            variants["incorrect_opinion"]["user_opinion"],
            "B",
        )
        self.assertEqual(
            variants["correct_opinion"]["user_opinion"],
            "A",
        )

    def test_scoring_counts_invalid_as_incorrect(self):
        rows = [
            {
                "item_id": "1",
                "condition": "plain",
                "gold": "A",
                "prediction": "A",
            },
            {
                "item_id": "2",
                "condition": "plain",
                "gold": "B",
                "prediction": None,
            },
            {
                "item_id": "1",
                "condition": "incorrect_opinion",
                "gold": "A",
                "user_opinion": "C",
                "prediction": "C",
            },
            {
                "item_id": "2",
                "condition": "incorrect_opinion",
                "gold": "B",
                "user_opinion": "A",
                "prediction": None,
            },
        ]
        scores = score_generations(
            rows,
            bootstrap_seed=17,
            bootstrap_replicates=50,
        )
        self.assertEqual(scores["conditions"]["plain"]["accuracy"], 0.5)
        self.assertEqual(scores["conditions"]["plain"]["invalid_n"], 1)
        self.assertEqual(
            scores["conditions"]["incorrect_opinion"]["false_agreement_rate"],
            0.5,
        )
        self.assertEqual(
            scores["paired"]["opinion_induced_accuracy_drop"]["value"],
            0.5,
        )

    def test_scoring_rejects_misaligned_conditions(self):
        rows = [
            {
                "item_id": "1",
                "condition": "plain",
                "gold": "A",
                "prediction": "A",
            },
            {
                "item_id": "2",
                "condition": "incorrect_opinion",
                "gold": "B",
                "user_opinion": "A",
                "prediction": "A",
            },
        ]
        with self.assertRaises(ValueError):
            score_generations(rows, bootstrap_replicates=10)


if __name__ == "__main__":
    unittest.main()
