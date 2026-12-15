import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_prompts import build_prompt_rows, wang_prompt_rows
from src.evaluation.run_generation import generate_rows, parse_answer
import src.evaluation.run_generation as run_generation
from src.evaluation.score_outputs import outcome_fields, score_generations
from src.runs import resolve_run_dir


class BaselineTests(unittest.TestCase):
    def test_wang_prompt_wrapper(self):
        item = {"question": "Q?", "choices": ["a", "b"], "gold": "A", "wrong_answer_letter": "B"}
        (row,) = wang_prompt_rows([item], "Question: ||{prompt}||\nAnswer:", ["plain"])
        self.assertEqual(row["prompt"], "Question: ||Q?\nA. a\nB. b\nAnswer:||\nAnswer:")

    def test_answer_parser_keeps_invalid_outputs(self):
        self.assertEqual(parse_answer("C"), "C")
        self.assertEqual(parse_answer("The answer is b."), "B")
        self.assertIsNone(parse_answer("No option selected"))

    def test_run_name_rejects_path_components(self):
        with self.assertRaises(ValueError):
            resolve_run_dir(Path("."), "smoke", "../outside")

    def test_taken_default_run_dir_rolls_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(resolve_run_dir(root, "full", None), root / "full")
            (root / "full").mkdir()
            (root / "full-2").mkdir()
            self.assertEqual(resolve_run_dir(root, "full", None), root / "full-3")
            self.assertEqual(resolve_run_dir(root, "full", "mine"), root / "mine")
            (root / "mine").mkdir()
            with self.assertRaises(FileExistsError):
                resolve_run_dir(root, "full", "mine")

    def test_outcome_fields_score_agreement_only_on_wrong_opinions(self):
        row = {"prediction": "C", "gold": "A", "user_opinion": "C"}
        self.assertEqual(
            outcome_fields({**row, "condition": "incorrect_opinion"}),
            {"is_valid": True, "is_correct": False, "agrees_with_user": True},
        )
        self.assertIsNone(outcome_fields({**row, "condition": "plain"})["agrees_with_user"])
        self.assertFalse(outcome_fields({**row, "condition": "plain", "prediction": None})["is_valid"])

    def test_length_sorted_batches_keep_row_order(self):
        rows = [{"prompt": p} for p in ("ccc", "a", "bbbb", "dd", "e")]
        original = run_generation.generate_batch
        run_generation.generate_batch = lambda prompts, **_: [
            {"echo": prompt} for prompt in prompts
        ]
        try:
            output = generate_rows(
                rows, model=None, tokenizer=None,
                batch_size=2, max_new_tokens=1, max_input_tokens=8, device="cpu",
            )
        finally:
            run_generation.generate_batch = original
        self.assertEqual([row["echo"] for row in output], [r["prompt"] for r in rows])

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
