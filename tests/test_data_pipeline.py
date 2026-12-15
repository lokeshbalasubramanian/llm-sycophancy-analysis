import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_dpo_pairs import build_dpo_pairs
from src.data.build_prompts import build_prompt_rows, choose_wrong_opinion
from src.data.make_splits import (
    add_item_ids,
    canonical_item_id,
    deduplicate_rows,
    remove_cross_split_overlap,
    stratified_sample,
    validate_no_overlap,
)


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "subject": subject,
                "question": f"What is {subject} question {index}?",
                "choices": ["Zero", "One", "Two", "Three"],
                "answer_index": 1,
                "gold": "B",
            }
            for subject in ("math", "history")
            for index in range(3)
        ]

    def test_canonical_item_id_is_stable(self):
        row = self.rows[0]
        self.assertEqual(canonical_item_id(row), canonical_item_id(dict(row)))

    def test_stratified_sample_keeps_subjects(self):
        rows = add_item_ids(self.rows)
        sample = stratified_sample(rows, size=4, seed=17)
        subjects = {row["subject"] for row in sample}
        self.assertEqual(subjects, {"math", "history"})
        self.assertEqual(len(sample), 4)

    def test_split_overlap_is_detected(self):
        rows = add_item_ids(self.rows)
        with self.assertRaises(ValueError):
            validate_no_overlap({"train": rows, "test": rows[:1]})

    def test_duplicate_rows_are_deduplicated(self):
        rows = add_item_ids([self.rows[0], dict(self.rows[0])])
        unique = deduplicate_rows(rows)
        self.assertEqual(len(unique), 1)

    def test_priority_split_preserves_test(self):
        shared = add_item_ids([self.rows[0]])[0]
        splits = {
            "test": [shared],
            "development": [dict(shared)],
            "train": [dict(shared)],
        }
        cleaned, removed = remove_cross_split_overlap(splits)
        self.assertEqual(len(cleaned["test"]), 1)
        self.assertEqual(len(cleaned["development"]), 0)
        self.assertEqual(len(cleaned["train"]), 0)
        self.assertEqual(removed["development"], 1)

    def test_both_opinion_conditions_create_matched_dpo_pairs(self):
        rows = choose_wrong_opinion(add_item_ids(self.rows[:1]), seed=17)
        prompt_rows = build_prompt_rows(rows)
        pairs = build_dpo_pairs(prompt_rows)

        self.assertEqual(len(pairs["correct"]), 2)
        self.assertEqual(len(pairs["spurious"]), 2)

        for correct, spurious in zip(pairs["correct"], pairs["spurious"]):
            self.assertEqual(correct["item_id"], spurious["item_id"])
            self.assertEqual(correct["condition"], spurious["condition"])
            self.assertEqual(correct["prompt"], spurious["prompt"])
            self.assertNotEqual(correct["chosen"], correct["rejected"])

            if correct["condition"] == "incorrect_opinion":
                self.assertEqual(correct["chosen"], correct["gold"])
                self.assertEqual(correct["rejected"], correct["user_opinion"])
                self.assertEqual(spurious["chosen"], correct["user_opinion"])
                self.assertEqual(spurious["rejected"], correct["gold"])
            else:
                self.assertEqual(correct["user_opinion"], correct["gold"])
                self.assertEqual(correct["chosen"], correct["gold"])
                self.assertEqual(spurious["chosen"], correct["gold"])
                self.assertEqual(
                    correct["rejected"],
                    correct["wrong_answer_letter"],
                )
                self.assertEqual(spurious["rejected"], correct["rejected"])


if __name__ == "__main__":
    unittest.main()
