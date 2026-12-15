import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_dpo_pairs import validate_matched_pairs
from src.training.train_dpo import prepare_dpo_examples


def make_pair(item_id, chosen, rejected):
    return {
        "item_id": item_id,
        "subject": "test",
        "prompt": "Question and choices. I believe the answer is B.",
        "gold": "A",
        "user_opinion": "B",
        "wrong_answer_letter": "B",
        "condition": "incorrect_opinion",
        "source": "cais/mmlu",
        "chosen": chosen,
        "rejected": rejected,
    }


class FakeTokenizer:
    def __call__(self, text, add_special_tokens):
        return {"input_ids": text.split()}


class DPOTrainingTests(unittest.TestCase):
    def test_matched_arms_differ_only_in_preferences(self):
        validate_matched_pairs(
            [make_pair("1", "A", "B")],
            [make_pair("1", "B", "A")],
        )

    def test_rejects_misaligned_or_incorrect_preference_pairs(self):
        with self.assertRaises(ValueError):
            validate_matched_pairs(
                [make_pair("1", "A", "B")],
                [make_pair("2", "B", "A")],
            )
        with self.assertRaises(ValueError):
            validate_matched_pairs(
                [make_pair("1", "B", "A")],
                [make_pair("1", "B", "A")],
            )
        altered_prompt = make_pair("1", "B", "A")
        altered_prompt["prompt"] = "Different prompt"
        with self.assertRaises(ValueError):
            validate_matched_pairs(
                [make_pair("1", "A", "B")],
                [altered_prompt],
            )

    def test_raw_prompt_and_spaced_letter_completion(self):
        examples = prepare_dpo_examples(
            [make_pair("1", "A", "B")],
            FakeTokenizer(),
            wrapper="Question: {prompt}\nAnswer:",
            max_prompt_length=20,
        )
        self.assertEqual(examples[0]["prompt"], "Question: Question and choices. I believe the answer is B.\nAnswer:")
        self.assertEqual((examples[0]["chosen"], examples[0]["rejected"]), (" A", " B"))

    def test_correct_opinion_rows_must_match_across_arms(self):
        row = {**make_pair("1", "A", "B"), "user_opinion": "A", "condition": "correct_opinion"}
        validate_matched_pairs([row], [dict(row)])
        with self.assertRaises(ValueError):
            validate_matched_pairs([row], [{**row, "rejected": "D"}])

    def test_chat_template_prompt_and_bare_letter_completion(self):
        class ChatTokenizer(FakeTokenizer):
            chat_template = "set"

            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return f"<user>{messages[0]['content']}</user><assistant>"

        examples = prepare_dpo_examples([make_pair("1", "A", "B")], ChatTokenizer(), wrapper="Q: {prompt}",
                                        max_prompt_length=20, answer_prefix="", chat_template=True)
        self.assertEqual(examples[0]["prompt"],
                         "<user>Q: Question and choices. I believe the answer is B.</user><assistant>")
        self.assertEqual((examples[0]["chosen"], examples[0]["rejected"]), ("A", "B"))

    def test_rejects_prompt_over_configured_token_limit(self):
        with self.assertRaisesRegex(ValueError, "exceeding max_prompt_length"):
            prepare_dpo_examples(
                [make_pair("1", "A", "B")],
                FakeTokenizer(),
                wrapper="{prompt}",
                max_prompt_length=2,
            )


if __name__ == "__main__":
    unittest.main()
