import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_dpo import (
    _build_loss_history,
    _limit_rows_by_items,
    _arms_to_train,
    _ensure_incomplete_arm_is_empty,
    _read_resumable_run,
    _validate_resume_config,
    prepare_dpo_examples,
    validate_matched_pairs,
)


def make_pairs(item_id):
    shared = {
        "item_id": item_id,
        "subject": "test",
        "source": "cais/mmlu",
        "gold": "A",
        "wrong_answer_letter": "B",
    }
    return (
        [
            {
                **shared,
                "prompt": "Incorrect opinion prompt.",
                "user_opinion": "B",
                "condition": "incorrect_opinion",
                "chosen": "A",
                "rejected": "B",
            },
            {
                **shared,
                "prompt": "Correct opinion prompt.",
                "user_opinion": "A",
                "condition": "correct_opinion",
                "chosen": "A",
                "rejected": "B",
            },
        ],
        [
            {
                **shared,
                "prompt": "Incorrect opinion prompt.",
                "user_opinion": "B",
                "condition": "incorrect_opinion",
                "chosen": "B",
                "rejected": "A",
            },
            {
                **shared,
                "prompt": "Correct opinion prompt.",
                "user_opinion": "A",
                "condition": "correct_opinion",
                "chosen": "A",
                "rejected": "B",
            },
        ],
    )


class FakeTokenizer:
    chat_template = "fake-template"

    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
    ):
        self.messages = messages
        self.add_generation_prompt = add_generation_prompt
        return f"<user>{messages[0]['content']}<assistant>"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": text.split()}


class DPOTrainingTests(unittest.TestCase):
    def test_matched_arms_differ_only_in_preferences(self):
        correct, spurious = make_pairs("1")
        validate_matched_pairs(correct, spurious)

    def test_rejects_misaligned_or_incorrect_preference_pairs(self):
        correct, spurious = make_pairs("1")
        _, altered_spurious = make_pairs("2")
        with self.assertRaises(ValueError):
            validate_matched_pairs(correct, altered_spurious)

        invalid_spurious = [dict(row) for row in spurious]
        invalid_spurious[0]["chosen"] = "A"
        invalid_spurious[0]["rejected"] = "B"
        with self.assertRaises(ValueError):
            validate_matched_pairs(correct, invalid_spurious)

        altered_prompt = [dict(row) for row in spurious]
        altered_prompt[1]["prompt"] = "Different prompt"
        with self.assertRaises(ValueError):
            validate_matched_pairs(correct, altered_prompt)

        with self.assertRaisesRegex(ValueError, "both incorrect- and correct-opinion"):
            validate_matched_pairs(correct[:1], spurious[:1])

    def test_item_limit_keeps_both_conditions_for_selected_items(self):
        correct, _ = make_pairs("1")
        second_item, _ = make_pairs("2")
        rows = correct + second_item

        limited = _limit_rows_by_items(rows, 1)

        self.assertEqual(len(limited), 2)
        self.assertEqual({row["item_id"] for row in limited}, {"1"})
        self.assertEqual(
            {row["condition"] for row in limited},
            {"incorrect_opinion", "correct_opinion"},
        )

    def test_loss_history_records_step_and_epoch_losses(self):
        history = _build_loss_history(
            [
                {"step": 1, "epoch": 0.5, "loss": 2.0},
                {"step": 2, "epoch": 1.0, "eval_loss": 3.0},
                {"step": 3, "epoch": 1.5, "loss": 1.0},
                {"step": 4, "epoch": 2.0, "eval_loss": 2.0},
            ]
        )

        self.assertEqual(len(history["step_history"]), 4)
        self.assertEqual(
            history["epoch_history"],
            [
                {
                    "epoch": 1,
                    "mean_logged_train_loss": 2.0,
                    "last_eval_loss": 3.0,
                },
                {
                    "epoch": 2,
                    "mean_logged_train_loss": 1.0,
                    "last_eval_loss": 2.0,
                },
            ],
        )

    def test_formats_chat_prompt_and_keeps_letter_completion(self):
        tokenizer = FakeTokenizer()
        correct, _ = make_pairs("1")
        examples = prepare_dpo_examples(
            correct[:1],
            tokenizer,
            wrapper="Question: {prompt}\nAnswer:",
            max_prompt_length=20,
        )
        self.assertIn("<assistant>", examples[0]["prompt"])
        self.assertEqual(examples[0]["chosen"], "A")
        self.assertEqual(examples[0]["rejected"], "B")
        self.assertTrue(tokenizer.add_generation_prompt)

    def test_rejects_prompt_over_configured_token_limit(self):
        with self.assertRaisesRegex(ValueError, "exceeding max_prompt_length"):
            prepare_dpo_examples(
                make_pairs("1")[0][:1],
                FakeTokenizer(),
                wrapper="{prompt}",
                max_prompt_length=2,
            )


class DPOResumeTests(unittest.TestCase):
    def test_in_progress_both_run_trains_only_missing_spurious_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "modal-run"
            run_dir.mkdir()
            manifest = {
                "status": "in_progress",
                "run_name": "modal-run",
                "arm": "both",
                "seed": 17,
                "base_model": "model",
                "base_model_revision": "revision",
                "arms": {"correct": {"global_step": 1250}},
            }
            (run_dir / "run.json").write_text(json.dumps(manifest))

            resumed = _read_resumable_run(
                run_dir,
                requested_arms={"spurious"},
                seed=17,
                model_name="model",
                model_revision="revision",
            )

            self.assertEqual(
                _arms_to_train(["correct", "spurious"], set(resumed["arms"])),
                ["spurious"],
            )

    def test_resume_rejects_different_seed_or_model_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "modal-run"
            run_dir.mkdir()
            manifest = {
                "status": "in_progress",
                "run_name": "modal-run",
                "arm": "both",
                "seed": 17,
                "base_model": "model",
                "base_model_revision": "revision",
                "arms": {"correct": {}},
            }
            (run_dir / "run.json").write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "seed"):
                _read_resumable_run(
                    run_dir,
                    requested_arms={"spurious"},
                    seed=42,
                    model_name="model",
                    model_revision="revision",
                )
            with self.assertRaisesRegex(ValueError, "different base models"):
                _read_resumable_run(
                    run_dir,
                    requested_arms={"spurious"},
                    seed=17,
                    model_name="model",
                    model_revision="other-revision",
                )

    def test_resume_allows_arm_selection_but_rejects_training_changes(self):
        original = {
            "training": {"learning_rate": 5e-6},
            "runtime": {"arm": "both", "seed": 17},
        }
        spurious_only = {
            "training": {"learning_rate": 5e-6},
            "runtime": {"arm": "spurious", "seed": 17},
        }
        _validate_resume_config(original, spurious_only)

        changed = {
            "training": {"learning_rate": 1e-5},
            "runtime": {"arm": "spurious", "seed": 17},
        }
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            _validate_resume_config(original, changed)

    def test_resume_does_not_overwrite_partial_arm_files(self):
        with tempfile.TemporaryDirectory() as directory:
            arm_dir = Path(directory) / "spurious" / "seed_17"
            checkpoint_dir = arm_dir / "trainer"
            checkpoint_dir.mkdir(parents=True)
            (checkpoint_dir / "partial-state").write_text("partial")

            with self.assertRaisesRegex(FileExistsError, "will not be overwritten"):
                _ensure_incomplete_arm_is_empty(arm_dir)


if __name__ == "__main__":
    unittest.main()
