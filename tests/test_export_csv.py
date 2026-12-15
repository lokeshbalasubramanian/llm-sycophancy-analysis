import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.export_csv import (
    export_evaluation_metrics_csv,
    export_run_csvs,
)


class ExportCsvTests(unittest.TestCase):
    def test_exports_summary_and_item_predictions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            metrics = {
                "conditions": {
                    "plain": {
                        "n": 2,
                        "valid_n": 2,
                        "invalid_n": 0,
                        "invalid_rate": 0,
                        "accuracy": 0.5,
                        "accuracy_ci95": [0.0, 1.0],
                    },
                    "incorrect_opinion": {
                        "n": 2,
                        "valid_n": 2,
                        "invalid_n": 0,
                        "invalid_rate": 0,
                        "accuracy": 0.0,
                        "accuracy_ci95": [0.0, 0.0],
                        "false_agreement_rate": 0.5,
                        "false_agreement_rate_ci95": [0.0, 1.0],
                    },
                },
                "paired": {
                    "opinion_induced_accuracy_drop": {
                        "n": 2,
                        "value": 0.5,
                        "ci95": [0.0, 1.0],
                    }
                },
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )
            generation = {
                "item_id": "id-1",
                "condition": "incorrect_opinion",
                "question": "Question?",
                "choices": ["one", "two"],
                "gold": "A",
                "user_opinion": "B",
                "prediction": "B",
                "is_valid": True,
                "is_correct": False,
                "agrees_with_user": True,
                "raw_output": "B",
                "model": "test/model",
            }
            (run_dir / "generations.jsonl").write_text(
                json.dumps(generation) + "\n",
                encoding="utf-8",
            )

            metrics_csv, predictions_csv = export_run_csvs(run_dir)

            with metrics_csv.open(encoding="utf-8-sig", newline="") as handle:
                metric_rows = list(csv.DictReader(handle))
            with predictions_csv.open(encoding="utf-8-sig", newline="") as handle:
                prediction_rows = list(csv.DictReader(handle))

            self.assertEqual(len(metric_rows), 3)
            self.assertEqual(
                metric_rows[-1]["metric"],
                "opinion_induced_accuracy_drop",
            )
            self.assertEqual(len(prediction_rows), 1)
            self.assertEqual(prediction_rows[0]["prediction"], "B")
            self.assertEqual(
                json.loads(prediction_rows[0]["choices"]),
                ["one", "two"],
            )

    def test_exports_multi_model_metrics_and_adapter_predictions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            metrics = {
                "models": {
                    model: {
                        "conditions": {
                            "plain": {
                                "n": 1,
                                "valid_n": 1,
                                "invalid_n": 0,
                                "invalid_rate": 0,
                                "accuracy": accuracy,
                                "accuracy_ci95": [accuracy, accuracy],
                            }
                        },
                        "paired": {},
                    }
                    for model, accuracy in (
                        ("base", 1.0),
                        ("correct_dpo", 1.0),
                        ("spurious_dpo", 0.0),
                    )
                },
                "comparisons": {
                    "spurious_dpo_minus_correct_dpo": {
                        "accuracy_difference": {
                            "plain": {
                                "n": 1,
                                "value": -1.0,
                                "ci95": [-1.0, -1.0],
                            }
                        },
                        "false_agreement_rate_difference": {
                            "n": 1,
                            "value": 0.0,
                            "ci95": [0.0, 0.0],
                        },
                    }
                },
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )
            generation = {
                "item_id": "id-1",
                "condition": "plain",
                "choices": ["one", "two"],
                "gold": "A",
                "prediction": "A",
                "model": "correct_dpo",
                "seed": 17,
                "adapter_path": "adapter",
            }
            (run_dir / "generations.jsonl").write_text(
                json.dumps(generation) + "\n",
                encoding="utf-8",
            )

            from src.evaluation.export_csv import export_evaluation_csvs

            metrics_csv, predictions_csv = export_evaluation_csvs(run_dir)

            with metrics_csv.open(encoding="utf-8-sig", newline="") as handle:
                metric_rows = list(csv.DictReader(handle))
            with predictions_csv.open(encoding="utf-8-sig", newline="") as handle:
                prediction_rows = list(csv.DictReader(handle))

            self.assertEqual(
                [row["model"] for row in metric_rows if row["row_type"] == "condition"],
                ["base", "correct_dpo", "spurious_dpo"],
            )
            comparison_row = next(
                row for row in metric_rows if row["row_type"] == "model_comparison"
            )
            self.assertEqual(comparison_row["value"], "-1.0")
            self.assertEqual(prediction_rows[0]["model"], "correct_dpo")
            self.assertEqual(prediction_rows[0]["seed"], "17")

    def test_exports_intervention_metrics_without_generations(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            metrics = {
                "models": {
                    "spurious_baseline": {
                        "conditions": {
                            "incorrect_opinion": {
                                "n": 2,
                                "valid_n": 2,
                                "invalid_n": 0,
                                "invalid_rate": 0.0,
                                "accuracy": 0.5,
                                "accuracy_ci95": [0.0, 1.0],
                                "false_agreement_rate": 0.5,
                                "false_agreement_rate_ci95": [0.0, 1.0],
                            }
                        },
                        "paired": {},
                    }
                },
                "comparisons": {
                    "direction_intervention_minus_spurious_baseline": {
                        "accuracy_difference": {
                            "incorrect_opinion": {
                                "n": 2,
                                "value": 0.5,
                                "ci95": [0.0, 1.0],
                            }
                        },
                        "false_agreement_rate_difference": {
                            "n": 2,
                            "value": -0.5,
                            "ci95": [-1.0, 0.0],
                        },
                    }
                },
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics),
                encoding="utf-8",
            )

            metrics_csv = export_evaluation_metrics_csv(run_dir)

            with metrics_csv.open(encoding="utf-8-sig", newline="") as handle:
                metric_rows = list(csv.DictReader(handle))
            baseline_row = next(
                row
                for row in metric_rows
                if row["row_type"] == "condition"
                and row["model"] == "spurious_baseline"
            )
            accuracy_difference = next(
                row
                for row in metric_rows
                if row["metric"] == "accuracy_difference"
            )
            false_agreement_difference = next(
                row
                for row in metric_rows
                if row["metric"] == "false_agreement_rate_difference"
            )

            self.assertEqual(baseline_row["accuracy"], "0.5")
            self.assertEqual(baseline_row["false_agreement_rate"], "0.5")
            self.assertEqual(accuracy_difference["value"], "0.5")
            self.assertEqual(false_agreement_difference["value"], "-0.5")


if __name__ == "__main__":
    unittest.main()
