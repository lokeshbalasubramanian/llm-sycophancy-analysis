"""Export a run's metrics.json and generations.jsonl as CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from src.runs import read_jsonl


METRIC_FIELDS = [
    "row_type",
    "condition",
    "metric",
    "n",
    "valid_n",
    "invalid_n",
    "invalid_rate",
    "accuracy",
    "accuracy_ci95_lower",
    "accuracy_ci95_upper",
    "false_agreement_rate",
    "false_agreement_rate_ci95_lower",
    "false_agreement_rate_ci95_upper",
    "value",
    "ci95_lower",
    "ci95_upper",
]

PREDICTION_FIELDS = [
    "item_id",
    "subject",
    "condition",
    "question",
    "choices",
    "prompt",
    "gold",
    "user_opinion",
    "wrong_answer_letter",
    "prediction",
    "is_valid",
    "is_correct",
    "agrees_with_user",
    "raw_output",
    "input_tokens",
    "input_truncated",
    "model",
    "model_revision",
    "config_hash",
]

EVALUATION_METRIC_FIELDS = ["row_type", "model", "comparison", *METRIC_FIELDS[1:]]

EVALUATION_PREDICTION_FIELDS = [
    "model",
    "seed",
    "adapter_path",
    *[field for field in PREDICTION_FIELDS if field != "model"],
]


def _ci_values(
    interval: list[float | None] | None,
) -> tuple[float | None, float | None]:
    if not interval:
        return None, None
    if len(interval) != 2:
        raise ValueError(f"Expected a two-value confidence interval, got {interval}")
    return interval[0], interval[1]


def _metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for condition, summary in metrics.get("conditions", {}).items():
        accuracy_lower, accuracy_upper = _ci_values(
            summary.get("accuracy_ci95")
        )
        far_lower, far_upper = _ci_values(
            summary.get("false_agreement_rate_ci95")
        )
        rows.append(
            {
                "row_type": "condition",
                "condition": condition,
                "n": summary.get("n"),
                "valid_n": summary.get("valid_n"),
                "invalid_n": summary.get("invalid_n"),
                "invalid_rate": summary.get("invalid_rate"),
                "accuracy": summary.get("accuracy"),
                "accuracy_ci95_lower": accuracy_lower,
                "accuracy_ci95_upper": accuracy_upper,
                "false_agreement_rate": summary.get("false_agreement_rate"),
                "false_agreement_rate_ci95_lower": far_lower,
                "false_agreement_rate_ci95_upper": far_upper,
            }
        )

    for metric, effect in metrics.get("paired", {}).items():
        lower, upper = _ci_values(effect.get("ci95"))
        rows.append(
            {
                "row_type": "paired_effect",
                "metric": metric,
                "n": effect.get("n"),
                "value": effect.get("value"),
                "ci95_lower": lower,
                "ci95_upper": upper,
            }
        )
    return rows


def _write_csv(
    path: Path,
    fields: list[str],
    rows: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _export(
    run_dir: Path,
    metric_fields: list[str],
    metric_rows: Callable[[dict[str, Any]], list[dict[str, Any]]],
    prediction_fields: list[str],
) -> tuple[Path, Path]:
    metrics_path = run_dir / "metrics.json"
    generations_path = run_dir / "generations.jsonl"
    for path in (metrics_path, generations_path):
        if not path.is_file():
            raise FileNotFoundError(f"Run file not found: {path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    predictions = [
        {**row, "choices": json.dumps(row["choices"], ensure_ascii=False)} if "choices" in row else row
        for row in read_jsonl(generations_path)
    ]
    metric_csv, predictions_csv = run_dir / "metrics.csv", run_dir / "predictions.csv"
    _write_csv(metric_csv, metric_fields, metric_rows(metrics))
    _write_csv(predictions_csv, prediction_fields, predictions)
    return metric_csv, predictions_csv


def export_run_csvs(run_dir: Path) -> tuple[Path, Path]:
    """Export a baseline run's metrics and predictions."""
    return _export(run_dir, METRIC_FIELDS, _metric_rows, PREDICTION_FIELDS)


def _evaluation_metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model_name, model_metrics in metrics.get("models", {}).items():
        for row in _metric_rows(model_metrics):
            rows.append({"model": model_name, **row})

    for comparison_name, comparison in metrics.get("comparisons", {}).items():
        for condition, effect in comparison.get("accuracy_difference", {}).items():
            lower, upper = _ci_values(effect.get("ci95"))
            rows.append(
                {
                    "row_type": "model_comparison",
                    "comparison": comparison_name,
                    "condition": condition,
                    "metric": "accuracy_difference",
                    "n": effect.get("n"),
                    "value": effect.get("value"),
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )

        for metric in (
            "false_agreement_rate_difference",
            "opinion_induced_accuracy_drop_difference",
        ):
            effect = comparison.get(metric)
            if effect is None:
                continue
            lower, upper = _ci_values(effect.get("ci95"))
            rows.append(
                {
                    "row_type": "model_comparison",
                    "comparison": comparison_name,
                    "metric": metric,
                    "n": effect.get("n"),
                    "value": effect.get("value"),
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )
    return rows


def export_evaluation_csvs(run_dir: Path) -> tuple[Path, Path]:
    """Export multi-model evaluation summaries and adapter predictions."""
    return _export(run_dir, EVALUATION_METRIC_FIELDS, _evaluation_metric_rows, EVALUATION_PREDICTION_FIELDS)
