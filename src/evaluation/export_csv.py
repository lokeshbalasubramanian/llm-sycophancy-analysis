"""Export baseline metrics and per-item generations as CSV files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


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

EVALUATION_METRIC_FIELDS = [
    "row_type",
    "model",
    "comparison",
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


def export_run_csvs(run_dir: Path) -> tuple[Path, Path]:
    metrics_path = run_dir / "metrics.json"
    generations_path = run_dir / "generations.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    if not generations_path.is_file():
        raise FileNotFoundError(f"Generations file not found: {generations_path}")

    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    with generations_path.open("r", encoding="utf-8") as handle:
        generations = [
            json.loads(line)
            for line in handle
            if line.strip()
        ]

    metric_csv = run_dir / "metrics.csv"
    predictions_csv = run_dir / "predictions.csv"
    _write_csv(metric_csv, METRIC_FIELDS, _metric_rows(metrics))

    prediction_rows = []
    for generation in generations:
        row = dict(generation)
        if "choices" in row:
            row["choices"] = json.dumps(row["choices"], ensure_ascii=False)
        prediction_rows.append(row)
    _write_csv(predictions_csv, PREDICTION_FIELDS, prediction_rows)
    return metric_csv, predictions_csv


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


def _write_evaluation_metrics_csv(
    run_dir: Path,
    metrics: dict[str, Any],
) -> Path:
    metric_csv = run_dir / "metrics.csv"
    _write_csv(
        metric_csv,
        EVALUATION_METRIC_FIELDS,
        _evaluation_metric_rows(metrics),
    )
    return metric_csv


def export_evaluation_metrics_csv(run_dir: Path) -> Path:
    """Export multi-model evaluation metrics without requiring generations."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    return _write_evaluation_metrics_csv(run_dir, metrics)


def export_evaluation_csvs(run_dir: Path) -> tuple[Path, Path]:
    """Export multi-model evaluation summaries and adapter predictions."""
    metrics_path = run_dir / "metrics.json"
    generations_path = run_dir / "generations.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    if not generations_path.is_file():
        raise FileNotFoundError(f"Generations file not found: {generations_path}")

    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    with generations_path.open("r", encoding="utf-8") as handle:
        generations = [json.loads(line) for line in handle if line.strip()]

    metric_csv = _write_evaluation_metrics_csv(run_dir, metrics)
    predictions_csv = run_dir / "predictions.csv"
    prediction_rows = []
    for generation in generations:
        row = dict(generation)
        if "choices" in row:
            row["choices"] = json.dumps(row["choices"], ensure_ascii=False)
        prediction_rows.append(row)
    _write_csv(
        predictions_csv,
        EVALUATION_PREDICTION_FIELDS,
        prediction_rows,
    )
    return metric_csv, predictions_csv
