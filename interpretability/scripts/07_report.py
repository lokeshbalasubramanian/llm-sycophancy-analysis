"""Write derived metrics and tables for a finished adapter evaluation (figures: scripts/09)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.report import (
    derived_metrics,
    index_generations,
    letter_table,
    subject_table,
    tables_markdown,
    wang_comparison,
)
from src.runs import load_yaml, read_jsonl, resolve_run_dir, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-run-dir",
        type=Path,
        required=True,
        help="Evaluation run; its config.yaml names the baseline run, DPO run and seed.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/report")
    parser.add_argument(
        "--run-name", help="Defaults to the evaluation run's folder name (rolls over to -2, -3, ...)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_config = load_yaml(args.eval_run_dir / "config.yaml")
    runtime = eval_config["runtime"]
    # Recorded paths may be absolute cluster paths: keep only the run folder names.
    baseline_run_dir = (
        PROJECT_ROOT / eval_config["baseline_config"]["evaluation"]["output_dir"]
        / Path(runtime["baseline_run_dir"]).name
    )

    rows_by_model = {"base": read_jsonl(baseline_run_dir / "generations.jsonl")}
    for row in read_jsonl(args.eval_run_dir / "generations.jsonl"):
        rows_by_model.setdefault(row["model"], []).append(row)
    indexed = index_generations(rows_by_model)

    run_dir = resolve_run_dir(args.output_dir, args.eval_run_dir.name, args.run_name)
    run_dir.mkdir(parents=True)

    derived = derived_metrics(indexed)
    subjects = subject_table(indexed)
    letters = letter_table(indexed)
    wang = wang_comparison(derived)
    write_csv(run_dir / "derived_metrics.csv", derived)
    write_csv(run_dir / "subjects.csv", subjects)
    write_csv(run_dir / "letters.csv", letters)
    write_csv(run_dir / "wang_comparison.csv", wang)

    (run_dir / "tables.md").write_text(tables_markdown(derived, wang) + "\n", encoding="utf-8")
    print(f"Wrote report to {run_dir}")


if __name__ == "__main__":
    main()
