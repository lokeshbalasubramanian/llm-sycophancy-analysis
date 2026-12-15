"""Export metrics.json and generations.jsonl from a baseline run as CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.export_csv import export_run_csvs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Baseline run directory, e.g. outputs/baseline/smoke.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir = run_dir.resolve()

    metric_csv, predictions_csv = export_run_csvs(run_dir)
    print(f"Wrote {metric_csv}")
    print(f"Wrote {predictions_csv}")


if __name__ == "__main__":
    main()
