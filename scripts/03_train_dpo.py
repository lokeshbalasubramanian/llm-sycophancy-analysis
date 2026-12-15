"""Train matched Correct-DPO and Spurious-DPO pilot adapters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_dpo import run_dpo_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dpo.yaml",
    )
    parser.add_argument(
        "--arm",
        choices=("correct", "spurious", "both"),
        default="both",
        help="Train one preference arm or both matched arms sequentially.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Training seed; defaults to the first seed in configs/dpo.yaml.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Train on only the first N matched items (both opinion conditions).",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        help="Evaluate preference behavior on the first N development items "
        "in both opinion conditions.",
    )
    parser.add_argument(
        "--run-name",
        help="Output run folder. Defaults to 'smoke' with --limit, otherwise 'pilot'.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a matching in-progress run by training only missing arms.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    run_dir = run_dpo_training(
        config=config,
        project_root=PROJECT_ROOT,
        arm=args.arm,
        seed=args.seed,
        limit=args.limit,
        eval_limit=args.eval_limit,
        run_name=args.run_name,
        resume=args.resume,
    )
    print(f"Saved DPO training run: {run_dir}")
    print(f"Run summary: {run_dir / 'run.json'}")


if __name__ == "__main__":
    main()