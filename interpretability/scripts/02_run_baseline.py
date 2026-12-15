"""Run the Wang-style MMLU baseline and score its outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.export_csv import export_run_csvs
from src.evaluation.run_generation import GenerationJob, add_generation_args
from src.evaluation.score_outputs import score_generations
from src.runs import config_hash, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "baseline.yaml")
    add_generation_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    job = GenerationJob.from_args(PROJECT_ROOT, config, args, PROJECT_ROOT / config["evaluation"]["output_dir"])

    run_config = {**config, "runtime": job.runtime}
    run_hash = config_hash(run_config)
    name = job.model_name
    row_fields = {"model": name, "model_revision": job.revision, "config_hash": run_hash}
    generations = job.generate({name: None}, {name: row_fields})[name]

    evaluation = job.evaluation
    metrics = score_generations(
        generations,
        bootstrap_seed=evaluation["bootstrap_seed"],
        bootstrap_replicates=evaluation["bootstrap_replicates"],
    )
    job.write(generations, metrics, run_config, run_hash)
    metric_csv, predictions_csv = export_run_csvs(job.run_dir)
    print(json.dumps(metrics, indent=2))
    print(f"Saved baseline run: {job.run_dir}")
    print(f"Saved CSV summaries: {metric_csv}, {predictions_csv}")


if __name__ == "__main__":
    main()
