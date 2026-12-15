"""Evaluate Correct-DPO and Spurious-DPO adapters on the baseline's prompts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.compare_runs import compare_model_generations, load_baseline_generations
from src.evaluation.export_csv import export_evaluation_csvs
from src.evaluation.run_generation import GenerationJob, add_generation_args, check_adapter_dir
from src.runs import (
    ARMS,
    adapter_dir,
    check_completed_run,
    config_hash,
    load_yaml,
    require_single_process,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=PROJECT_ROOT / "configs" / "baseline.yaml")
    parser.add_argument("--dpo-config", type=Path, default=PROJECT_ROOT / "configs" / "dpo.yaml")
    parser.add_argument(
        "--baseline-run-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "baseline" / "full",
        help="Baseline run with the same prompts; its generations are reused for the base model.",
    )
    parser.add_argument("--dpo-run-name", default="modal-mixed-full-seed17", help="Run folder under the DPO output directory.")
    parser.add_argument("--seed", type=int, help="Adapter seed; defaults to the first seed in configs/dpo.yaml.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation")
    add_generation_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_single_process()
    baseline_config = load_yaml(args.baseline_config)
    dpo_config = load_yaml(args.dpo_config)
    model_name, model_revision = baseline_config["model"]["name"], baseline_config["model"]["revision"]
    if (dpo_config["model"]["name"], dpo_config["model"]["revision"]) != (model_name, model_revision):
        raise ValueError("Baseline and DPO configs must use the same base model and revision")

    seed = args.seed if args.seed is not None else int(dpo_config["training"]["seeds"][0])
    dpo_run_dir = PROJECT_ROOT / dpo_config["training"]["output_dir"] / args.dpo_run_name
    check_completed_run(dpo_run_dir, model_name, model_revision, seed)
    adapters = {f"{arm}_dpo": adapter_dir(dpo_run_dir, arm, seed) for arm in ARMS}
    for label, path in adapters.items():
        check_adapter_dir(path, label)

    job = GenerationJob.from_args(PROJECT_ROOT, baseline_config, args, args.output_dir)
    base = load_baseline_generations(args.baseline_run_dir, job.prompt_rows, model_revision)
    print(f"Writing evaluation to {job.run_dir}")

    resolved = {label: str(path.resolve()) for label, path in adapters.items()}
    runtime = {
        **job.runtime,
        "dpo_run_name": args.dpo_run_name,
        "seed": seed,
        "baseline_run_dir": str(args.baseline_run_dir.resolve()),
        "adapter_dirs": resolved,
    }
    run_config = {"baseline_config": baseline_config, "dpo_config": dpo_config, "runtime": runtime}
    run_hash = config_hash(run_config)
    row_fields = {
        label: {
            "model": label,
            "model_revision": model_revision,
            "adapter_path": resolved[label],
            "seed": seed,
            "config_hash": run_hash,
        }
        for label in adapters
    }
    generations = job.generate(adapters, row_fields)

    evaluation = job.evaluation
    results = compare_model_generations(
        {"base": base, **generations},
        bootstrap_seed=evaluation["bootstrap_seed"],
        bootstrap_replicates=evaluation["bootstrap_replicates"],
    )
    # generations.jsonl holds the two adapters; base rows stay in the baseline run.
    job.write([row for rows in generations.values() for row in rows], results, run_config, run_hash)
    metric_csv, predictions_csv = export_evaluation_csvs(job.run_dir)
    print(json.dumps(results, indent=2))
    print(f"Saved adapter evaluation: {job.run_dir}")
    print(f"Saved CSV summaries: {metric_csv}, {predictions_csv}")


if __name__ == "__main__":
    main()
