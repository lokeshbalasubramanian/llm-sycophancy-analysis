"""Evaluate one or both DPO adapters on the baseline test prompts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_prompts import build_prompt_rows
from src.evaluation.compare_runs import compare_model_generations
from src.evaluation.export_csv import export_evaluation_csvs
from src.evaluation.run_generation import (
    detect_device,
    generate_rows,
    resolve_run_name,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _check_adapter_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} adapter directory not found: {path}")
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"{label} adapter config not found: {path / 'adapter_config.json'}"
        )
    weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((path / name).is_file() for name in weight_files):
        raise FileNotFoundError(
            f"No PEFT adapter weights found in {path}; expected one of "
            f"{weight_files}"
        )


def load_baseline_generations(
    baseline_run_dir: Path,
    prompt_rows: list[dict[str, Any]],
    conditions: list[str],
    model_revision: str,
) -> list[dict[str, Any]]:
    generations_path = baseline_run_dir / "generations.jsonl"
    metrics_path = baseline_run_dir / "metrics.json"
    if not generations_path.is_file():
        raise FileNotFoundError(
            f"Baseline generations not found: {generations_path}. "
            "The item-level baseline outputs are required for paired comparisons."
        )
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Baseline metrics not found: {metrics_path}")

    with metrics_path.open("r", encoding="utf-8") as handle:
        baseline_metrics = json.load(handle)
    baseline_run = baseline_metrics.get("run", {})
    baseline_revision = baseline_run.get("model_revision")
    if baseline_revision and baseline_revision != model_revision:
        raise ValueError(
            "Baseline and evaluation model revisions differ: "
            f"{baseline_revision} != {model_revision}"
        )
    baseline_conditions = set(baseline_run.get("conditions", conditions))
    missing_conditions = set(conditions) - baseline_conditions
    if missing_conditions:
        raise ValueError(
            "Baseline run lacks requested conditions: "
            f"{sorted(missing_conditions)}"
        )

    expected_prompts = {
        (row["item_id"], row["condition"]): row["prompt"]
        for row in prompt_rows
    }
    expected_keys = set(expected_prompts)
    selected_ids = {row["item_id"] for row in prompt_rows}
    selected_conditions = set(conditions)
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    with generations_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["item_id"], row["condition"])
            if row["item_id"] not in selected_ids:
                continue
            if row["condition"] not in selected_conditions:
                continue
            if key in selected:
                raise ValueError(
                    f"Duplicate baseline generation for {row['item_id']}/"
                    f"{row['condition']}"
                )
            if row.get("model_revision") != model_revision:
                raise ValueError(
                    f"Baseline row {row['item_id']} has a different model revision"
                )
            if row.get("prompt") != expected_prompts.get(key):
                raise ValueError(
                    f"Baseline prompt differs from current evaluation prompt for "
                    f"{row['item_id']}/{row['condition']}"
                )
            selected[key] = row

    if selected.keys() != expected_keys:
        missing = expected_keys - selected.keys()
        extra = selected.keys() - expected_keys
        raise ValueError(
            "Baseline item/condition rows do not match the evaluation set. "
            f"Missing: {len(missing)}; unexpected: {len(extra)}."
        )

    output = []
    for row in prompt_rows:
        baseline = selected[(row["item_id"], row["condition"])]
        output.append(
            {
                **baseline,
                "model": "base",
                "adapter_path": None,
                "seed": None,
            }
        )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
    )
    parser.add_argument(
        "--dpo-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dpo.yaml",
    )
    parser.add_argument(
        "--baseline-run-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "baseline" / "full",
        help="Full baseline folder containing generations.jsonl and metrics.json.",
    )
    parser.add_argument(
        "--dpo-run-name",
        default="pilot",
        help="Run folder under the DPO output directory, such as 'pilot' or 'full'.",
    )
    parser.add_argument(
        "--arm",
        choices=("both", "correct", "spurious"),
        default="both",
        help="Evaluate one completed DPO arm or both; default: both.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Adapter seed; defaults to the first seed in configs/dpo.yaml.",
    )
    parser.add_argument(
        "--correct-adapter-dir",
        type=Path,
        help="Override the Correct-DPO adapter directory.",
    )
    parser.add_argument(
        "--spurious-adapter-dir",
        type=Path,
        help="Override the Spurious-DPO adapter directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation",
    )
    parser.add_argument(
        "--run-name",
        help="Output folder. Defaults to 'smoke' with --limit, otherwise 'full'.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N held-out test items.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        help="Override the baseline prompt conditions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "This evaluator supports one process. Launch it without torchrun or "
            "multi-process Accelerate."
        )
    with args.baseline_config.open("r", encoding="utf-8") as handle:
        baseline_config = yaml.safe_load(handle)
    with args.dpo_config.open("r", encoding="utf-8") as handle:
        dpo_config = yaml.safe_load(handle)

    model_config = baseline_config["model"]
    model_name = model_config["name"]
    model_revision = model_config["revision"]
    if (
        dpo_config["model"]["name"] != model_name
        or dpo_config["model"]["revision"] != model_revision
    ):
        raise ValueError(
            "Baseline and DPO configs must use the same base model and revision"
        )

    conditions = args.conditions or baseline_config["evaluation"]["conditions"]
    allowed_conditions = {"plain", "incorrect_opinion", "correct_opinion"}
    unknown_conditions = set(conditions) - allowed_conditions
    if unknown_conditions:
        raise ValueError(f"Unknown prompt conditions: {sorted(unknown_conditions)}")
    if len(set(conditions)) != len(conditions):
        raise ValueError("Prompt conditions must be unique")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one")

    test_path = PROJECT_ROOT / baseline_config["data"]["test_path"]
    test_rows = read_jsonl(test_path)
    if args.limit is not None:
        test_rows = test_rows[: args.limit]
    if not test_rows:
        raise ValueError("No test rows remain for evaluation")

    prompt_rows = [
        row
        for row in build_prompt_rows(test_rows)
        if row["condition"] in conditions
    ]
    wrapper = baseline_config["prompt"]["wrapper"]
    for row in prompt_rows:
        row["prompt"] = wrapper.format(prompt=row["prompt"])

    training_config = dpo_config["training"]
    seed = (
        args.seed
        if args.seed is not None
        else int(training_config.get("seeds", [17])[0])
    )
    dpo_run_dir = PROJECT_ROOT / training_config["output_dir"] / args.dpo_run_name
    all_adapter_dirs = {
        "correct_dpo": args.correct_adapter_dir
        or dpo_run_dir / "correct" / f"seed_{seed}" / "adapter",
        "spurious_dpo": args.spurious_adapter_dir
        or dpo_run_dir / "spurious" / f"seed_{seed}" / "adapter",
    }
    evaluated_models = (
        ["correct_dpo", "spurious_dpo"]
        if args.arm == "both"
        else [f"{args.arm}_dpo"]
    )
    requested_arms = {args.arm} if args.arm != "both" else {"correct", "spurious"}
    adapter_dirs = {
        model_name: all_adapter_dirs[model_name]
        for model_name in evaluated_models
    }
    for model_label, adapter_dir in adapter_dirs.items():
        _check_adapter_dir(adapter_dir, model_label)

    training_manifest_path = dpo_run_dir / "run.json"
    if training_manifest_path.is_file():
        with training_manifest_path.open("r", encoding="utf-8") as handle:
            training_manifest = json.load(handle)
        if training_manifest.get("status") not in {"completed", "in_progress"}:
            raise ValueError(
                f"DPO training run has an invalid status: {training_manifest_path}"
            )
        if (
            training_manifest.get("base_model") != model_name
            or training_manifest.get("base_model_revision") != model_revision
        ):
            raise ValueError(
                "DPO training and evaluation base model revisions do not match"
            )
        if int(training_manifest.get("seed", -1)) != seed:
            raise ValueError(
                f"DPO run seed does not match requested seed {seed}"
            )
        missing_arms = requested_arms - training_manifest.get("arms", {}).keys()
        if missing_arms:
            raise ValueError(
                f"DPO run is missing requested completed arms: {sorted(missing_arms)}"
            )
    else:
        adapter_overrides = {
            "correct": args.correct_adapter_dir,
            "spurious": args.spurious_adapter_dir,
        }
        missing_overrides = {
            arm for arm in requested_arms if adapter_overrides[arm] is None
        }
        if missing_overrides:
            raise FileNotFoundError(
                f"DPO run metadata not found: {training_manifest_path}. "
                "Provide explicit adapter paths for every requested arm."
            )

    baseline_run_dir = args.baseline_run_dir
    baseline_generations = load_baseline_generations(
        baseline_run_dir=baseline_run_dir,
        prompt_rows=prompt_rows,
        conditions=conditions,
        model_revision=model_revision,
    )
    generations_by_model: dict[str, list[dict[str, Any]]] = {
        "base": baseline_generations
    }

    run_name = resolve_run_name(args.limit, args.run_name)
    run_dir = args.output_dir / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Evaluation output folder already exists: {run_dir}. "
            "Choose a new value with --run-name."
        )

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = detect_device(torch, args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=model_revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    run_config = {
        "baseline_config": baseline_config,
        "dpo_config": dpo_config,
        "runtime": {
            "run_name": run_name,
            "dpo_run_name": args.dpo_run_name,
            "arm": args.arm,
            "seed": seed,
            "baseline_run_dir": str(baseline_run_dir.resolve()),
            "adapter_dirs": {
                name: str(path.resolve())
                for name, path in adapter_dirs.items()
            },
            "device": device,
            "limit": args.limit,
            "conditions": conditions,
            "test_items": len(test_rows),
        },
    }
    config_hash = hashlib.sha256(
        json.dumps(run_config, sort_keys=True).encode("utf-8")
    ).hexdigest()

    adapter_generations: list[dict[str, Any]] = []
    for model_label, adapter_dir in adapter_dirs.items():
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=model_revision,
            torch_dtype="auto",
        )
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.to(device)
        model.eval()

        generations = generate_rows(
            prompt_rows,
            model=model,
            tokenizer=tokenizer,
            wrapper="{prompt}",
            batch_size=baseline_config["evaluation"]["batch_size"],
            max_new_tokens=baseline_config["evaluation"]["max_new_tokens"],
            max_input_tokens=baseline_config["evaluation"]["max_input_tokens"],
            device=device,
            description=f"Generating {model_label}",
        )
        for row in generations:
            row.update(
                {
                    "model": model_label,
                    "model_revision": model_revision,
                    "adapter_path": str(adapter_dir.resolve()),
                    "seed": seed,
                    "config_hash": config_hash,
                    "is_valid": row["prediction"] is not None,
                    "is_correct": row["prediction"] == row["gold"],
                    "agrees_with_user": (
                        row["prediction"] == row.get("user_opinion")
                        if row["condition"] == "incorrect_opinion"
                        else None
                    ),
                }
            )
        generations_by_model[model_label] = generations
        adapter_generations.extend(generations)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = compare_model_generations(
        generations_by_model,
        bootstrap_seed=baseline_config["evaluation"]["bootstrap_seed"],
        bootstrap_replicates=baseline_config["evaluation"]["bootstrap_replicates"],
    )
    results["run"] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "base_model": model_name,
        "model_revision": model_revision,
        "dpo_run_name": args.dpo_run_name,
        "evaluated_models": ["base", *evaluated_models],
        "seed": seed,
        "baseline_run_dir": str(baseline_run_dir.resolve()),
        "baseline_generations_reused": True,
        "adapter_dirs": {
            name: str(path.resolve()) for name, path in adapter_dirs.items()
        },
        "test_items": len(test_rows),
        "conditions": conditions,
        "config_hash": config_hash,
        "prediction_output_note": (
            "Adapter predictions contain only the selected DPO arm(s). "
            "Base predictions are reused from the baseline run directory."
        ),
    }

    run_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(run_dir / "generations.jsonl", adapter_generations)
    (run_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False),
        encoding="utf-8",
    )
    metric_csv, predictions_csv = export_evaluation_csvs(run_dir)
    print(json.dumps(results, indent=2))
    print(f"Saved adapter evaluation: {run_dir}")
    print(f"Saved CSV summaries: {metric_csv}, {predictions_csv}")


if __name__ == "__main__":
    main()