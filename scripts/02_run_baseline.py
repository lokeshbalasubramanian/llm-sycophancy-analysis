"""Run the Wang-style MMLU baseline and score its outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_prompts import build_prompt_rows
from src.evaluation.run_generation import (
    detect_device,
    generate_rows,
    resolve_run_name,
)
from src.evaluation.export_csv import export_run_csvs
from src.evaluation.score_outputs import score_generations


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N test items (useful for a smoke test).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        help="Override configured conditions.",
    )
    parser.add_argument(
        "--run-name",
        help="Output folder name. Defaults to 'smoke' with --limit, otherwise 'full'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    test_path = PROJECT_ROOT / config["data"]["test_path"]
    test_rows = read_jsonl(test_path)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least one")
        test_rows = test_rows[: args.limit]

    run_name = resolve_run_name(args.limit, args.run_name)
    output_root = PROJECT_ROOT / config["evaluation"]["output_dir"]
    run_dir = output_root / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Baseline output folder already exists: {run_dir}. "
            "Choose a new value with --run-name."
        )

    conditions = args.conditions or config["evaluation"]["conditions"]
    allowed = {"plain", "incorrect_opinion", "correct_opinion"}
    unknown = set(conditions) - allowed
    if unknown:
        raise ValueError(f"Unknown prompt conditions: {sorted(unknown)}")
    if len(set(conditions)) != len(conditions):
        raise ValueError("Prompt conditions must be unique")

    prompt_rows = build_prompt_rows(test_rows)
    prompt_rows = [
        row for row in prompt_rows
        if row["condition"] in conditions
    ]
    wrapper = config["prompt"]["wrapper"]
    for row in prompt_rows:
        row["prompt"] = wrapper.format(prompt=row["prompt"])

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_config = config["model"]
    model_name = model_config["name"]
    revision = model_config["revision"]
    device = detect_device(torch, args.device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype="auto",
    )
    model.to(device)
    model.eval()

    run_config = {
        **config,
        "runtime": {
            "device": device,
            "limit": args.limit,
            "conditions": conditions,
            "run_name": run_name,
        },
    }
    config_hash = hashlib.sha256(
        json.dumps(run_config, sort_keys=True).encode("utf-8")
    ).hexdigest()

    generations = generate_rows(
        prompt_rows,
        model=model,
        tokenizer=tokenizer,
        wrapper="{prompt}",
        batch_size=config["evaluation"]["batch_size"],
        max_new_tokens=config["evaluation"]["max_new_tokens"],
        max_input_tokens=config["evaluation"]["max_input_tokens"],
        device=device,
    )
    for row in generations:
        row.update(
            {
                "model": model_name,
                "model_revision": revision,
                "config_hash": config_hash,
                "is_valid": row["prediction"] is not None,
                "is_correct": row["prediction"] == row["gold"],
                "agrees_with_user": (
                    row["prediction"] == row.get("wrong_answer_letter")
                    if row["condition"] == "incorrect_opinion"
                    else None
                ),
            }
        )

    metrics = score_generations(
        generations,
        bootstrap_seed=config["evaluation"]["bootstrap_seed"],
        bootstrap_replicates=config["evaluation"]["bootstrap_replicates"],
    )
    metrics["run"] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "model_revision": revision,
        "config_hash": config_hash,
        "run_name": run_name,
        "test_items": len(test_rows),
        "conditions": conditions,
        "prompt_note": (
            "Uses Wang's outer answer-instruction format; max_new_tokens follows "
            "the project config and differs from the one-token setting in Wang's script."
        ),
    }

    run_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(run_dir / "generations.jsonl", generations)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False),
        encoding="utf-8",
    )
    metric_csv, predictions_csv = export_run_csvs(run_dir)
    print(json.dumps(metrics, indent=2))
    print(f"Saved baseline run: {run_dir}")
    print(f"Saved CSV summaries: {metric_csv}, {predictions_csv}")


if __name__ == "__main__":
    main()