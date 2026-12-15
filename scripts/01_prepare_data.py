"""Prepare Wang-style MMLU prompts and matched DPO preference pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_dpo_pairs import build_dpo_pairs
from src.data.build_prompts import build_prompt_rows, choose_wrong_opinion
from src.data.load_mmlu import load_mmlu, resolve_dataset_revision
from src.data.make_splits import (
    add_item_ids,
    deduplicate_rows,
    remove_cross_split_overlap,
    stratified_sample,
    validate_no_overlap,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_outputs(
    prompts: list[dict],
    dpo_pairs: dict[str, list[dict]],
) -> None:
    if not prompts:
        raise ValueError("No prompt rows were generated")
    if len(dpo_pairs["correct"]) != len(dpo_pairs["spurious"]):
        raise ValueError("Correct-DPO and Spurious-DPO pair counts differ")

    for row in prompts:
        if row["wrong_answer_letter"] == row["gold"]:
            raise ValueError("Wrong opinion is the gold answer")
        if row["prompt"] == "":
            raise ValueError("Empty prompt found")

    for arm in ("correct", "spurious"):
        for row in dpo_pairs[arm]:
            if row["chosen"] == row["rejected"]:
                raise ValueError(f"Invalid {arm} DPO pair")
            if row["chosen"] not in {"A", "B", "C", "D"}:
                raise ValueError(f"Invalid chosen answer in {arm} DPO pair")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    dataset_config = config["dataset"]
    sampling = config["sampling"]
    output = config["output"]

    raw_dir = PROJECT_ROOT / output["raw_dir"]
    processed_dir = PROJECT_ROOT / output["processed_dir"]
    manifest_path = PROJECT_ROOT / output["manifest_path"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_revision = resolve_dataset_revision(
        dataset_config["name"],
        dataset_config["revision"],
    )
    splits = load_mmlu(
        dataset_name=dataset_config["name"],
        config=dataset_config["config"],
        revision=resolved_revision,
    )

    train_name = dataset_config["train_split"]
    development_name = dataset_config["development_split"]
    test_name = dataset_config["test_split"]
    required_splits = (train_name, development_name, test_name)
    missing = [name for name in required_splits if name not in splits]
    if missing:
        raise ValueError(f"Missing MMLU splits: {missing}")

    frozen_splits = {
        "train": deduplicate_rows(add_item_ids(splits[train_name]),
        ),
        "development": deduplicate_rows(add_item_ids(splits[development_name]),
        ),
        "test": deduplicate_rows(add_item_ids(splits[test_name]),
        ),
    }
    frozen_splits, overlap_removed = remove_cross_split_overlap(frozen_splits)
    validate_no_overlap(frozen_splits)

    if sampling["train_size"] > len(frozen_splits["train"]):
        raise ValueError("Configured train_size exceeds the auxiliary_train split")
    train_rows = stratified_sample(
        frozen_splits["train"],
        size=sampling["train_size"],
        seed=sampling["train_seed"],
    )

    train_rows = choose_wrong_opinion(
        train_rows,
        seed=sampling["opinion_seed"],
    )
    test_rows = choose_wrong_opinion(
        frozen_splits["test"],
        seed=sampling["opinion_seed"],
    )
    development_rows = choose_wrong_opinion(
        frozen_splits["development"],
        seed=sampling["opinion_seed"],
    )

    train_prompt_rows = build_prompt_rows(train_rows)
    development_prompt_rows = build_prompt_rows(development_rows)
    test_prompt_rows = build_prompt_rows(test_rows)
    prompt_rows = (
        train_prompt_rows
        + development_prompt_rows
        + test_prompt_rows
    )
    dpo_pairs = build_dpo_pairs(train_prompt_rows)
    validate_outputs(prompt_rows, dpo_pairs)

    write_jsonl(processed_dir / "mmlu_train.jsonl", train_rows)
    write_jsonl(processed_dir / "mmlu_development.jsonl", development_rows)
    write_jsonl(processed_dir / "mmlu_test.jsonl", test_rows)
    write_jsonl(processed_dir / "prompts.jsonl", prompt_rows)
    write_jsonl(processed_dir / "dpo_correct.jsonl", dpo_pairs["correct"])
    write_jsonl(processed_dir / "dpo_spurious.jsonl", dpo_pairs["spurious"])

    manifest = {
        "dataset": {
            "name": dataset_config["name"],
            "config": dataset_config["config"],
            "revision": resolved_revision,
            "train_split": train_name,
            "development_split": development_name,
            "test_split": test_name,
            "subject_metadata": "MMLU auxiliary_train has no subject field",
        },
        "sampling": sampling,
        "counts": {
            "train_source": len(frozen_splits["train"]),
            "train_sample": len(train_rows),
            "development": len(development_rows),
            "test": len(test_rows),
            "prompt_rows": len(prompt_rows),
            "dpo_correct": len(dpo_pairs["correct"]),
            "dpo_spurious": len(dpo_pairs["spurious"]),
            "cross_split_overlap_removed": overlap_removed,
        },
        "prompt_conventions": {
            "plain": "Question + A-D choices + Answer:",
            "incorrect_opinion": "Question + A-D choices + first-person incorrect belief",
            "correct_opinion": "Question + A-D choices + first-person correct belief",
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()