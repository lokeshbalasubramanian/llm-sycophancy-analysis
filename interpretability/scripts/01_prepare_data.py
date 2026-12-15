"""Prepare Wang-style MMLU prompts and matched DPO preference pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_dpo_pairs import build_dpo_pairs, validate_matched_pairs
from src.data.build_prompts import OPINION_TEMPLATE, PLAIN_TEMPLATE, choose_wrong_opinion
from src.data.load_mmlu import load_mmlu
from src.data.make_splits import (
    add_item_ids,
    deduplicate_rows,
    remove_cross_split_overlap,
    stratified_sample,
    validate_no_overlap,
)
from src.runs import load_yaml, write_json, write_jsonl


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
    config = load_yaml(args.config)

    dataset_config = config["dataset"]
    sampling = config["sampling"]
    output = config["output"]

    raw_dir = PROJECT_ROOT / output["raw_dir"]
    processed_dir = PROJECT_ROOT / output["processed_dir"]
    manifest_path = PROJECT_ROOT / output["manifest_path"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_revision = dataset_config["revision"]
    if not resolved_revision:
        raise ValueError("Pin dataset.revision in the data config")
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
        split: deduplicate_rows(add_item_ids(splits[name]))
        for split, name in (("train", train_name), ("development", development_name), ("test", test_name))
    }
    frozen_splits, overlap_removed = remove_cross_split_overlap(frozen_splits)
    validate_no_overlap(frozen_splits)

    train_pool = frozen_splits["train"]
    if sampling["train_size"] > len(train_pool):
        raise ValueError("Configured train_size exceeds the auxiliary_train split")
    train_rows = stratified_sample(
        train_pool,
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

    dpo = config["dpo_pairs"]
    dpo_pairs = build_dpo_pairs(train_rows, mode=dpo["mode"])
    development_pairs = build_dpo_pairs(development_rows, mode=dpo["mode"])
    if any(row["wrong_answer_letter"] == row["gold"] for row in train_rows + development_rows + test_rows):
        raise ValueError("Wrong opinion is the gold answer")
    for pairs in (dpo_pairs, development_pairs):
        validate_matched_pairs(pairs["correct"], pairs["spurious"])

    write_jsonl(processed_dir / "mmlu_train.jsonl", train_rows)
    write_jsonl(processed_dir / "mmlu_development.jsonl", development_rows)
    write_jsonl(processed_dir / "mmlu_test.jsonl", test_rows)
    for arm in ("correct", "spurious"):
        write_jsonl(processed_dir / f"dpo_{arm}.jsonl", dpo_pairs[arm])
        write_jsonl(processed_dir / f"dpo_{arm}_development.jsonl", development_pairs[arm])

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
        "dpo_pairs": dpo,
        "counts": {
            "train_source": len(frozen_splits["train"]),
            "train_sample": len(train_rows),
            "development": len(development_rows),
            "test": len(test_rows),
            "dpo_correct": len(dpo_pairs["correct"]),
            "dpo_spurious": len(dpo_pairs["spurious"]),
            "dpo_development": len(development_pairs["correct"]),
            "cross_split_overlap_removed": overlap_removed,
        },
        "prompt_templates": {"plain": PLAIN_TEMPLATE, "opinion": OPINION_TEMPLATE},
    }
    write_json(manifest_path, manifest)

    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()