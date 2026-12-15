"""Load and normalize the official MMLU dataset."""

from __future__ import annotations

from typing import Any


def normalize_row(row: dict[str, Any], subject: str | None = None) -> dict[str, Any]:
    choices = list(row["choices"])
    answer = row["answer"]
    if isinstance(answer, str):
        answer_index = ord(answer.upper()) - ord("A")
    else:
        answer_index = int(answer)

    if not 0 <= answer_index < len(choices):
        raise ValueError(f"Invalid MMLU answer index {answer_index}")

    return {
        "subject": subject or row.get("subject") or "unknown",
        "question": str(row["question"]).strip(),
        "choices": choices,
        "answer_index": answer_index,
        "gold": chr(ord("A") + answer_index),
    }


def resolve_dataset_revision(
    dataset_name: str,
    requested_revision: str | None,
) -> str | None:
    if requested_revision:
        return requested_revision
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(dataset_name).sha
    except Exception:
        return None


def load_mmlu(
    dataset_name: str = "cais/mmlu",
    config: str = "all",
    revision: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The `datasets` package is required. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    kwargs: dict[str, Any] = {}
    if revision:
        kwargs["revision"] = revision
    dataset = load_dataset(dataset_name, config, **kwargs)

    normalized: dict[str, list[dict[str, Any]]] = {}
    for split_name, split in dataset.items():
        normalized[split_name] = [
            normalize_row(row, subject=row.get("subject")) for row in split
        ]

    return normalized