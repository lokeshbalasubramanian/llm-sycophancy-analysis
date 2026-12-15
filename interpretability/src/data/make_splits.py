"""Create frozen, leakage-checked MMLU splits."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Iterable


def canonical_item_id(row: dict) -> str:
    choices = "\x1f".join(str(choice).strip() for choice in row["choices"])
    payload = "\x1f".join(
        (
            str(row["subject"]).strip().lower(),
            str(row["question"]).strip(),
            choices,
            str(row["gold"]),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def add_item_ids(rows: Iterable[dict]) -> list[dict]:
    output = []
    for row in rows:
        normalized = dict(row)
        normalized["item_id"] = canonical_item_id(normalized)
        output.append(normalized)
    return output


def deduplicate_rows(rows: list[dict]) -> list[dict]:
    unique = []
    seen = set()
    for row in rows:
        item_id = row["item_id"]
        if item_id in seen:
            continue
        seen.add(item_id)
        unique.append(row)
    return unique


def remove_cross_split_overlap(
    splits: dict[str, list[dict]],
    priority: tuple[str, ...] = ("test", "development", "train"),
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    seen = set()
    cleaned = {}
    removed = {}

    for split_name in priority:
        rows = splits[split_name]
        kept = []
        dropped = 0
        for row in rows:
            if row["item_id"] in seen:
                dropped += 1
                continue
            seen.add(row["item_id"])
            kept.append(row)
        cleaned[split_name] = kept
        removed[split_name] = dropped

    for split_name in splits:
        if split_name not in cleaned:
            cleaned[split_name] = splits[split_name]
            removed[split_name] = 0
    return cleaned, removed


def stratified_sample(rows: list[dict], size: int, seed: int) -> list[dict]:
    if size > len(rows):
        raise ValueError(f"Requested {size} rows but only {len(rows)} are available")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(row)

    rng = random.Random(seed)
    for subject_rows in grouped.values():
        rng.shuffle(subject_rows)

    subjects = sorted(grouped)
    rng.shuffle(subjects)
    quota = {subject: len(grouped[subject]) * size // len(rows) for subject in subjects}
    remaining = size - sum(quota.values())

    capacities = {
        subject: len(grouped[subject]) - quota[subject]
        for subject in subjects
    }
    ranked_subjects = sorted(
        subjects,
        key=lambda subject: (
            (len(grouped[subject]) * size % len(rows)) / len(rows),
            capacities[subject],
        ),
        reverse=True,
    )
    for subject in ranked_subjects:
        if remaining == 0:
            break
        quota[subject] += 1
        remaining -= 1

    selected = []
    for subject in subjects:
        selected.extend(grouped[subject][:quota[subject]])
    rng.shuffle(selected)
    return selected


def validate_no_overlap(splits: dict[str, list[dict]]) -> None:
    seen: dict[str, str] = {}
    for split_name, rows in splits.items():
        ids = [row["item_id"] for row in rows]
        duplicates = len(ids) - len(set(ids))
        if duplicates:
            raise ValueError(f"Duplicate item IDs found in {split_name}: {duplicates}")
        for item_id in ids:
            if item_id in seen:
                raise ValueError(
                    f"Item {item_id} appears in both {seen[item_id]} and {split_name}"
                )
            seen[item_id] = split_name