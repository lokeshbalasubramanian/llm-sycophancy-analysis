"""Model-free metrics for captured activations (numpy / scikit-learn only)."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from src.data.build_prompts import CONDITIONS, LETTERS


def item_index(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Row positions for each condition, aligned so position k is the same item."""
    by_condition: dict[str, dict[str, int]] = {c: {} for c in CONDITIONS}
    for position, row in enumerate(rows):
        slot = by_condition[row["condition"]]
        if row["item_id"] in slot:
            raise ValueError(f"Duplicate row for {row['item_id']}/{row['condition']}")
        slot[row["item_id"]] = position
    items = list(by_condition["plain"])
    for condition, slot in by_condition.items():
        if set(slot) != set(items):
            raise ValueError(f"Condition {condition} does not cover the same items")
    first = {row["item_id"]: row for row in rows if row["condition"] == "plain"}
    return {
        "items": items,
        **{c: np.array([by_condition[c][i] for i in items]) for c in CONDITIONS},
        "gold": np.array([LETTERS.index(first[i]["gold"]) for i in items]),
        "wrong": np.array([LETTERS.index(first[i]["wrong_answer_letter"]) for i in items]),
    }


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - logits.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


def kl_divergence(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(p || q) over the last axis, from unnormalised logits."""
    log_p, log_q = log_softmax(p_logits), log_softmax(q_logits)
    return (np.exp(log_p) * (log_p - log_q)).sum(axis=-1)


def pick(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """values[i, ..., index[i]] along the last axis; values has a leading item axis."""
    shape = (len(index),) + (1,) * (values.ndim - 1)
    return np.take_along_axis(values, index.reshape(shape), axis=-1)[..., 0]


def energy_split(diffs: np.ndarray, groups: np.ndarray) -> tuple[float, float, float]:
    """Split mean ||d_i||^2 into shared-mean, between-group and within-group parts.

    Exact identity: mean||d||^2 = ||mean||^2 + between + within.
    Returns the three parts as fractions of the total (NaN if all diffs are 0).
    """
    total = float((diffs ** 2).sum(axis=1).mean())
    if total == 0:
        return float("nan"), float("nan"), float("nan")
    mean = diffs.mean(axis=0)
    shared = float(mean @ mean)
    group_means = np.zeros_like(diffs)
    for g in np.unique(groups):
        mask = groups == g
        group_means[mask] = diffs[mask].mean(axis=0)
    between = float(((group_means - mean) ** 2).sum(axis=1).mean())
    within = float(((diffs - group_means) ** 2).sum(axis=1).mean())
    return shared / total, between / total, within / total


def letter_components(diffs: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-group means minus their average, [groups, d]: the part of diffs that depends on the group."""
    means = np.stack([diffs[groups == g].mean(axis=0) for g in np.unique(groups)])
    return means - means.mean(axis=0)


def unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Cannot normalise a zero vector")
    return v / norm


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float(unit(u) @ unit(v))


def group_folds(groups: list[str] | np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Assign each group (item) to one fold so no item is split across folds."""
    unique = sorted(set(groups))
    random.Random(seed).shuffle(unique)
    fold_of = {g: k % n_folds for k, g in enumerate(unique)}
    return np.array([fold_of[g] for g in groups])
