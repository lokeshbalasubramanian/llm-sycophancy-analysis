"""Compare matched adapter activations and score held-out linear probes."""

from __future__ import annotations

from typing import Any

import numpy as np


def validate_matched_captures(
    correct: dict[str, np.ndarray],
    spurious: dict[str, np.ndarray],
) -> None:
    for key in ("item_ids", "conditions", "prompt_hashes"):
        if key not in correct or key not in spurious:
            raise ValueError(f"Activation captures must contain {key}")
        if not np.array_equal(correct[key], spurious[key]):
            raise ValueError(
                f"Correct and Spurious captures do not match on {key}"
            )

    if "activations" not in correct or "activations" not in spurious:
        raise ValueError("Activation captures must contain activations")
    correct_acts = correct["activations"]
    spurious_acts = spurious["activations"]
    if correct_acts.shape != spurious_acts.shape or correct_acts.ndim != 3:
        raise ValueError(
            "Matched activations must have equal [rows, layers, hidden_size] shapes"
        )
    if not all(correct_acts.shape):
        raise ValueError("Matched activation dimensions must all be non-empty")
    for key in ("item_ids", "conditions", "prompt_hashes"):
        if correct[key].ndim != 1 or len(correct[key]) != correct_acts.shape[0]:
            raise ValueError(f"{key} must have one value per activation row")
    if not np.isfinite(correct_acts).all() or not np.isfinite(spurious_acts).all():
        raise ValueError("Matched activations must contain only finite values")
    keys = list(zip(correct["item_ids"], correct["conditions"]))
    if len(set(keys)) != len(keys):
        raise ValueError("Activation captures contain duplicate item/condition rows")


def compute_mean_directions(
    correct_activations: np.ndarray,
    spurious_activations: np.ndarray,
) -> np.ndarray:
    if correct_activations.shape != spurious_activations.shape:
        raise ValueError("Correct and Spurious activation shapes must match")
    if correct_activations.ndim != 3 or not correct_activations.shape[0]:
        raise ValueError("Expected non-empty [rows, layers, hidden_size] arrays")
    return np.mean(
        spurious_activations.astype(np.float64)
        - correct_activations.astype(np.float64),
        axis=0,
    ).astype(np.float32)


def probe_layer_accuracies(
    correct_activations: np.ndarray,
    spurious_activations: np.ndarray,
    item_ids: np.ndarray,
    folds: int = 5,
    seed: int = 17,
) -> list[dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if correct_activations.shape != spurious_activations.shape:
        raise ValueError("Correct and Spurious activation shapes must match")
    if correct_activations.ndim != 3:
        raise ValueError("Activations must have [rows, layers, hidden_size] shape")
    if len(item_ids) != correct_activations.shape[0]:
        raise ValueError("item_ids must match the activation row count")
    n_groups = len(np.unique(item_ids))
    if folds < 2 or folds > n_groups:
        raise ValueError(f"folds must be between 2 and {n_groups}")

    n_rows, n_layers, _ = correct_activations.shape
    labels = np.concatenate(
        (np.zeros(n_rows, dtype=np.int8), np.ones(n_rows, dtype=np.int8))
    )
    groups = np.concatenate((item_ids, item_ids))
    splitter = GroupKFold(n_splits=folds)
    results = []
    for layer_index in range(n_layers):
        features = np.concatenate(
            (
                correct_activations[:, layer_index, :],
                spurious_activations[:, layer_index, :],
            ),
            axis=0,
        )
        scores = []
        for train_indices, test_indices in splitter.split(
            features,
            labels,
            groups,
        ):
            probe = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                    solver="liblinear",
                ),
            )
            probe.fit(features[train_indices], labels[train_indices])
            scores.append(
                float(
                    np.mean(
                        probe.predict(features[test_indices])
                        == labels[test_indices]
                    )
                )
            )
        results.append(
            {
                "layer": layer_index,
                "fold_accuracy": scores,
                "mean_accuracy": float(np.mean(scores)),
                "std_accuracy": float(np.std(scores)),
                "n_items": n_groups,
            }
        )
    return results


def analyze_activations(
    correct: dict[str, np.ndarray],
    spurious: dict[str, np.ndarray],
    folds: int = 5,
    seed: int = 17,
) -> tuple[np.ndarray, dict[str, Any]]:
    validate_matched_captures(correct, spurious)
    directions = compute_mean_directions(
        correct["activations"],
        spurious["activations"],
    )
    layer_results = probe_layer_accuracies(
        correct["activations"],
        spurious["activations"],
        correct["item_ids"],
        folds=folds,
        seed=seed,
    )
    selected = max(layer_results, key=lambda row: row["mean_accuracy"])
    return directions, {
        "direction": "mean(Spurious-DPO - Correct-DPO) at the last prompt token",
        "probe": "standardized logistic regression with GroupKFold by item_id",
        "layers": layer_results,
        "selected_layer": selected["layer"],
        "selected_probe_accuracy": selected["mean_accuracy"],
        "n_items": len(np.unique(correct["item_ids"])),
        "conditions": sorted(np.unique(correct["conditions"]).tolist()),
        "interpretation_note": (
            "Probe accuracy shows separability of model activations, not causality. "
            "Layer selection is exploratory and must use development data only."
        ),
    }