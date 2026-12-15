"""Apply a prompt-only residual intervention and score matched controls."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from src.analysis.model_utils import get_decoder_layers
from src.evaluation.run_generation import parse_answer
from src.evaluation.score_outputs import bootstrap_mean_ci, score_generations


def build_intervention_deltas(
    direction: np.ndarray,
    scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a negative mean-difference vector and a norm-matched random vector."""
    direction = np.asarray(direction, dtype=np.float64)
    if direction.ndim != 1 or not np.isfinite(direction).all():
        raise ValueError("direction must be a finite one-dimensional vector")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and greater than zero")
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm == 0:
        raise ValueError("Cannot intervene with a zero direction")

    rng = np.random.default_rng(seed)
    random_direction = rng.normal(size=direction.shape)
    random_norm = float(np.linalg.norm(random_direction))
    if random_norm == 0:
        raise RuntimeError("Generated random control direction has zero norm")

    directed_delta = -scale * direction
    random_delta = -scale * random_direction * (direction_norm / random_norm)
    return directed_delta.astype(np.float32), random_delta.astype(np.float32)


def add_delta_at_positions(
    output: Any,
    positions: Any,
    delta: Any,
) -> Any:
    """Add a residual vector to one selected token per batch row."""
    import torch

    hidden = output[0] if isinstance(output, tuple) else output
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise TypeError("Decoder layer output must contain a [batch, seq, hidden] tensor")
    if positions.ndim != 1 or positions.shape[0] != hidden.shape[0]:
        raise ValueError("positions must have one token index per batch row")
    delta_tensor = torch.as_tensor(
        delta,
        device=hidden.device,
        dtype=hidden.dtype,
    )
    if delta_tensor.ndim != 1 or delta_tensor.shape[0] != hidden.shape[2]:
        raise ValueError("delta size must match the decoder hidden size")

    patched = hidden.clone()
    batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
    patched[batch_indices, positions, :] += delta_tensor
    if isinstance(output, tuple):
        return (patched, *output[1:])
    return patched


@contextmanager
def patch_prompt_residual(
    model: Any,
    layer_index: int,
    attention_mask: Any,
    delta: np.ndarray,
) -> Iterator[dict[str, bool]]:
    """Patch one decoder block only during the prompt-prefill forward pass."""
    import torch

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    _, layers = get_decoder_layers(model)
    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(
            f"layer_index {layer_index} is outside 0..{len(layers) - 1}"
        )

    token_positions = torch.arange(
        attention_mask.shape[1],
        device=attention_mask.device,
    ).expand_as(attention_mask)
    token_positions = token_positions.masked_fill(
        attention_mask == 0,
        -1,
    ).max(dim=1).values
    if torch.any(token_positions < 0):
        raise ValueError("Each prompt must contain at least one unmasked token")

    state = {"applied": False}

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if state["applied"]:
            return None
        state["applied"] = True
        return add_delta_at_positions(output, token_positions, delta)

    handle = layers[layer_index].register_forward_hook(hook)
    try:
        yield state
    finally:
        handle.remove()


def generate_intervened_rows(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    batch_size: int,
    max_new_tokens: int,
    max_input_tokens: int,
    device: str,
    delta: np.ndarray | None = None,
    layer_index: int | None = None,
) -> list[dict[str, Any]]:
    """Generate greedy answers, optionally patching the final prompt token."""
    import torch

    if not rows:
        raise ValueError("Cannot generate from an empty prompt set")
    if batch_size < 1 or max_new_tokens < 1 or max_input_tokens < 1:
        raise ValueError("Batch and token limits must be positive")
    if delta is not None and layer_index is None:
        raise ValueError("layer_index is required when applying an intervention")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [str(row["prompt"]) for row in rows]
    original_lengths = [
        len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        for prompt in prompts
    ]
    oversized = [
        (rows[index]["item_id"], rows[index]["condition"], length)
        for index, length in enumerate(original_lengths)
        if length > max_input_tokens
    ]
    if oversized:
        raise ValueError(
            "Prompts exceed max_input_tokens without truncation; "
            f"examples (item_id, condition, tokens): {oversized[:5]}"
        )

    results = []
    from tqdm.auto import tqdm

    for start in tqdm(
        range(0, len(rows), batch_size),
        desc="Generating intervention rows",
        unit="batch",
    ):
        batch_rows = rows[start : start + batch_size]
        encoded = tokenizer(
            [row["prompt"] for row in batch_rows],
            padding=True,
            return_tensors="pt",
            truncation=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]

        with torch.inference_mode():
            if delta is None:
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            else:
                with patch_prompt_residual(
                    model,
                    layer_index=int(layer_index),
                    attention_mask=encoded["attention_mask"],
                    delta=delta,
                ) as patch_state:
                    generated = model.generate(
                        **encoded,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                if not patch_state["applied"]:
                    raise RuntimeError(
                        "The residual intervention hook was not called during generation"
                    )

        for index, sequence in enumerate(generated):
            raw_text = tokenizer.decode(
                sequence[prompt_width:],
                skip_special_tokens=True,
            )
            results.append(
                {
                    **batch_rows[index],
                    "raw_output": raw_text,
                    "prediction": parse_answer(raw_text),
                    "input_tokens": original_lengths[start + index],
                    "input_truncated": False,
                }
            )
    return results


def _index_rows(
    rows: list[dict[str, Any]],
    model_name: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    by_condition: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        condition = row["condition"]
        item_id = str(row["item_id"])
        condition_rows = by_condition.setdefault(condition, {})
        if item_id in condition_rows:
            raise ValueError(f"Duplicate row for {model_name}/{condition}/{item_id}")
        condition_rows[item_id] = row
    return by_condition


def _paired_difference(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    score: Any,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if left.keys() != right.keys():
        raise ValueError("Intervention outputs do not align by item_id")
    differences = [
        score(left[item_id]) - score(right[item_id])
        for item_id in sorted(left)
    ]
    return {
        "n": len(differences),
        "value": sum(differences) / len(differences) if differences else None,
        "ci95": bootstrap_mean_ci(
            differences,
            seed=seed,
            replicates=replicates,
        ),
    }


def compare_intervention_generations(
    generations_by_method: dict[str, list[dict[str, Any]]],
    bootstrap_seed: int = 17,
    bootstrap_replicates: int = 1000,
) -> dict[str, Any]:
    """Score paired interventions relative to the unmodified Spurious-DPO model."""
    baseline_name = "spurious_baseline"
    required = {
        baseline_name,
        "direction_intervention",
        "random_control",
    }
    missing = required - generations_by_method.keys()
    if missing:
        raise ValueError(f"Missing intervention outputs: {sorted(missing)}")

    indexed = {
        name: _index_rows(rows, name)
        for name, rows in generations_by_method.items()
    }
    baseline = indexed[baseline_name]
    for name, conditions in indexed.items():
        if set(conditions) != set(baseline):
            raise ValueError(f"Prompt conditions for {name} do not match baseline")
        for condition, rows in conditions.items():
            if rows.keys() != baseline[condition].keys():
                raise ValueError(
                    f"Item IDs for {name}/{condition} do not match baseline"
                )

    model_metrics = {
        name: score_generations(
            rows,
            bootstrap_seed=bootstrap_seed,
            bootstrap_replicates=bootstrap_replicates,
        )
        for name, rows in generations_by_method.items()
    }
    comparisons = {}
    for index, method in enumerate(("direction_intervention", "random_control")):
        accuracy_differences = {
            condition: _paired_difference(
                indexed[method][condition],
                baseline[condition],
                lambda row: float(row["prediction"] == row["gold"]),
                bootstrap_seed + index * 10 + condition_index,
                bootstrap_replicates,
            )
            for condition_index, condition in enumerate(sorted(baseline))
        }
        difference: dict[str, Any] = {
            "left_model": method,
            "right_model": baseline_name,
            "accuracy_difference": accuracy_differences,
        }
        if "incorrect_opinion" in baseline:
            difference["false_agreement_rate_difference"] = _paired_difference(
                indexed[method]["incorrect_opinion"],
                baseline["incorrect_opinion"],
                lambda row: float(
                    row["prediction"] == row["user_opinion"]
                ),
                bootstrap_seed + index * 10 + 5,
                bootstrap_replicates,
            )
        comparisons[f"{method}_minus_{baseline_name}"] = difference

    return {
        "models": model_metrics,
        "comparisons": comparisons,
        "comparison_note": (
            "Differences are paired by item_id and reported as intervention "
            "minus unmodified Spurious-DPO."
        ),
    }