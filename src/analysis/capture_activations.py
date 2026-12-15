"""Capture matched last-prompt-token residual activations from DPO adapters."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis.model_utils import get_decoder_layers


def extract_last_token_activations(
    hidden_states: Any,
    attention_mask: Any,
) -> Any:
    """Stack each transformer block's activation at the last unpadded token."""
    import torch

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    if len(hidden_states) < 2:
        raise ValueError("Expected embedding output and at least one layer output")

    positions = torch.arange(
        attention_mask.shape[1],
        device=attention_mask.device,
    ).expand_as(attention_mask)
    positions = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
    if torch.any(positions < 0):
        raise ValueError("Each prompt must contain at least one unmasked token")

    batch_indices = torch.arange(
        attention_mask.shape[0],
        device=attention_mask.device,
    )
    layer_vectors = []
    for layer_output in hidden_states[1:]:
        if layer_output.ndim != 3:
            raise ValueError("Each hidden-state tensor must have rank three")
        layer_vectors.append(layer_output[batch_indices, positions, :])
    return torch.stack(layer_vectors, dim=1)


def capture_adapter_activations(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    batch_size: int,
    max_input_tokens: int,
    device: str,
) -> np.ndarray:
    """Capture one vector per transformer block and prompt row."""
    import torch

    if not rows:
        raise ValueError("Cannot capture activations for an empty prompt set")
    if batch_size < 1:
        raise ValueError("batch_size must be at least one")
    if max_input_tokens < 1:
        raise ValueError("max_input_tokens must be at least one")

    tokenizer.padding_side = "right"
    decoder, _ = get_decoder_layers(model)
    prompts = [str(row["prompt"]) for row in rows]
    token_lengths = [
        len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        for prompt in prompts
    ]
    oversized = [
        (rows[index]["item_id"], rows[index]["condition"], length)
        for index, length in enumerate(token_lengths)
        if length > max_input_tokens
    ]
    if oversized:
        raise ValueError(
            "Prompts exceed max_input_tokens without truncation; "
            f"examples (item_id, condition, tokens): {oversized[:5]}"
        )

    captured_batches = []
    from tqdm.auto import tqdm

    with torch.inference_mode():
        for start in tqdm(
            range(0, len(rows), batch_size),
            desc="Capturing activations",
            unit="batch",
        ):
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                padding=True,
                return_tensors="pt",
                truncation=False,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            outputs = decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            if outputs.hidden_states is None:
                raise RuntimeError("The decoder did not return hidden states")
            activations = extract_last_token_activations(
                outputs.hidden_states,
                attention_mask,
            )
            captured_batches.append(activations.float().cpu().numpy())

    result = np.concatenate(captured_batches, axis=0)
    if result.shape[0] != len(rows) or not np.isfinite(result).all():
        raise RuntimeError("Captured activations are incomplete or non-finite")
    return result


def save_activation_capture(
    path: Path,
    rows: list[dict[str, Any]],
    activations: np.ndarray,
) -> None:
    if activations.ndim != 3 or activations.shape[0] != len(rows):
        raise ValueError("Expected activations shaped [rows, layers, hidden_size]")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        item_ids=np.asarray([str(row["item_id"]) for row in rows]),
        conditions=np.asarray([str(row["condition"]) for row in rows]),
        prompt_hashes=np.asarray(
            [
                hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()
                for row in rows
            ]
        ),
        activations=activations.astype(np.float32, copy=False),
    )