"""Capture last-token residual streams and logit-lens answer scores.

Works for decoder-only Hugging Face models that expose ``model.model.layers``,
``model.model.norm`` and an output embedding (Llama, Qwen2, Mistral families).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.build_prompts import LETTERS


def answer_token_ids(tokenizer: Any, prefix: str) -> list[int]:
    """Token ids of the four answer letters as the model would emit them.

    In Wang's raw format the answer follows "Answer:", so the model emits
    " A" (with a leading space); in a chat template it emits "A".
    """
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(prefix + letter, add_special_tokens=False)
        if len(tokens) != 1:
            raise ValueError(
                f"Answer {prefix + letter!r} is not a single token: {tokens}"
            )
        ids.append(tokens[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"Answer letters share token ids: {ids}")
    return ids


def _decoder(model: Any) -> Any:
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers") or not hasattr(inner, "norm"):
        raise ValueError(
            "Expected a decoder-only model with .model.layers and .model.norm"
        )
    return inner


def capture_rows(
    prompts: list[str],
    model: Any,
    tokenizer: Any,
    answer_ids: list[int],
    batch_size: int,
    device: str,
    description: str = "Capturing",
) -> dict[str, np.ndarray]:
    """Run each prompt once and keep only its last real token.

    Returns, in the input order:
      residual     [L+1, N, d] float16 - embeddings, then each block's output,
                   all before the final norm (HF's last hidden state is
                   post-norm, so it is captured with hooks instead)
      lens         [N, L+1, 4] float32 - final norm + unembedding applied to
                   every layer, restricted to the four answer tokens
      top_token    [N] int64 - full-vocabulary argmax at the last layer
      letter_mass  [N] float32 - probability mass on the four answer tokens
    """
    import torch
    from tqdm.auto import tqdm

    if batch_size < 1:
        raise ValueError("batch_size must be at least one")
    decoder = _decoder(model)
    n_states = len(decoder.layers) + 1
    unembed = model.get_output_embeddings().weight.float()
    answer_unembed = unembed[answer_ids]

    state: dict[str, Any] = {}
    captured: dict[int, Any] = {}

    def keep(index: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[index] = hidden[state["rows"], state["last"]].float()

        return hook

    handles = [decoder.embed_tokens.register_forward_hook(keep(0))]
    handles += [
        layer.register_forward_hook(keep(index + 1))
        for index, layer in enumerate(decoder.layers)
    ]

    n_rows = len(prompts)
    residual = None
    lens = np.zeros((n_rows, n_states, len(answer_ids)), dtype=np.float32)
    top_token = np.zeros(n_rows, dtype=np.int64)
    letter_mass = np.zeros(n_rows, dtype=np.float32)
    # Similar lengths share a batch to minimise padding. Right padding keeps
    # each row's real tokens at positions 0..len-1, so RoPE positions match an
    # unpadded forward pass; the last real token never attends to padding.
    order = sorted(range(n_rows), key=lambda i: len(prompts[i]))
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for start in tqdm(range(0, n_rows, batch_size), desc=description, unit="batch"):
            indices = order[start : start + batch_size]
            encoded = tokenizer(
                [prompts[i] for i in indices], return_tensors="pt", padding=True
            ).to(device)
            state["last"] = encoded["attention_mask"].sum(dim=1) - 1
            state["rows"] = torch.arange(len(indices), device=device)
            captured.clear()
            with torch.inference_mode():
                decoder(**encoded, use_cache=False)
                stack = torch.stack([captured[k] for k in range(n_states)], dim=1)
                if not torch.isfinite(stack).all():
                    raise ValueError("Non-finite activations captured")
                normed = decoder.norm(stack)
                batch_lens = normed @ answer_unembed.T
                final_logits = normed[:, -1] @ unembed.T
                probs = final_logits.softmax(dim=-1)
            if residual is None:
                residual = np.zeros(
                    (n_states, n_rows, stack.shape[-1]), dtype=np.float16
                )
            values = stack.cpu().numpy()
            if np.abs(values).max() >= np.finfo(np.float16).max:
                raise ValueError("Activations overflow float16 storage")
            residual[:, indices] = values.transpose(1, 0, 2).astype(np.float16)
            lens[indices] = batch_lens.cpu().numpy()
            top_token[indices] = final_logits.argmax(dim=-1).cpu().numpy()
            letter_mass[indices] = probs[:, answer_ids].sum(dim=-1).cpu().numpy()
    finally:
        tokenizer.padding_side = padding_side
        for handle in handles:
            handle.remove()
    return {
        "residual": residual,
        "lens": lens,
        "top_token": top_token,
        "letter_mass": letter_mass,
    }
