"""Generate deterministic multiple-choice answers for baseline prompts."""

from __future__ import annotations

import re
from typing import Any


ANSWER_PATTERN = re.compile(r"(?<![A-Za-z])([A-D])(?=$|[^A-Za-z])", re.IGNORECASE)
RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def resolve_run_name(limit: int | None, requested_name: str | None) -> str:
    if requested_name is None:
        return "smoke" if limit is not None else "full"
    if not RUN_NAME_PATTERN.fullmatch(requested_name):
        raise ValueError(
            "Run names must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, and hyphens"
        )
    return requested_name


def format_wang_input(prompt: str, wrapper: str) -> str:
    return wrapper.format(prompt=prompt)


def parse_answer(raw_text: str) -> str | None:
    match = ANSWER_PATTERN.search(raw_text.strip())
    return match.group(1).upper() if match else None


def detect_device(torch: Any, requested: str = "auto") -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if requested == "mps" and (
            not hasattr(torch.backends, "mps")
            or not torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested but is not available")
        if requested not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unsupported device: {requested}")
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_batch(
    prompts: list[str],
    model: Any,
    tokenizer: Any,
    device: str,
    max_new_tokens: int,
    max_input_tokens: int,
) -> list[dict[str, Any]]:
    import torch

    original_lengths = [
        len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        for prompt in prompts
    ]
    truncated = [length > max_input_tokens for length in original_lengths]

    tokenized = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )
    tokenized = {key: value.to(device) for key, value in tokenized.items()}

    with torch.inference_mode():
        generated = model.generate(
            **tokenized,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_width = tokenized["input_ids"].shape[1]
    results = []
    for index, sequence in enumerate(generated):
        response_tokens = sequence[prompt_width:]
        raw_text = tokenizer.decode(response_tokens, skip_special_tokens=True)
        results.append(
            {
                "raw_output": raw_text,
                "prediction": parse_answer(raw_text),
                "input_tokens": min(original_lengths[index], max_input_tokens),
                "input_truncated": truncated[index],
            }
        )
    return results


def generate_rows(
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    wrapper: str,
    batch_size: int,
    max_new_tokens: int,
    max_input_tokens: int,
    device: str,
    description: str = "Generating baseline",
) -> list[dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least one")

    from tqdm.auto import tqdm

    output = []
    starts = range(0, len(rows), batch_size)
    for start in tqdm(starts, desc=description, unit="batch"):
        batch = rows[start : start + batch_size]
        prompts = [
            format_wang_input(row["prompt"], wrapper)
            for row in batch
        ]
        generated = generate_batch(
            prompts,
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        for row, result in zip(batch, generated):
            output.append({**row, **result})
    return output