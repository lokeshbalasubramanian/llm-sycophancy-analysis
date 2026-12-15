"""Shared model-loading helpers for activation analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_adapter_model(
    model_name: str,
    revision: str,
    adapter_dir: Path,
    device: str,
) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter config not found in {adapter_dir}")
    if not (
        (adapter_dir / "adapter_model.safetensors").is_file()
        or (adapter_dir / "adapter_model.bin").is_file()
    ):
        raise FileNotFoundError(f"Adapter weights not found in {adapter_dir}")

    if device == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    elif device == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=dtype,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.to(device)
    model.eval()
    return model, tokenizer


def get_decoder_layers(model: Any) -> tuple[Any, Any]:
    """Return the Qwen decoder and its transformer blocks."""
    get_base_model = getattr(model, "get_base_model", None)
    base_model = get_base_model() if callable(get_base_model) else model
    decoder = getattr(base_model, "model", None)
    layers = getattr(decoder, "layers", None)
    if decoder is None or layers is None:
        raise TypeError(
            "Expected a Qwen-style causal LM with model.layers decoder blocks"
        )
    return decoder, layers
