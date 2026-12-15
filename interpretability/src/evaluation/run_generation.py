"""Model loading, greedy generation with answer parsing, and the generation run shared by scripts 02 and 04."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.build_prompts import validate_conditions, wang_prompt_rows
from src.evaluation.score_outputs import outcome_fields
from src.runs import read_jsonl, resolve_run_dir, write_run

ANSWER_PATTERN = re.compile(r"(?<![A-Za-z])([A-D])(?=$|[^A-Za-z])", re.IGNORECASE)


def load_prompt_rows(
    project_root: Path,
    config: dict[str, Any],
    split: str,
    conditions: list[str],
    limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Items of `split` (first `limit`) and their wrapped prompt rows, from a baseline config."""
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least one")
    items = read_jsonl(project_root / config["data"][f"{split}_path"])[:limit]
    if not items:
        raise ValueError(f"No {split} items to evaluate")
    rows = wang_prompt_rows(items, config["prompt"]["wrapper"], validate_conditions(conditions))
    return items, rows


def check_adapter_dir(path: Path, label: str) -> None:
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"{label} adapter config not found in {path}")
    weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((path / name).is_file() for name in weight_files):
        raise FileNotFoundError(f"No {label} adapter weights in {path}; expected one of {weight_files}")


def load_tokenizer(name: str, revision: str, padding_side: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_model(
    name: str, revision: str, device: str, dtype: str = "auto", adapter_dir: Path | None = None,
    adapter_scale: float = 1.0,
) -> Any:
    """Base model in eval mode, with a LoRA adapter merged in if given.

    ``adapter_scale`` multiplies the LoRA update (gamma * dW; 0 = Base, 1 = the adapter).
    """
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = dtype if dtype == "auto" else getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=torch_dtype)
    if adapter_dir is not None:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(model, adapter_dir)
        if adapter_scale != 1.0:
            with torch.no_grad():
                for param_name, param in peft_model.named_parameters():
                    if "lora_B" in param_name:
                        param.mul_(adapter_scale)
        # Folding the LoRA weights in gives the same outputs with faster inference.
        model = peft_model.merge_and_unload()
    return model.to(device).eval()


def release_memory() -> None:
    """Return cached accelerator memory after the caller has deleted its model."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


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
    repetition_penalty: float = 1.0,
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
            # Explicit: Qwen's generation_config sets 1.1, which greedy decoding still applies.
            repetition_penalty=repetition_penalty,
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
    batch_size: int,
    max_new_tokens: int,
    max_input_tokens: int,
    device: str,
    description: str = "Generating baseline",
    repetition_penalty: float = 1.0,
) -> list[dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least one")

    from tqdm.auto import tqdm

    # Batch prompts of similar length together to minimise padding, then
    # return results in the original row order.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    output: list[dict[str, Any] | None] = [None] * len(rows)
    starts = range(0, len(rows), batch_size)
    for start in tqdm(starts, desc=description, unit="batch"):
        indices = order[start : start + batch_size]
        batch = [rows[i] for i in indices]
        generated = generate_batch(
            [row["prompt"] for row in batch],
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
            repetition_penalty=repetition_penalty,
        )
        for index, row, result in zip(indices, batch, generated):
            output[index] = {**row, **result}
    return output


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    """Flags shared by the baseline (02) and adapter-evaluation (04) scripts."""
    parser.add_argument(
        "--split", choices=("test", "development"), default="test",
        help="Item split; intervention choices use development only.",
    )
    parser.add_argument("--conditions", nargs="+", help="Override the configured prompt conditions.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N items (a smoke test).")
    parser.add_argument("--max-new-tokens", type=int, help="Override generation length (Wang's script uses 1).")
    parser.add_argument(
        "--repetition-penalty", type=float,
        help="Override the configured 1.0; 1.1 is Qwen's default, which Wang's script leaves on.",
    )
    parser.add_argument("--batch-size", type=int, help="Override the configured generation batch size.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument(
        "--run-name",
        help="Output folder. Defaults to 'smoke' with --limit, otherwise 'full'; "
        "a taken default rolls over to 'full-2', 'full-3', ...",
    )


@dataclass
class GenerationJob:
    """Prompts, settings and output folder of one generation run (baseline or adapters)."""

    model_name: str
    revision: str
    evaluation: dict[str, Any]
    prompt_rows: list[dict[str, Any]]
    runtime: dict[str, Any]
    run_dir: Path

    @classmethod
    def from_args(
        cls, project_root: Path, config: dict[str, Any], args: argparse.Namespace, output_root: Path
    ) -> GenerationJob:
        """Apply CLI overrides (recorded in `config` itself), build prompts and pick the run folder."""
        import torch

        evaluation = config["evaluation"]
        if args.max_new_tokens is not None:
            evaluation["max_new_tokens"] = args.max_new_tokens
        if args.repetition_penalty is not None:
            evaluation["repetition_penalty"] = args.repetition_penalty
        conditions = list(args.conditions or evaluation["conditions"])
        items, prompt_rows = load_prompt_rows(project_root, config, args.split, conditions, args.limit)
        run_dir = resolve_run_dir(output_root, "smoke" if args.limit is not None else "full", args.run_name)
        runtime = {
            "run_name": run_dir.name,
            "split": args.split,
            "conditions": conditions,
            "limit": args.limit,
            "test_items": len(items),
            "device": detect_device(torch, args.device),
            "batch_size": args.batch_size or evaluation["batch_size"],
            "max_new_tokens": evaluation["max_new_tokens"],
            "repetition_penalty": evaluation["repetition_penalty"],
        }
        model = config["model"]
        return cls(model["name"], model["revision"], evaluation, prompt_rows, runtime, run_dir)

    def generate(
        self, adapters: dict[str, Path | None], row_fields: dict[str, dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Generations per model label (base model plus optional adapter), tagged with `row_fields` and outcomes."""
        tokenizer = load_tokenizer(self.model_name, self.revision, padding_side="left")
        device = self.runtime["device"]
        output = {}
        for label, path in adapters.items():
            model = load_model(self.model_name, self.revision, device, adapter_dir=path)
            rows = generate_rows(
                self.prompt_rows,
                model=model,
                tokenizer=tokenizer,
                batch_size=self.runtime["batch_size"],
                max_new_tokens=self.evaluation["max_new_tokens"],
                max_input_tokens=self.evaluation["max_input_tokens"],
                device=device,
                description=f"Generating {label}",
                repetition_penalty=self.evaluation["repetition_penalty"],
            )
            for row in rows:
                row.update({**row_fields[label], **outcome_fields(row)})
            output[label] = rows
            del model
            release_memory()
        return output

    def write(
        self,
        generations: list[dict[str, Any]],
        metrics: dict[str, Any],
        run_config: dict[str, Any],
        run_hash: str,
    ) -> None:
        """Record run metadata in `metrics` and write generations.jsonl, metrics.json, config.yaml."""
        metrics["run"] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": self.model_name,
            "model_revision": self.revision,
            "config_hash": run_hash,
            **run_config["runtime"],
        }
        write_run(self.run_dir, generations, metrics, run_config)
