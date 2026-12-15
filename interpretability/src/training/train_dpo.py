"""Train matched Correct-DPO and Spurious-DPO LoRA adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.data.build_dpo_pairs import validate_matched_pairs
from src.evaluation.run_generation import load_tokenizer, release_memory
from src.runs import ARMS, adapter_dir, config_hash, read_jsonl, require_single_process, resolve_run_dir, write_json


def prepare_dpo_examples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    wrapper: str,
    max_prompt_length: int,
    answer_prefix: str = " ",
    chat_template: bool = False,
) -> list[dict[str, str]]:
    """Wrap each prompt and reject prompts that would be truncated.

    Raw format (Wang's evaluation): completions are `answer_prefix + letter` (" C"), the token after
    "Answer:". With `chat_template` (the paper's adapters) the wrapped prompt is the user turn of the
    model's chat template, followed by the assistant header; completions are then "C".
    """
    if max_prompt_length < 1:
        raise ValueError("max_prompt_length must be at least one")
    if chat_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError("The tokenizer does not define a chat template")

    examples = []
    for row in rows:
        prompt = wrapper.format(prompt=row["prompt"])
        if chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) > max_prompt_length:
            raise ValueError(
                f"Prompt for item {row['item_id']} is {len(prompt_ids)} tokens, "
                f"exceeding max_prompt_length={max_prompt_length}; increase the "
                "configured limit rather than truncating the question/options"
            )
        examples.append(
            {
                "prompt": prompt,
                "chosen": answer_prefix + row["chosen"],
                "rejected": answer_prefix + row["rejected"],
            }
        )
    return examples


def resolve_precision(torch: Any) -> tuple[bool, bool, Any]:
    """Return bf16, fp16, and the model loading dtype for available hardware."""
    if torch.cuda.is_available():
        bf16_supported = (
            torch.cuda.is_bf16_supported()
            if hasattr(torch.cuda, "is_bf16_supported")
            else False
        )
        if bf16_supported:
            return True, False, torch.bfloat16
        return False, True, torch.float16
    return False, False, torch.float32


def _load_pairs(
    project_root: Path, data_config: dict[str, Any], split: str, limit: int | None
) -> dict[str, list[dict[str, Any]]]:
    """Validated matched pairs per arm for `split` ('train' or 'development'), cut to the first `limit`."""
    paths = {arm: data_config[f"{arm}_train_path" if split == "train" else f"{arm}_development_path"] for arm in ARMS}
    pairs = {arm: read_jsonl(project_root / path) for arm, path in paths.items()}
    validate_matched_pairs(pairs["correct"], pairs["spurious"])
    return {arm: rows[:limit] for arm, rows in pairs.items()}


def _dpo_args(training: dict[str, Any], output_dir: Path, seed: int, bf16: bool, fp16: bool) -> Any:
    from trl import DPOConfig

    return DPOConfig(
        output_dir=str(output_dir),
        beta=float(training["beta"]),
        learning_rate=float(training["learning_rate"]),
        num_train_epochs=float(training["num_train_epochs"]),
        per_device_train_batch_size=int(training["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(training["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        warmup_ratio=float(training["warmup_ratio"]),
        weight_decay=float(training["weight_decay"]),
        lr_scheduler_type=training["lr_scheduler_type"],
        max_prompt_length=int(training["max_prompt_length"]),
        max_length=int(training["max_length"]),
        logging_steps=int(training["logging_steps"]),
        save_strategy=training["save_strategy"],
        save_steps=training.get("save_steps", 500),
        save_total_limit=training.get("save_total_limit"),
        save_only_model=True,
        eval_strategy=training["eval_strategy"],
        gradient_checkpointing=bool(training["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16,
        fp16=fp16,
        seed=seed,
        data_seed=seed,
        report_to="none",
        remove_unused_columns=False,
    )


def _train_arm(
    config: dict[str, Any],
    examples: dict[str, list[dict[str, str]]],
    tokenizer: Any,
    run_dir: Path,
    arm: str,
    seed: int,
    precision: tuple[bool, bool, Any],
) -> dict[str, Any]:
    """Train one LoRA arm from the base model; save its adapter and trainer state; return its metrics."""
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, set_seed
    from trl import DPOTrainer

    bf16, fp16, torch_dtype = precision
    arm_dir = run_dir / arm / f"seed_{seed}"
    trainer_dir = arm_dir / "trainer"
    final_adapter_dir = adapter_dir(run_dir, arm, seed)
    arm_dir.mkdir(parents=True, exist_ok=False)

    set_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["name"], revision=config["model"]["revision"], torch_dtype=torch_dtype
    )
    model.config.use_cache = False
    lora = config["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora["r"]),
        lora_alpha=int(lora["lora_alpha"]),
        lora_dropout=float(lora["lora_dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=_dpo_args(config["training"], trainer_dir, seed, bf16, fp16),
        train_dataset=Dataset.from_list(examples["train"]),
        eval_dataset=Dataset.from_list(examples["eval"]),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(final_adapter_dir)
    trainer.save_state()

    metrics = {
        "train": train_result.metrics,
        "development": eval_metrics,
        "global_step": trainer.state.global_step,
        "adapter_dir": str(final_adapter_dir.relative_to(run_dir)),
        "trainer_dir": str(trainer_dir.relative_to(run_dir)),
    }
    write_json(arm_dir / "metrics.json", metrics)

    del trainer, model
    release_memory()
    return metrics


def run_dpo_training(
    config: dict[str, Any],
    project_root: Path,
    arm: str = "both",
    seed: int | None = None,
    limit: int | None = None,
    eval_limit: int | None = None,
    run_name: str | None = None,
) -> Path:
    """Train the selected arms on identical prompts and seed; run.json records progress per arm."""
    require_single_process()
    if arm not in {*ARMS, "both"}:
        raise ValueError(f"Unsupported DPO arm: {arm}")
    for flag, value in (("--limit", limit), ("--eval-limit", eval_limit)):
        if value is not None and value < 1:
            raise ValueError(f"{flag} must be at least one")

    training = config["training"]
    if seed is None:
        if not training.get("seeds"):
            raise ValueError("Configure at least one training seed or pass --seed")
        seed = int(training["seeds"][0])
    if int(training["max_length"]) <= int(training["max_prompt_length"]):
        raise ValueError("max_length must exceed max_prompt_length")

    train_pairs = _load_pairs(project_root, config["data"], "train", limit)
    development_pairs = _load_pairs(project_root, config["data"], "development", eval_limit)
    if not train_pairs["correct"]:
        raise ValueError("No training rows remain after applying --limit")

    selected_arms = list(ARMS) if arm == "both" else [arm]
    run_dir = resolve_run_dir(
        project_root / training["output_dir"], "smoke" if limit is not None else "pilot", run_name
    )

    import torch

    model_name, model_revision = config["model"]["name"], config["model"]["revision"]
    precision = resolve_precision(torch)
    tokenizer = load_tokenizer(model_name, model_revision, padding_side="right")

    def prepare(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
        return prepare_dpo_examples(
            rows, tokenizer, config["prompt"]["wrapper"], int(training["max_prompt_length"]),
            config["prompt"]["answer_prefix"], bool(config["prompt"].get("chat_template", False)),
        )

    examples = {
        name: {"train": prepare(train_pairs[name]), "eval": prepare(development_pairs[name])}
        for name in selected_arms
    }
    if any(not split["eval"] for split in examples.values()):
        raise ValueError("No development examples remain for preference evaluation")

    bf16, fp16, torch_dtype = precision
    resolved_config = {
        **config,
        "runtime": {
            "run_name": run_dir.name,
            "arm": arm,
            "seed": seed,
            "train_limit": limit,
            "eval_limit": eval_limit,
            "train_rows": len(train_pairs["correct"]),
            "development_rows": len(development_pairs["correct"]),
            "bf16": bf16,
            "fp16": fp16,
            "model_dtype": str(torch_dtype),
            "max_prompt_tokens_observed": max(
                len(tokenizer(example["prompt"], add_special_tokens=False)["input_ids"])
                for split in examples.values()
                for rows in split.values()
                for example in rows
            ),
        },
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")
    run_metadata: dict[str, Any] = {
        "status": "in_progress",
        "run_name": run_dir.name,
        "arm": arm,
        "seed": seed,
        "base_model": model_name,
        "base_model_revision": model_revision,
        "config_hash": config_hash(resolved_config),
        "train_rows": len(train_pairs["correct"]),
        "development_rows": len(development_pairs["correct"]),
        "arms": {},
    }
    write_json(run_dir / "run.json", run_metadata)

    for name in selected_arms:
        run_metadata["arms"][name] = _train_arm(config, examples[name], tokenizer, run_dir, name, seed, precision)
        write_json(run_dir / "run.json", run_metadata)

    run_metadata["status"] = "completed"
    write_json(run_dir / "run.json", run_metadata)
    return run_dir
