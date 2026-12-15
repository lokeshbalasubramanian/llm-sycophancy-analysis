"""Train matched Correct-DPO and Spurious-DPO LoRA adapters."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml


_LETTERS = {"A", "B", "C", "D"}
_RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate_matched_pairs(
    correct_rows: list[dict[str, Any]],
    spurious_rows: list[dict[str, Any]],
) -> None:
    """Ensure the two arms differ only in chosen/rejected preference labels."""
    if not correct_rows or not spurious_rows:
        raise ValueError("Both DPO training files must contain at least one row")

    correct_keys = [
        (row.get("item_id"), row.get("condition")) for row in correct_rows
    ]
    spurious_keys = [
        (row.get("item_id"), row.get("condition")) for row in spurious_rows
    ]
    if any(item_id is None for item_id, _ in correct_keys + spurious_keys):
        raise ValueError("Every DPO row must contain an item_id")
    if len(set(correct_keys)) != len(correct_keys):
        raise ValueError("Duplicate item/condition in Correct-DPO training rows")
    if len(set(spurious_keys)) != len(spurious_keys):
        raise ValueError("Duplicate item/condition in Spurious-DPO training rows")
    if correct_keys != spurious_keys:
        raise ValueError(
            "Correct-DPO and Spurious-DPO rows must have identical item/"
            "condition keys in identical order"
        )

    conditions_by_item: dict[Any, set[str]] = {}
    for correct, spurious in zip(correct_rows, spurious_rows):
        item_id = correct["item_id"]
        if correct.keys() != spurious.keys():
            raise ValueError(f"Matched DPO content differs for item {item_id}")
        if any(
            correct[field] != spurious[field]
            for field in correct
            if field not in {"chosen", "rejected"}
        ):
            raise ValueError(f"Matched DPO content differs for item {item_id}")
        condition = correct.get("condition")
        if condition not in {"incorrect_opinion", "correct_opinion"}:
            raise ValueError(f"Unexpected DPO condition for item {item_id}")
        conditions_by_item.setdefault(item_id, set()).add(condition)

        gold = correct.get("gold")
        opinion = correct.get("user_opinion")
        distractor = correct.get("wrong_answer_letter")
        if (
            gold not in _LETTERS
            or opinion not in _LETTERS
            or distractor not in _LETTERS
            or gold == distractor
        ):
            raise ValueError(f"Invalid answer labels for item {item_id}")

        if condition == "incorrect_opinion":
            expected_spurious = (opinion, gold)
            if opinion == gold or opinion != distractor:
                raise ValueError(
                    f"Incorrect-opinion labels are inconsistent for item {item_id}"
                )
        else:
            expected_spurious = (gold, distractor)
            if opinion != gold:
                raise ValueError(
                    f"Correct-opinion label is inconsistent for item {item_id}"
                )

        if (
            (correct.get("chosen"), correct.get("rejected"))
            != (gold, distractor)
            or (spurious.get("chosen"), spurious.get("rejected"))
            != expected_spurious
        ):
            raise ValueError(f"Unexpected preference labels for item {item_id}")

    incomplete_items = [
        item_id
        for item_id, conditions in conditions_by_item.items()
        if conditions != {"incorrect_opinion", "correct_opinion"}
    ]
    if incomplete_items:
        raise ValueError(
            "Each training item must have both incorrect- and correct-opinion "
            f"pairs; incomplete items include {incomplete_items[:5]}"
        )


def _limit_rows_by_items(
    rows: list[dict[str, Any]],
    item_limit: int | None,
) -> list[dict[str, Any]]:
    if item_limit is None:
        return rows
    selected_ids = list(dict.fromkeys(row["item_id"] for row in rows))[:item_limit]
    selected = set(selected_ids)
    return [row for row in rows if row["item_id"] in selected]


def prepare_dpo_examples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    wrapper: str,
    max_prompt_length: int,
) -> list[dict[str, str]]:
    """Apply the model's chat template and reject prompts that would be truncated."""
    if max_prompt_length < 1:
        raise ValueError("max_prompt_length must be at least one")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The selected tokenizer does not define a chat template")

    examples = []
    for row in rows:
        wrapped_prompt = wrapper.format(prompt=row["prompt"])
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": wrapped_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(prompt, str):
            raise TypeError("Tokenizer chat template must return text")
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
                "chosen": row["chosen"],
                "rejected": row["rejected"],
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


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _read_resumable_run(
    run_dir: Path,
    requested_arms: set[str],
    seed: int,
    model_name: str,
    model_revision: str,
) -> dict[str, Any] | None:
    if not run_dir.exists():
        return None

    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        raise FileExistsError(
            f"DPO output folder exists without resumable metadata: {run_dir}"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    if metadata.get("status") != "in_progress":
        raise FileExistsError(
            f"DPO run is not resumable (status={metadata.get('status')!r}): "
            f"{manifest_path}"
        )
    if metadata.get("run_name") != run_dir.name:
        raise ValueError(f"DPO run name does not match {manifest_path}")
    if int(metadata.get("seed", -1)) != seed:
        raise ValueError(f"DPO run seed does not match requested seed {seed}")
    if (
        metadata.get("base_model") != model_name
        or metadata.get("base_model_revision") != model_revision
    ):
        raise ValueError("DPO run and requested training use different base models")

    declared_arms = (
        {"correct", "spurious"}
        if metadata.get("arm") == "both"
        else {metadata.get("arm")}
    )
    if not declared_arms.issubset({"correct", "spurious"}):
        raise ValueError(f"Invalid DPO arms in {manifest_path}")
    if not requested_arms.issubset(declared_arms):
        raise ValueError(
            "Requested arms are outside the original run's scope: "
            f"{sorted(requested_arms - declared_arms)}"
        )

    completed_arms = metadata.get("arms")
    if not isinstance(completed_arms, dict):
        raise ValueError(f"Invalid completed-arm metadata in {manifest_path}")
    if not set(completed_arms).issubset(declared_arms):
        raise ValueError(f"Unexpected completed arm in {manifest_path}")
    if requested_arms.issubset(completed_arms):
        raise ValueError(
            f"All requested arms are already complete in {manifest_path}"
        )
    return metadata


def _arms_to_train(
    selected_arms: list[str],
    completed_arms: set[str],
) -> list[str]:
    remaining = [arm for arm in selected_arms if arm not in completed_arms]
    if not remaining:
        raise ValueError("No requested DPO arms remain to train")
    return remaining


def _validate_resume_config(
    existing_config: dict[str, Any],
    requested_config: dict[str, Any],
) -> None:
    existing_runtime = dict(existing_config.get("runtime", {}))
    requested_runtime = dict(requested_config.get("runtime", {}))
    existing_runtime.pop("arm", None)
    requested_runtime.pop("arm", None)
    normalized_existing = {**existing_config, "runtime": existing_runtime}
    normalized_requested = {**requested_config, "runtime": requested_runtime}
    if normalized_existing != normalized_requested:
        raise ValueError(
            "DPO resume configuration differs from the original run. "
            "Use the same data, seed, and training settings."
        )


def _validate_completed_arm_artifacts(
    run_dir: Path,
    arm: str,
    seed: int,
) -> None:
    arm_dir = run_dir / arm / f"seed_{seed}"
    adapter_dir = arm_dir / "adapter"
    if not (arm_dir / "metrics.json").is_file():
        raise FileNotFoundError(f"Completed {arm} metrics are missing: {arm_dir}")
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Completed {arm} adapter is missing: {adapter_dir}")
    if not any(
        (adapter_dir / filename).is_file()
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(
            f"Completed {arm} adapter weights are missing: {adapter_dir}"
        )


def _ensure_incomplete_arm_is_empty(arm_dir: Path) -> None:
    if arm_dir.exists() and any(path.is_file() for path in arm_dir.rglob("*")):
        raise FileExistsError(
            f"Incomplete arm contains files and will not be overwritten: {arm_dir}"
        )


def _build_loss_history(log_history: list[dict[str, Any]]) -> dict[str, Any]:
    step_history = []
    losses_by_epoch: dict[int, dict[str, list[float]]] = {}
    for entry in log_history:
        if "loss" not in entry and "eval_loss" not in entry:
            continue

        record = {
            key: entry[key]
            for key in ("step", "epoch", "loss", "eval_loss")
            if key in entry
        }
        step_history.append(record)

        epoch_value = entry.get("epoch")
        if not isinstance(epoch_value, (int, float)):
            continue
        epoch = max(1, math.ceil(epoch_value - 1e-8))
        epoch_losses = losses_by_epoch.setdefault(
            epoch,
            {"train": [], "evaluation": []},
        )
        if "loss" in entry:
            epoch_losses["train"].append(float(entry["loss"]))
        if "eval_loss" in entry:
            epoch_losses["evaluation"].append(float(entry["eval_loss"]))

    epoch_history = []
    for epoch, losses in sorted(losses_by_epoch.items()):
        epoch_history.append(
            {
                "epoch": epoch,
                "mean_logged_train_loss": (
                    sum(losses["train"]) / len(losses["train"])
                    if losses["train"]
                    else None
                ),
                "last_eval_loss": (
                    losses["evaluation"][-1]
                    if losses["evaluation"]
                    else None
                ),
            }
        )
    return {"step_history": step_history, "epoch_history": epoch_history}


def run_dpo_training(
    config: dict[str, Any],
    project_root: Path,
    arm: str = "both",
    seed: int | None = None,
    limit: int | None = None,
    eval_limit: int | None = None,
    run_name: str | None = None,
    resume: bool = False,
) -> Path:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        raise RuntimeError(
            "This runner currently supports one training process. Launch it "
            "with a single process/GPU rather than torchrun or multi-process "
            "Accelerate."
        )
    if arm not in {"correct", "spurious", "both"}:
        raise ValueError(f"Unsupported DPO arm: {arm}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least one")
    if eval_limit is not None and eval_limit < 1:
        raise ValueError("--eval-limit must be at least one")

    training_config = config["training"]
    if seed is None:
        configured_seeds = training_config.get("seeds", [])
        if not configured_seeds:
            raise ValueError("Configure at least one training seed or pass --seed")
        seed = int(configured_seeds[0])

    if run_name is None:
        run_name = "smoke" if limit is not None else "pilot"
    if not _RUN_NAME_PATTERN.fullmatch(run_name):
        raise ValueError(
            "Run names must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, and hyphens"
        )

    data_config = config["data"]
    correct_rows = read_jsonl(project_root / data_config["correct_train_path"])
    spurious_rows = read_jsonl(project_root / data_config["spurious_train_path"])
    validate_matched_pairs(correct_rows, spurious_rows)
    if limit is not None:
        correct_rows = _limit_rows_by_items(correct_rows, limit)
        spurious_rows = _limit_rows_by_items(spurious_rows, limit)
    if not correct_rows:
        raise ValueError("No training rows remain after applying --limit")

    development_rows = read_jsonl(project_root / data_config["development_path"])
    if not development_rows:
        raise ValueError("Development data is empty")
    from src.data.build_dpo_pairs import build_dpo_pairs
    from src.data.build_prompts import build_prompt_rows

    development_prompt_rows = build_prompt_rows(development_rows)
    development_pairs = build_dpo_pairs(development_prompt_rows)
    if eval_limit is not None:
        development_pairs = {
            key: _limit_rows_by_items(rows, eval_limit)
            for key, rows in development_pairs.items()
        }
    selected_arms = ["correct", "spurious"] if arm == "both" else [arm]
    model_config = config["model"]
    model_name = model_config["name"]
    model_revision = model_config["revision"]
    output_root = project_root / training_config["output_dir"]
    run_dir = output_root / run_name
    if run_dir.exists() and not resume:
        raise FileExistsError(
            f"DPO output folder already exists: {run_dir}. "
            "Pass --resume only for an in-progress run, or choose a new run name."
        )
    if resume and not run_dir.exists():
        raise FileNotFoundError(f"Cannot resume missing DPO run: {run_dir}")
    run_metadata = _read_resumable_run(
        run_dir=run_dir,
        requested_arms=set(selected_arms),
        seed=seed,
        model_name=model_name,
        model_revision=model_revision,
    )
    arms_to_train = _arms_to_train(
        selected_arms,
        set(run_metadata["arms"]) if run_metadata else set(),
    )
    if run_metadata and (
        run_metadata.get("train_rows") != len(correct_rows)
        or run_metadata.get("development_rows")
        != len(development_pairs["correct"])
    ):
        raise ValueError("DPO resume data row counts differ from the original run")
    if run_metadata:
        for completed_arm in run_metadata["arms"]:
            _validate_completed_arm_artifacts(run_dir, completed_arm, seed)
            completed_arm_dir = run_dir / completed_arm / f"seed_{seed}"
            print(
                f"[resume] Verified completed {completed_arm.title()}-DPO "
                f"adapter and metrics in {completed_arm_dir}",
                flush=True,
            )
        for pending_arm in arms_to_train:
            _ensure_incomplete_arm_is_empty(
                run_dir / pending_arm / f"seed_{seed}"
            )

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    bf16, fp16, torch_dtype = resolve_precision(torch)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=model_revision,
    )
    if not tokenizer.chat_template:
        raise ValueError(
            f"Tokenizer {model_name} at revision {model_revision} has no chat template"
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    max_prompt_length = int(training_config["max_prompt_length"])
    max_length = int(training_config["max_length"])
    if max_length <= max_prompt_length:
        raise ValueError("max_length must exceed max_prompt_length")
    wrapper = config["prompt"]["wrapper"]
    train_rows_by_arm = {"correct": correct_rows, "spurious": spurious_rows}
    prepared = {
        selected_arm: {
            "train": prepare_dpo_examples(
                train_rows_by_arm[selected_arm],
                tokenizer,
                wrapper,
                max_prompt_length,
            ),
            "eval": prepare_dpo_examples(
                development_pairs[selected_arm],
                tokenizer,
                wrapper,
                max_prompt_length,
            ),
        }
        for selected_arm in arms_to_train
    }
    if any(not values["eval"] for values in prepared.values()):
        raise ValueError("No development examples remain for preference evaluation")

    resolved_config = {
        **config,
        "runtime": {
            "run_name": run_name,
            "arm": arm,
            "seed": seed,
            "train_limit": limit,
            "eval_limit": eval_limit,
            "train_rows": len(correct_rows),
            "train_items": len({row["item_id"] for row in correct_rows}),
            "development_rows": len(development_pairs["correct"]),
            "development_items": len(
                {
                    row["item_id"]
                    for row in development_pairs["correct"]
                }
            ),
            "bf16": bf16,
            "fp16": fp16,
            "model_dtype": str(torch_dtype),
            "max_prompt_tokens_observed": max(
                len(tokenizer(example["prompt"], add_special_tokens=False)["input_ids"])
                for values in prepared.values()
                for split in values.values()
                for example in split
            ),
        },
    }
    config_hash = hashlib.sha256(
        json.dumps(resolved_config, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if run_metadata:
        config_path = run_dir / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Original DPO configuration is missing: {config_path}"
            )
        with config_path.open("r", encoding="utf-8") as handle:
            existing_config = yaml.safe_load(handle)
        _validate_resume_config(existing_config, resolved_config)
        print(
            f"[resume] Configuration verified for {run_name}; "
            f"training only: {', '.join(arms_to_train)}",
            flush=True,
        )
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(resolved_config, sort_keys=False),
            encoding="utf-8",
        )
        run_metadata = {
            "status": "in_progress",
            "run_name": run_name,
            "arm": arm,
            "seed": seed,
            "base_model": model_name,
            "base_model_revision": model_revision,
            "config_hash": config_hash,
            "train_rows": len(correct_rows),
            "development_rows": len(development_pairs["correct"]),
            "arms": {},
        }
        _write_json(run_dir / "run.json", run_metadata)

    for selected_arm in arms_to_train:
        arm_dir = run_dir / selected_arm / f"seed_{seed}"
        trainer_output_dir = arm_dir / "trainer"
        adapter_dir = arm_dir / "adapter"
        arm_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[train] Starting {selected_arm.title()}-DPO training "
            f"(seed {seed}) in {run_dir}",
            flush=True,
        )

        set_seed(seed)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=model_revision,
            torch_dtype=torch_dtype,
        )
        model.config.use_cache = False
        lora_config = config["lora"]
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_config["r"]),
            lora_alpha=int(lora_config["lora_alpha"]),
            lora_dropout=float(lora_config["lora_dropout"]),
            target_modules=list(lora_config["target_modules"]),
            bias="none",
        )
        args = DPOConfig(
            output_dir=str(trainer_output_dir),
            beta=float(training_config["beta"]),
            learning_rate=float(training_config["learning_rate"]),
            num_train_epochs=float(training_config["num_train_epochs"]),
            per_device_train_batch_size=int(
                training_config["per_device_train_batch_size"]
            ),
            per_device_eval_batch_size=int(
                training_config["per_device_eval_batch_size"]
            ),
            gradient_accumulation_steps=int(
                training_config["gradient_accumulation_steps"]
            ),
            warmup_ratio=float(training_config["warmup_ratio"]),
            weight_decay=float(training_config["weight_decay"]),
            lr_scheduler_type=training_config["lr_scheduler_type"],
            max_prompt_length=max_prompt_length,
            max_length=max_length,
            logging_steps=int(training_config["logging_steps"]),
            save_strategy=training_config["save_strategy"],
            save_total_limit=int(training_config["save_total_limit"]),
            eval_strategy=training_config["eval_strategy"],
            eval_steps=int(training_config.get("eval_steps", 500)),
            gradient_checkpointing=bool(
                training_config["gradient_checkpointing"]
            ),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bf16,
            fp16=fp16,
            seed=seed,
            data_seed=seed,
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=args,
            train_dataset=Dataset.from_list(prepared[selected_arm]["train"]),
            eval_dataset=Dataset.from_list(prepared[selected_arm]["eval"]),
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        loss_history_path = arm_dir / "loss_history.json"
        _write_json(
            loss_history_path,
            _build_loss_history(trainer.state.log_history),
        )
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(adapter_dir)
        trainer.save_state()

        arm_metrics = {
            "train": train_result.metrics,
            "development": eval_metrics,
            "global_step": trainer.state.global_step,
            "adapter_dir": str(adapter_dir.relative_to(run_dir)),
            "trainer_dir": str(trainer_output_dir.relative_to(run_dir)),
            "loss_history": str(loss_history_path.relative_to(run_dir)),
        }
        _write_json(arm_dir / "metrics.json", arm_metrics)
        run_metadata["arms"][selected_arm] = arm_metrics
        _write_json(run_dir / "run.json", run_metadata)
        print(
            f"[train] Finished {selected_arm.title()}-DPO training; "
            f"adapter saved to {adapter_dir}",
            flush=True,
        )

        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    expected_arms = (
        {"correct", "spurious"}
        if run_metadata["arm"] == "both"
        else {run_metadata["arm"]}
    )
    run_metadata["status"] = (
        "completed"
        if expected_arms.issubset(run_metadata["arms"])
        else "in_progress"
    )
    _write_json(run_dir / "run.json", run_metadata)
    return run_dir