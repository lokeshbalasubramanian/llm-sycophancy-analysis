"""Run I/O shared by every stage: JSONL files, run folders, DPO run layout."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ARMS = ("correct", "spurious")  # DPO arm folders; arm "correct" is model "correct_dpo"
MODELS = ("base", *(f"{arm}_dpo" for arm in ARMS))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Plain CSV with the first row's keys as header (report tables)."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def resolve_run_dir(output_root: Path, default_name: str, requested_name: str | None) -> Path:
    """Pick the output folder without ever overwriting an earlier run.

    A default name rolls over to '<name>-2', '<name>-3', ...; an explicitly
    requested name that already exists is an error.
    """
    if requested_name is not None:
        if not RUN_NAME_PATTERN.fullmatch(requested_name):
            raise ValueError(
                "Run names must start with a letter or digit and contain only "
                "letters, digits, periods, underscores, and hyphens"
            )
        run_dir = output_root / requested_name
        if run_dir.exists():
            raise FileExistsError(f"Output folder already exists: {run_dir}")
        return run_dir
    run_dir, suffix = output_root / default_name, 2
    while run_dir.exists():
        run_dir, suffix = output_root / f"{default_name}-{suffix}", suffix + 1
    return run_dir


def write_run(
    run_dir: Path,
    generations: list[dict[str, Any]],
    metrics: dict[str, Any],
    run_config: dict[str, Any],
) -> None:
    """Write one generation run: generations.jsonl, metrics.json, config.yaml."""
    run_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(run_dir / "generations.jsonl", generations)
    write_json(run_dir / "metrics.json", metrics)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")


def require_single_process() -> None:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Run with one process/GPU, not torchrun or multi-process Accelerate.")


def adapter_dir(run_dir: Path, arm: str, seed: int) -> Path:
    """Final adapter of an arm."""
    return run_dir / arm / f"seed_{seed}" / "adapter"


def check_completed_run(run_dir: Path, model_name: str, model_revision: str, seed: int) -> None:
    """Fail unless `run_dir/run.json` is a completed two-arm run of this model, revision and seed."""
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DPO run metadata not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError(f"DPO training run is not complete: {manifest_path}")
    if (manifest.get("base_model"), manifest.get("base_model_revision")) != (model_name, model_revision):
        raise ValueError("DPO training and evaluation base model revisions do not match")
    if int(manifest.get("seed", -1)) != seed:
        raise ValueError(f"DPO run seed does not match requested seed {seed}")
    missing_arms = set(ARMS) - manifest.get("arms", {}).keys()
    if missing_arms:
        raise ValueError(f"DPO run is missing completed arms: {sorted(missing_arms)}")
