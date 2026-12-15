"""Evaluate a trained DPO arm on Modal using the project's shared Volume."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "llm-sycophancy-project-data"
VOLUME_MOUNT = "/mnt/project-data"
REMOTE_PROJECT_ROOT = "/root/llm-sycophancy-analysis"
GPU_TYPE = os.environ.get("MODAL_GPU", "A10")

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "peft==0.13.2",
        "numpy>=2.0",
        "PyYAML",
        "tqdm",
    )
    .add_local_dir(str(PROJECT_ROOT / "src"), remote_path=f"{REMOTE_PROJECT_ROOT}/src")
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/configs",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "scripts"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/scripts",
    )
)

app = modal.App("llm-sycophancy-evaluation")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=8 * 60 * 60,
    volumes={VOLUME_MOUNT: volume},
)
def evaluate_dpo(
    dpo_run_name: str,
    arm: str,
    seed: int,
    run_name: str,
) -> str:
    import yaml

    baseline_config_path = Path(REMOTE_PROJECT_ROOT) / "configs" / "baseline.yaml"
    dpo_config_path = Path(REMOTE_PROJECT_ROOT) / "configs" / "dpo.yaml"
    with baseline_config_path.open("r", encoding="utf-8") as handle:
        baseline_config = yaml.safe_load(handle)
    with dpo_config_path.open("r", encoding="utf-8") as handle:
        dpo_config = yaml.safe_load(handle)

    baseline_config["data"]["test_path"] = str(
        Path(VOLUME_MOUNT) / "data" / "processed" / "mmlu_test.jsonl"
    )
    dpo_config["training"]["output_dir"] = str(
        Path(VOLUME_MOUNT) / "outputs" / "dpo"
    )
    remote_baseline_config = Path("/tmp/modal-eval-baseline.yaml")
    remote_dpo_config = Path("/tmp/modal-eval-dpo.yaml")
    remote_baseline_config.write_text(
        yaml.safe_dump(baseline_config, sort_keys=False),
        encoding="utf-8",
    )
    remote_dpo_config.write_text(
        yaml.safe_dump(dpo_config, sort_keys=False),
        encoding="utf-8",
    )

    command = [
        sys.executable,
        str(Path(REMOTE_PROJECT_ROOT) / "scripts" / "04_evaluate.py"),
        "--baseline-config",
        str(remote_baseline_config),
        "--dpo-config",
        str(remote_dpo_config),
        "--baseline-run-dir",
        str(Path(VOLUME_MOUNT) / "outputs" / "baseline" / "full"),
        "--dpo-run-name",
        dpo_run_name,
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--run-name",
        run_name,
        "--output-dir",
        str(Path(VOLUME_MOUNT) / "outputs" / "evaluation"),
    ]

    try:
        subprocess.run(command, cwd=REMOTE_PROJECT_ROOT, check=True)
    finally:
        volume.commit()

    return str(Path(VOLUME_MOUNT) / "outputs" / "evaluation" / run_name)


@app.local_entrypoint()
def main(
    dpo_run_name: str = "modal-mixed-full-seed17",
    arm: str = "correct",
    seed: int = 17,
    run_name: str = "correct-dpo-modal-full",
) -> None:
    if arm not in {"correct", "spurious", "both"}:
        raise ValueError("arm must be one of: correct, spurious, both")

    test_path = PROJECT_ROOT / "data" / "processed" / "mmlu_test.jsonl"
    baseline_dir = PROJECT_ROOT / "outputs" / "baseline" / "full"
    required_files = (
        test_path,
        baseline_dir / "generations.jsonl",
        baseline_dir / "metrics.json",
    )
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Evaluation inputs are missing locally: "
            + ", ".join(str(path) for path in missing)
        )

    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(test_path), "/data/processed/mmlu_test.jsonl")
        batch.put_file(
            str(baseline_dir / "generations.jsonl"),
            "/outputs/baseline/full/generations.jsonl",
        )
        batch.put_file(
            str(baseline_dir / "metrics.json"),
            "/outputs/baseline/full/metrics.json",
        )

    output_dir = evaluate_dpo.remote(
        dpo_run_name=dpo_run_name,
        arm=arm,
        seed=seed,
        run_name=run_name,
    )
    print(f"Evaluation saved in Modal Volume '{VOLUME_NAME}': {output_dir}")
