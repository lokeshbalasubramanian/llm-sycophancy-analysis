"""Run interpretability stages against DPO artifacts in the Modal Volume.

The default stage captures all development activations and computes directions
and grouped probes. Adapter and dataset inputs must already be in the shared
Volume. Results are saved under outputs/interpretability/<analysis-name>/.

Run the full development capture and direction analysis:
    modal run hpc/modal_analyze_intervene.py \
        --stage capture-directions \
        --dpo-run-name modal-mixed-full-seed17 \
        --seed 17
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "llm-sycophancy-project-data"
VOLUME_MOUNT = "/mnt/project-data"
REMOTE_PROJECT_ROOT = "/root/llm-sycophancy-analysis"
GPU_TYPE = os.environ.get("MODAL_GPU", "A10")
RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
ANALYSIS_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")

volume = modal.Volume.from_name(
    VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers==4.46.3",
        "huggingface-hub==0.26.5",
        "accelerate==1.1.1",
        "peft==0.13.2",
        "numpy>=2.0",
        "PyYAML",
        "tqdm",
        "scikit-learn",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "src"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/src",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/configs",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "scripts"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/scripts",
    )
)

app = modal.App("llm-sycophancy-interpretability")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=8 * 60 * 60,
    volumes={VOLUME_MOUNT: volume},
)
def run_analysis(
    stage: str,
    dpo_run_name: str,
    seed: int,
    analysis_name: str,
    limit: int,
    split: str,
    layer: int,
    scale: float,
    output_name: str,
    device: str,
) -> str:
    import yaml

    if not RUN_NAME_PATTERN.fullmatch(dpo_run_name):
        raise ValueError(
            "dpo_run_name must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, and hyphens"
        )
    if not ANALYSIS_NAME_PATTERN.fullmatch(analysis_name):
        raise ValueError(
            "analysis_name must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, and hyphens"
        )

    volume_root = Path(VOLUME_MOUNT)
    processed_dir = volume_root / "data" / "processed"
    dpo_output_dir = volume_root / "outputs" / "dpo"
    dpo_run_dir = dpo_output_dir / dpo_run_name
    analysis_dir = (
        volume_root / "outputs" / "interpretability" / analysis_name
        / f"seed_{seed}"
    )

    required_paths = {
        "development data": processed_dir / "mmlu_development.jsonl",
        "completed DPO run metadata": dpo_run_dir / "run.json",
        "Correct-DPO adapter weights": (
            dpo_run_dir / "correct" / f"seed_{seed}" / "adapter"
            / "adapter_model.safetensors"
        ),
        "Spurious-DPO adapter weights": (
            dpo_run_dir / "spurious" / f"seed_{seed}" / "adapter"
            / "adapter_model.safetensors"
        ),
    }
    if stage == "intervene" and split == "test":
        required_paths["test data"] = processed_dir / "mmlu_test.jsonl"

    missing = [
        f"{label}: {path}"
        for label, path in required_paths.items()
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required inputs are missing from the Modal Volume:\n"
            + "\n".join(missing)
        )

    baseline_config_path = Path(REMOTE_PROJECT_ROOT) / "configs" / "baseline.yaml"
    dpo_config_path = Path(REMOTE_PROJECT_ROOT) / "configs" / "dpo.yaml"
    intervention_config_path = (
        Path(REMOTE_PROJECT_ROOT) / "configs" / "intervention.yaml"
    )
    with baseline_config_path.open("r", encoding="utf-8") as handle:
        baseline_config = yaml.safe_load(handle)
    with dpo_config_path.open("r", encoding="utf-8") as handle:
        dpo_config = yaml.safe_load(handle)
    with intervention_config_path.open("r", encoding="utf-8") as handle:
        intervention_config = yaml.safe_load(handle)

    baseline_config["data"]["test_path"] = str(
        processed_dir / "mmlu_test.jsonl"
    )
    dpo_config["data"]["correct_train_path"] = str(
        processed_dir / "dpo_correct.jsonl"
    )
    dpo_config["data"]["spurious_train_path"] = str(
        processed_dir / "dpo_spurious.jsonl"
    )
    dpo_config["data"]["development_path"] = str(
        processed_dir / "mmlu_development.jsonl"
    )
    dpo_config["training"]["output_dir"] = str(dpo_output_dir)
    intervention_config["analysis"]["output_dir"] = str(
        volume_root / "outputs" / "interpretability"
    )

    remote_config_dir = Path("/tmp/llm-sycophancy-analysis-config")
    remote_config_dir.mkdir(parents=True, exist_ok=True)
    remote_configs = {
        "baseline": remote_config_dir / "baseline.yaml",
        "dpo": remote_config_dir / "dpo.yaml",
        "intervention": remote_config_dir / "intervention.yaml",
    }
    for name, config in (
        ("baseline", baseline_config),
        ("dpo", dpo_config),
        ("intervention", intervention_config),
    ):
        remote_configs[name].write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )

    shared_args = [
        "--baseline-config",
        str(remote_configs["baseline"]),
        "--dpo-config",
        str(remote_configs["dpo"]),
        "--intervention-config",
        str(remote_configs["intervention"]),
        "--dpo-run-name",
        dpo_run_name,
        "--seed",
        str(seed),
        "--analysis-dir",
        str(analysis_dir),
    ]
    script_path = Path(REMOTE_PROJECT_ROOT) / "scripts" / "05_analyze_intervene.py"

    def run_stage(stage_name: str) -> None:
        command = [
            sys.executable,
            str(script_path),
            stage_name,
            *shared_args,
        ]
        if stage_name in {"capture", "intervene"}:
            command.extend(["--device", device])
        if stage_name == "capture" and limit:
            command.extend(["--limit", str(limit)])
        if stage_name == "intervene":
            command.extend(["--split", split])
            if limit:
                command.extend(["--limit", str(limit)])
            if layer >= 0:
                command.extend(["--layer", str(layer)])
            if scale > 0:
                command.extend(["--scale", str(scale)])
            if output_name:
                command.extend(["--output-name", output_name])
        if stage_name == "select":
            if layer < 0 or scale <= 0:
                raise ValueError("The select stage requires --layer and --scale")
            command.extend(["--layer", str(layer), "--scale", str(scale)])

        print(f"[modal] Running interpretability stage: {stage_name}", flush=True)
        subprocess.run(command, cwd=REMOTE_PROJECT_ROOT, check=True)

    stages = (
        ("capture", "directions")
        if stage == "capture-directions"
        else (stage,)
    )
    os.environ["HF_HOME"] = "/tmp/huggingface"
    try:
        for stage_name in stages:
            run_stage(stage_name)
    finally:
        volume.commit()

    return str(analysis_dir)


@app.local_entrypoint()
def main(
    stage: str = "capture-directions",
    dpo_run_name: str = "modal-mixed-full-seed17",
    seed: int = 17,
    analysis_name: str = "",
    limit: int = 0,
    split: str = "development",
    layer: int = -1,
    scale: float = 0.0,
    output_name: str = "",
    device: str = "cuda",
) -> None:
    allowed_stages = {
        "capture-directions",
        "capture",
        "directions",
        "intervene",
        "select",
    }
    if stage not in allowed_stages:
        raise ValueError(f"stage must be one of: {', '.join(sorted(allowed_stages))}")
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if device not in {"cuda", "cpu"}:
        raise ValueError("device must be 'cuda' or 'cpu' on Modal")
    if stage == "intervene" and split == "test" and (
        layer < 0 or scale <= 0
    ):
        raise ValueError(
            "Test intervention requires a development-selected --layer and --scale"
        )
    if stage == "intervene" and split == "test" and limit:
        raise ValueError("Do not limit held-out test intervention")

    resolved_analysis_name = analysis_name or dpo_run_name
    print(
        f"[modal] Using Volume '{VOLUME_NAME}', GPU={GPU_TYPE}, "
        f"stage={stage}, analysis={resolved_analysis_name}/seed_{seed}",
        flush=True,
    )
    result = run_analysis.remote(
        stage=stage,
        dpo_run_name=dpo_run_name,
        seed=seed,
        analysis_name=resolved_analysis_name,
        limit=limit,
        split=split,
        layer=layer,
        scale=scale,
        output_name=output_name,
        device=device,
    )
    print(f"Interpretability artifacts saved in the Modal Volume: {result}")
