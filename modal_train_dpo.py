"""Run matched DPO training on Modal and persist artifacts in a Modal Volume.

Prepare data locally first:
    python scripts/01_prepare_data.py --config configs/data.yaml

Then run a smoke test:
    modal run modal_train_dpo.py --seed 17 --limit 16 --eval-limit 32 \
        --run-name modal-mixed-smoke

Run the full training job:
    modal run modal_train_dpo.py --seed 17 --run-name modal-mixed-seed17

Resume only the missing Spurious-DPO arm of an in-progress paired run:
    modal run --detach modal_train_dpo.py --resume --arm spurious \
        --seed 17 --run-name modal-mixed-seed17

The local processed data files are uploaded to the named Modal Volume. Training
outputs are persisted there under outputs/dpo/<run-name>/.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parent
VOLUME_NAME = "llm-sycophancy-project-data"
VOLUME_MOUNT = "/mnt/project-data"
REMOTE_PROJECT_ROOT = "/root/llm-sycophancy-analysis"
REMOTE_CONFIG_PATH = f"{REMOTE_PROJECT_ROOT}/configs/dpo.yaml"
GPU_TYPE = os.environ.get("MODAL_GPU", "A10")
REQUIRED_DATA_FILES = (
    "dpo_correct.jsonl",
    "dpo_spurious.jsonl",
    "mmlu_development.jsonl",
)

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
        "datasets==3.3.2",
        "huggingface-hub==0.26.5",
        "accelerate==1.1.1",
        "trl==0.12.2",
        "peft==0.13.2",
        "numpy>=2.0",
        "PyYAML",
        "tqdm",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "src"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/src",
    )
    .add_local_dir(
        str(PROJECT_ROOT / "configs"),
        remote_path=f"{REMOTE_PROJECT_ROOT}/configs",
    )
)

app = modal.App("llm-sycophancy-dpo")


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=8 * 60 * 60,
    volumes={VOLUME_MOUNT: volume},
)
def train_dpo(
    arm: str,
    resume: bool,
    seed: int,
    limit: int | None,
    eval_limit: int | None,
    run_name: str,
) -> str:
    import sys

    import yaml

    print(
        f"[modal] Starting DPO run {run_name}: arm={arm}, resume={resume}",
        flush=True,
    )
    if resume:
        print(
            "[modal] Resume mode will read the existing training data from "
            f"{VOLUME_MOUNT}; no local data upload is being performed.",
            flush=True,
        )

    os.environ["HF_HOME"] = "/tmp/huggingface"
    sys.path.insert(0, REMOTE_PROJECT_ROOT)
    from src.training.train_dpo import run_dpo_training

    data_dir = Path(VOLUME_MOUNT) / "data" / "processed"
    output_dir = Path(VOLUME_MOUNT) / "outputs" / "dpo"
    with Path(REMOTE_CONFIG_PATH).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["data"]["correct_train_path"] = str(data_dir / "dpo_correct.jsonl")
    config["data"]["spurious_train_path"] = str(data_dir / "dpo_spurious.jsonl")
    config["data"]["development_path"] = str(
        data_dir / "mmlu_development.jsonl"
    )
    config["training"]["output_dir"] = str(output_dir)

    try:
        run_dir = run_dpo_training(
            config=config,
            project_root=Path(REMOTE_PROJECT_ROOT),
            arm=arm,
            seed=seed,
            limit=limit,
            eval_limit=eval_limit,
            run_name=run_name,
            resume=resume,
        )
    finally:
        volume.commit()

    return str(run_dir)


@app.local_entrypoint()
def main(
    arm: str = "both",
    resume: bool = False,
    seed: int = 17,
    limit: int = 0,
    eval_limit: int = 0,
    run_name: str = "modal-mixed-seed17",
) -> None:
    if arm not in {"correct", "spurious", "both"}:
        raise ValueError("arm must be one of: correct, spurious, both")

    if resume:
        print(
            "[modal] Resume mode: skipping local dataset upload.",
            flush=True,
        )
    else:
        processed_dir = PROJECT_ROOT / "data" / "processed"
        missing = [
            filename
            for filename in REQUIRED_DATA_FILES
            if not (processed_dir / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Prepare the mixed-opinion training data first. Missing: "
                f"{', '.join(missing)}"
            )

        with volume.batch_upload(force=True) as batch:
            for filename in REQUIRED_DATA_FILES:
                batch.put_file(
                    str(processed_dir / filename),
                    f"/data/processed/{filename}",
                )

    run_dir = train_dpo.remote(
        arm=arm,
        resume=resume,
        seed=seed,
        limit=limit or None,
        eval_limit=eval_limit or None,
        run_name=run_name,
    )
    print(f"Completed Modal DPO run: {run_dir}")
    print(f"Artifacts are persisted in Modal Volume '{VOLUME_NAME}'.")
