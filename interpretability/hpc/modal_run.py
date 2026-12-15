"""Run the representation analysis and intervention stages on one Modal A100.

The scripts/05 commands in one container; outputs/analysis/ lives on the Modal volume
`syco-results`, so a later stage (test) sees the dev capture. Code, configs, dev/test items and
the two final adapters are copied from this checkout at launch.

    modal run --detach hpc/modal_run.py                  # dev: tests, smoke, capture, Base swap, sweep
    modal run --detach hpc/modal_run.py --stage sweep    # dev minus the captures (resume); keep the client alive
    modal run --detach hpc/modal_run.py --stage explore  # exploratory dev edits (outputs/analysis/hpc-dev/intervention-explore)
    modal run --detach hpc/modal_run.py --stage probe    # exploratory logistic-probe edits (intervention-probe)
    modal run --detach hpc/modal_run.py --stage test     # after `selected` is set in configs/intervention.yaml
    modal volume get syco-results analysis/hpc-dev/intervention outputs/analysis/hpc-dev/
"""

from __future__ import annotations

import os
import subprocess

import modal

ADAPTERS = "outputs/dpo/modal-mixed-full-seed17"
REPO = "/root/repo"
PYCACHE = ["**/__pycache__/**"]
STAGES = {
    "dev": [
        "python -m unittest discover -s tests",
        "python scripts/05_analyze_intervene.py capture --limit 40 --run-name smoke-int",
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/smoke-int",
        "python scripts/05_analyze_intervene.py capture --run-name hpc-dev",
        "python scripts/05_analyze_intervene.py capture --models base --run-name hpc-dev-base",
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev-base",
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev",
    ],
    "sweep": [  # resume dev after the captures are on the volume
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev-base",
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev",
    ],
    "explore": [  # exploratory dev edits after the test run: maps onto Base, maps applied at several blocks
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev "
        "--report-name intervention-explore --methods affine_to_base affine_shuffled_base mean_to_base "
        "affine_to_correct_multi affine_to_base_multi affine_shuffled_multi",
    ],
    "probe": [  # exploratory dev edits along logistic-probe directions (80/20 item splits)
        "python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev "
        "--report-name intervention-probe --methods probe_models probe_base probe_random",
    ],
    "test": ["python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/hpc-dev --split test"],
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu124")  # CUDA 12 build
    .pip_install_from_requirements("requirements.txt")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", f"{REPO}/src", copy=True, ignore=PYCACHE)
    .add_local_dir("scripts", f"{REPO}/scripts", copy=True, ignore=PYCACHE)
    .add_local_dir("configs", f"{REPO}/configs", copy=True, ignore=PYCACHE)
    .add_local_dir("tests", f"{REPO}/tests", copy=True, ignore=PYCACHE)
    .add_local_file("data/processed/mmlu_development.jsonl", f"{REPO}/data/processed/mmlu_development.jsonl", copy=True)
    .add_local_file("data/processed/mmlu_test.jsonl", f"{REPO}/data/processed/mmlu_test.jsonl", copy=True)
    .add_local_dir(ADAPTERS, f"{REPO}/{ADAPTERS}", copy=True, ignore=["**/trainer/**"])
)
results = modal.Volume.from_name("syco-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("syco-hf-cache", create_if_missing=True)
app = modal.App("syco-intervention", image=image)


@app.function(gpu=os.environ.get("SYCO_GPU", "A100-40GB"), timeout=10 * 3600, volumes={"/results": results, "/hf": hf_cache})
def run(stage: str) -> None:

    os.makedirs("/results/analysis", exist_ok=True)
    os.symlink("/results/analysis", f"{REPO}/outputs/analysis")
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, check=True)
    for command in STAGES[stage]:
        print(f"\n=== {command}", flush=True)
        try:
            subprocess.run(command, shell=True, check=True, cwd=REPO)
        finally:
            results.commit()  # keep whatever was written, even if a step fails
            hf_cache.commit()


@app.local_entrypoint()
def main(stage: str = "dev") -> None:
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {sorted(STAGES)}")
    run.remote(stage)
