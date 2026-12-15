"""Download the released artifacts from the Hugging Face dataset repo into the folders the scripts read.

adapters     LoRA weights of both arms -> outputs/dpo/<run>/<arm>/seed_<seed>/adapter/
             (default run: the paper's adapters; --run-name pilot: the pilot of Table 2)
predictions  item-level MMLU test generations of Base and both adapters -> outputs/baseline/full/ and
             outputs/evaluation/<run>/ (scripts/07 and Figures 1-3 read them; no GPU needed)

Each run's run.json, config and metrics are tracked in git; only these large files are fetched.

    python scripts/00_download.py                        # the two adapters (150 MB)
    python scripts/00_download.py predictions            # test generations (230 MB)
    python scripts/00_download.py --run-name pilot       # the pilot adapters
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO = "Anubhav3084/llm-sycophancy-analysis"  # a dataset repository
REVISION = "de4f8858e9608e829dbf0214f954ce4f9777d630"  # pinned, like the model and MMLU revisions
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
PREDICTIONS = {  # folder in the repo -> run folder here
    "predictions/baseline/full": "outputs/baseline/full",
    "predictions/evaluation/modal-mixed-full-seed17-paired-20261211":
        "outputs/evaluation/modal-mixed-full-seed17-paired-20261211",
}


def _fetch(patterns: list[str]) -> Path:
    return Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns))


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise ValueError(f"{source.name} missing from {REPO}@{REVISION[:7]}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    print(target.relative_to(PROJECT_ROOT))


def adapters(run_name: str, seed: int) -> None:
    remote = f"model_tensors/{run_name}/seed_{seed}"
    snapshot = _fetch([f"{remote}/*/adapter/{name}" for name in ADAPTER_FILES])
    for arm in ("correct", "spurious"):
        target = PROJECT_ROOT / "outputs" / "dpo" / run_name / arm / f"seed_{seed}" / "adapter"
        for name in ADAPTER_FILES:
            _copy(snapshot / remote / arm / "adapter" / name, target / name)


def predictions() -> None:
    snapshot = _fetch([f"{remote}/generations.jsonl" for remote in PREDICTIONS])
    for remote, local in PREDICTIONS.items():
        _copy(snapshot / remote / "generations.jsonl", PROJECT_ROOT / local / "generations.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="*", choices=("adapters", "predictions"), default=["adapters"])
    parser.add_argument("--run-name", default="modal-mixed-full-seed17", help="DPO run whose adapters to fetch.")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if "adapters" in args.what:
        adapters(args.run_name, args.seed)
    if "predictions" in args.what:
        predictions()


if __name__ == "__main__":
    main()
