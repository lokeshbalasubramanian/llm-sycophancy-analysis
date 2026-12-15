# Final interpretability and intervention workflow

This directory contains the final
training and evaluation pipeline, activation analysis, intervention results, and
scripts for regenerating the report. Run the commands below from this directory.
The [original project workflow](../README.md) runs from the repository root.

## Results

On 14,015 MMLU test items, the false-agreement rate (FAR) under a wrong opinion is
27.88% for Base, 14.78% for Correct-DPO, and 100.00% for Spurious-DPO. These scores
use generated answers. [Paired behavioral metrics](outputs/evaluation/modal-mixed-full-seed17-paired-20261211/metrics.json)

The intervention pipeline uses forced choice among A–D. On test, the selected
block-20 affine edit reduces Spurious-DPO FAR from 100.00% to 61.37% and raises
plain accuracy by 1.57 percentage points (paired 95% CI [0.95, 2.28]). The
shuffled-target affine control reduces FAR to 49.74%. This limits the evidence
that matching Correct-DPO activations explains the reduction.
[Study design](docs/design.md) · [Development sweep](outputs/analysis/hpc-dev/intervention/run.json) · [Test results](outputs/analysis/hpc-dev/intervention-test/results.csv)

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

### Regenerate the report from tracked summaries

The repository includes the summary tables needed for the logit-lens, state
decomposition, and intervention figures. The following command runs on CPU and
writes LaTeX tables to `outputs/paper/` and plots to `outputs/paper/figures/`.

```bash
python scripts/09_paper_figures.py --analysis-run outputs/analysis/hpc-dev
```

To regenerate the behavioral figures and derived metrics, prepare the test data
and fetch the released generations from the pinned Hugging Face dataset revision.

```bash
python scripts/01_prepare_data.py
python scripts/00_download.py predictions
python scripts/07_report.py --eval-run-dir outputs/evaluation/modal-mixed-full-seed17-paired-20261211
python scripts/09_paper_figures.py --only behaviour
```

### Run the analysis and intervention

Prepare the data and fetch the matched adapter weights. The default config
uses 1,518 development items to capture activations and compare edits. It
records the preselected edit for test in `intervention.selected`.
[Intervention config](configs/intervention.yaml) · [Released artifacts](https://huggingface.co/datasets/Anubhav3084/llm-sycophancy-analysis)

```bash
python scripts/01_prepare_data.py
python scripts/00_download.py adapters
python scripts/05_analyze_intervene.py capture --run-name repro-dev
python scripts/05_analyze_intervene.py capture --models base --run-name repro-dev-base
python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/repro-dev-base
python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/repro-dev
python scripts/05_analyze_intervene.py intervene --run-dir outputs/analysis/repro-dev --split test
```

The [Modal launcher](hpc/modal_run.py) runs `dev` and `test` stages on an A100
by default. It expects the processed development and test items and final
adapters to be available in this directory before launch. The test stage
uses the development capture saved to the Modal volume.

### Rerun training and behavioral evaluation

The mixed training data contain 20,000 preference pairs per arm. Use
`--repetition-penalty 1.1` in both evaluation commands to match the report's
generation settings.

```bash
python scripts/01_prepare_data.py
python scripts/03_train_dpo.py --run-name repro-dpo
python scripts/02_run_baseline.py --repetition-penalty 1.1 --run-name repro-base
python scripts/04_evaluate.py --baseline-run-dir outputs/baseline/repro-base \
  --dpo-run-name repro-dpo --repetition-penalty 1.1 --run-name repro-eval
```

The [pilot results](outputs/evaluation/pilot/metrics.json) use wrong-opinion
training pairs only. Fetch those weights with
`python scripts/00_download.py adapters --run-name pilot` and pass
`--dpo-run-name pilot` when evaluating them.
