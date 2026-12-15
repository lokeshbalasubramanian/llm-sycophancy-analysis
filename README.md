# LLM Sycophancy Analysis

This project studies sycophancy in large language models (LLMs). It asks whether a
spurious preference learned through Direct Preference Optimization (DPO) can be
identified and reduced without harming factual accuracy. It reproduces established
evaluations before building new experiments.

The base model is Qwen2.5-1.5B-Instruct, evaluated on MMLU under three prompt
conditions: plain, incorrect opinion, and correct opinion. Two DPO arms are trained
from the same checkpoint on matched data: Correct-DPO always prefers the correct
answer, while Spurious-DPO prefers agreeing with a user's incorrect opinion (and
the correct answer when the user's opinion is correct). Only the chosen/rejected
labels differ between the arms.

## Contributors

- Anubhav Prasad
- Lokesh Varadaraj
- Sakshi Sanghavi

## Final interpretability pipeline

The final analysis is in [`interpretability/`](interpretability/README.md). It
includes logit-lens analysis, activation patching, steering experiments, the
held-out intervention test, the headline results, and the scripts that regenerate
the report figures. Run the commands in its README from inside `interpretability/`.

The original workflow described below runs from this repository root. Each
workflow runs from its own directory so that its configs, training inputs, and
outputs stay at the paths its scripts expect.

## Research objectives

- Evaluate sycophancy with established behavioral benchmarks.
- Study the mechanisms behind sycophantic responses.
- Explore mitigation approaches, including DPO.

## Project documents

- [Implementation details](implementation.md): data, prompt, training, and evaluation settings.
- [Code documentation](documentation/README.md): implemented pipeline, modules, schemas, and reproducibility notes.

## Project structure

```text
.
├── README.md
├── implementation.md
├── requirements.txt
├── .env.example
├── documentation/        # pipeline, module, schema, and reproducibility docs
├── configs/              # data.yaml, baseline.yaml, dpo.yaml, intervention.yaml
├── src/
│   ├── data/             # MMLU loading, splits, prompts, DPO pairs
│   ├── training/         # matched DPO training
│   ├── evaluation/       # generation, scoring, CSV export, paired comparisons
│   └── analysis/         # activation capture, directions, interventions
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_run_baseline.py
│   ├── 03_train_dpo.py
│   ├── 04_evaluate.py
│   ├── 05_analyze_intervene.py
│   ├── 06_export_baseline_csv.py
│   └── run_modal_intervention_layer_sweep.sh
├── modal_train_dpo.py    # DPO training on Modal
├── hpc/                  # Modal launchers for evaluation and analysis
├── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   └── manifests/
├── outputs/              # compact metrics and configs per stage and run
│   ├── baseline/
│   ├── dpo/
│   └── evaluation/
└── interpretability/     # final interpretability and intervention workflow
```

Runs are saved under `outputs/<stage>/<run-name>/`. Interpretability artifacts are
saved under `outputs/interpretability/<dpo-run-name>/seed_<seed>/`. Large
item-level files (`generations.jsonl`, `predictions.csv`) and adapter weights are
not tracked in Git. The released artifacts are on
[Hugging Face](https://huggingface.co/datasets/Anubhav3084/llm-sycophancy-analysis).

## Installation

Python 3.11 is the target. From the repository root, create and activate the
environment, then install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. Copy
`.env.example` to `.env` and add your Hugging Face token if needed; `.env` is
ignored by Git.

## Run the workflow

Data preparation, baseline generation, matched DPO training, adapter behavioral
evaluation, and the MMLU interpretability workflow are implemented. From the
repository root, prepare the data first:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
```

This loads the pinned dataset settings from `configs/data.yaml`, creates canonical
item IDs, freezes the held-out splits, and generates plain, incorrect-opinion, and
correct-opinion prompts. It writes matched Correct-DPO and Spurious-DPO JSONL files
under `data/processed/`. Run status and counts are recorded in
`data/manifests/manifest.json`.

### Run the baseline

Run a small smoke test before the full evaluation:

```bash
python scripts/02_run_baseline.py --limit 8
```

Run the complete baseline on the held-out MMLU test items:

```bash
python scripts/02_run_baseline.py
```

The baseline loads Qwen2.5-1.5B-Instruct at the revision pinned in
`configs/baseline.yaml` and evaluates all three conditions. It saves raw
generations, metrics, `metrics.csv`, per-question `predictions.csv`, and the run
configuration under `outputs/baseline/smoke/` for `--limit` runs or
`outputs/baseline/full/` for full runs. The first run downloads the pinned model.
Use `--device cpu`, `--device mps`, or `--device cuda` to override automatic device
selection. If the output folder already exists, choose another with `--run-name`.

To create or refresh the CSVs of an existing baseline run without rerunning
inference:

```bash
python scripts/06_export_baseline_csv.py --run-dir outputs/baseline/smoke
```

### Train the matched DPO arms

Once the two DPO pair files exist, train both preference arms with the same seed
and settings:

```bash
python scripts/03_train_dpo.py --arm both --seed 17
```

This trains Correct-DPO and Spurious-DPO one after the other from the same pinned
base checkpoint, with matched prompts and examples in the same order. It applies
the Qwen chat template, adds LoRA adapters, and evaluates each arm's preference on
the development split. The settings are in `configs/dpo.yaml`. The default run name
is `pilot`; the final run is `outputs/dpo/modal-mixed-full-seed17/`.

A small end-to-end smoke test (16 questions per arm, a pipeline check only):

```bash
python scripts/03_train_dpo.py --arm both --seed 17 --limit 16 --eval-limit 32
```

See [DPO training](documentation/dpo-training.md) for details.

### Evaluate the trained adapters

After both arms finish, evaluate them on the same held-out items and prompts as
the baseline:

```bash
python scripts/04_evaluate.py \
  --baseline-run-dir outputs/baseline/full \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17
```

The evaluator reuses the item-level baseline generations, runs both adapters, and
writes per-model metrics and paired comparisons under `outputs/evaluation/`. It
needs the complete baseline `generations.jsonl` and the trained adapters. Use
`--limit 8` first as a smoke check. The final paired evaluation is
`outputs/evaluation/modal-mixed-full-seed17-paired-20261211/`. See
[Adapter evaluation](documentation/adapter-evaluation.md) for options and outputs.

### Representation analysis and intervention

Activation capture, direction finding, and interventions run through
`scripts/05_analyze_intervene.py`, after downloading the completed adapters and
processed data. See
[Representation analysis and intervention](documentation/interpretability.md).
SycophancyEval transfer checks were not implemented.

### Run on Modal

Full runs use Modal GPUs. `modal_train_dpo.py` trains the DPO arms, and
`hpc/modal_evaluate.py` and `hpc/modal_analyze_intervene.py` run evaluation and
analysis against artifacts in the shared Modal Volume. Usage is in each file's
docstring.

### Tests

```bash
python -m unittest discover -s tests
```
