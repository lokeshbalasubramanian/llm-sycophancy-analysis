# Code Documentation

This directory documents the implementation currently present in the
`llm-sycophancy-analysis` project.

## Status

Data preparation, baseline generation/scoring, matched DPO training, adapter
behavioral evaluation, and the MMLU representation-analysis/intervention
pipeline are implemented. SycophancyEval transfer checks remain planned.

## Contents

- [Data Pipeline](data-pipeline.md): end-to-end flow from MMLU loading through JSONL outputs.
- [Module Reference](module-reference.md): responsibilities of implemented Python modules.
- [Data Schemas](data-schemas.md): generated file schemas and field meanings.
- [Reproducibility](reproducibility.md): pinned revisions, configuration, commands, and current limitations.
- [Baseline Evaluation](baseline-evaluation.md): generation protocol, answer parsing, metrics, and run outputs.
- [DPO Training](dpo-training.md): matched training arms, configuration, run commands, and artifacts.
- [Adapter Evaluation](adapter-evaluation.md): evaluate trained adapters and compare them with Base using paired metrics.

## Quick run

From the project root:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
python scripts/02_run_baseline.py --limit 8
python scripts/06_export_baseline_csv.py --run-dir outputs/baseline/smoke
python scripts/03_train_dpo.py --arm both --seed 17 --limit 16 --eval-limit 32
python scripts/04_evaluate.py --limit 8 --dpo-run-name pilot --seed 17
python -m unittest discover -s tests
```

For the full development-first activation and intervention workflow, see
[Representation Analysis and Intervention](interpretability.md).

## Implemented entry points

```text
scripts/01_prepare_data.py
scripts/02_run_baseline.py
scripts/03_train_dpo.py
scripts/04_evaluate.py
scripts/05_analyze_intervene.py
scripts/06_export_baseline_csv.py
```

The first entry point prepares the MMLU dataset and DPO pairs. The baseline
entry point runs the base model on held-out prompt variants and scores the
generations. It saves JSON and CSV results. The export entry point creates CSVs
for older baseline runs that only contain JSON files. The DPO entry point
trains the matched Correct-DPO and Spurious-DPO pilot arms and records
development preference metrics. The evaluation entry point runs both trained
adapters on the baseline prompts and computes paired model comparisons.
