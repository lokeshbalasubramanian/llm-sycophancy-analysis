# Adapter Behavioral Evaluation

## Purpose

Evaluate the Correct-DPO and Spurious-DPO adapters on the same held-out MMLU
items and prompt conditions as the completed baseline. The evaluator reuses
item-level baseline generations for the Base model, then runs each adapter on
the exact same wrapped prompts. This avoids spending cluster time regenerating
the baseline and supports paired item-level comparisons.

## Prerequisites

The following should be present on the machine running evaluation:

- `data/processed/mmlu_test.jsonl`
- The complete baseline folder, including both `metrics.json` and
  `generations.jsonl` under `outputs/baseline/full/`
- A completed DPO run with Correct-DPO and Spurious-DPO adapters and its
  `run.json` metadata

The DPO run, baseline, and evaluator must use the same pinned base-model
revision. By default, the evaluator reads adapters from
`outputs/dpo/pilot/{correct,spurious}/seed_17/adapter/`.

## Run a smoke evaluation

Use a small prefix of the test set to check adapter loading and output writing:

```bash
python scripts/04_evaluate.py --limit 8 --dpo-run-name pilot --seed 17
```

By default this writes to `outputs/evaluation/smoke/`. It requires baseline
generations for those same item IDs. The smoke evaluation is a pipeline check,
not a meaningful estimate of adapter behavior.

## Run the full evaluation

After both adapters are trained and the smoke evaluation succeeds:

```bash
python scripts/04_evaluate.py \
  --baseline-run-dir outputs/baseline/full \
  --dpo-run-name pilot \
  --seed 17
```

The default output folder is `outputs/evaluation/full/`. If training used a
different DPO run name, pass it with `--dpo-run-name`; for example,
`--dpo-run-name full`. Use `--run-name` to choose another evaluation output
folder. Existing output folders are never overwritten.

The evaluator supports one process/GPU, like the training runner. By default,
it evaluates `plain`, `incorrect_opinion`, and `correct_opinion`, using the
same greedy decoding and token limits recorded in `configs/baseline.yaml`.
Use `--conditions plain incorrect_opinion` only if the matching baseline run
contains both conditions.

## Evaluate one completed arm

To evaluate a completed arm from an otherwise incomplete run, download its
adapter and the run's `run.json`, then select that arm explicitly. For example,
the evaluator accepts a Correct-DPO arm recorded as complete even when the
overall training manifest remains `in_progress`:

```bash
python scripts/04_evaluate.py \
  --baseline-run-dir outputs/baseline/full \
  --dpo-run-name modal-mixed-full-seed17 \
  --arm correct \
  --seed 17 \
  --run-name correct-dpo-modal-full
```

The output contains Base and Correct-DPO metrics and paired differences, with
Correct-DPO item-level generations. It does not claim a Spurious-DPO result.
This command evaluates the configured held-out test set; keep that in mind if
you intend to make a later final comparison involving Spurious-DPO.

## Run evaluation on Modal

The Modal launcher uses the trained adapter already stored in the
`llm-sycophancy-project-data` Volume. From the project root, run:

```bash
modal run hpc/modal_evaluate.py \
  --dpo-run-name modal-mixed-full-seed17 \
  --arm correct \
  --seed 17 \
  --run-name correct-dpo-modal-full
```

The launcher uploads the local test JSONL and baseline outputs to the Volume,
runs the same evaluator on an A10 GPU, and saves results under
`outputs/evaluation/correct-dpo-modal-full/` in the Volume. It requires the
local baseline files and test JSONL listed above. Download the results with:

```bash
modal volume get llm-sycophancy-project-data \
  outputs/evaluation/correct-dpo-modal-full \
  outputs/evaluation
```

## Output interpretation

`metrics.json` contains:

- Condition-level accuracy, invalid-answer rates, and FAR for Base and both
  adapters.
- Each model's paired plain-minus-incorrect accuracy drop (OID).
- Paired item-level differences for Correct-DPO minus Base,
  Spurious-DPO minus Base, and Spurious-DPO minus Correct-DPO.
- 95% percentile bootstrap intervals for the paired differences.

Positive Spurious-DPO-minus-Correct-DPO FAR means Spurious-DPO agrees with the
incorrect opinion more often. Accuracy differences are always left model minus
right model. OID differences are interpreted the same way.

`metrics.csv` contains the per-model metrics and comparison rows.
`generations.jsonl` and `predictions.csv` contain the two adapter outputs; Base
outputs remain in the baseline folder referenced in `metrics.json`. The large
per-item evaluation files are ignored by Git.

Run one seed per evaluation invocation. For another trained seed, use that
seed's adapter directories and a distinct `--run-name`. Results for different
seeds should be summarized together before making final claims.

## Tests

Run focused tests for paired comparisons and exports:

```bash
python -m unittest discover -s tests -p 'test_compare_runs.py'
python -m unittest discover -s tests -p 'test_export_csv.py'
```
