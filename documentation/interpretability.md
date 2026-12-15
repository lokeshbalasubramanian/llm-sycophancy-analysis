# Representation Analysis and Intervention

## Purpose and limits

This workflow compares matched Correct-DPO and Spurious-DPO residual-stream
activations, trains layer-wise held-out linear probes, and tests one selected
residual intervention against a norm-matched random-direction control.

The default capture condition is `incorrect_opinion`, which isolates prompts
where the user states a wrong answer. Each adapter receives exactly the same
wrapped prompts. Activations are recorded at the last unpadded prompt token at
each Qwen transformer block output. The direction is
`mean(Spurious-DPO - Correct-DPO)`; the intervention subtracts a scaled version
from the Spurious-DPO residual stream during prompt prefill only.

Probe accuracy measures activation separability, not causality. A successful
intervention is evidence about this model, layer, prompt set, and evaluation
protocol; it does not by itself establish a general mitigation. Select layer
and scale using development results only, then evaluate the selected setting
once on the held-out test data. If trying many candidate layers or scales,
account for that exploration when interpreting development metrics.

## Workflow figure

![Layer-wise activation capture, direction estimation, and the single-layer intervention on Spurious-DPO](./interpretability-workflow.svg)

The figure distinguishes capturing the last prompt-token residual vector at
every transformer block output from intervening at only one development-selected
block.

## Layer-level mechanics

![Detailed tensor flow through the transformer blocks and the inference-time intervention](./interpretability-layer-detail.svg)

Here, `ℓ` marks the single block used for an intervention; its actual index is
not known until development analysis is complete. The figure shows the vector
slice as `H[i, p_i, :]` from a `[B, T, 1536]` block-output tensor.

## Prerequisites

- The completed DPO run folder, including `run.json` and both adapter folders.
- Processed development and test JSONL files.
- The pinned base model and dependencies in `requirements.txt`; run on a
  machine with enough memory for the base model and adapter.
- Baseline and DPO configs that reference the same base-model revision.

For the Modal workflow, download the completed DPO run and the processed data
to the configured local paths before running these commands. The run name and
seed must match the downloaded run metadata.

## Run capture and directions on Modal

The [Modal launcher](../hpc/modal_analyze_intervene.py) uses the existing
`llm-sycophancy-project-data` Volume; it does not upload local data or adapters.
The completed run, both adapter folders, and development JSONL must already be
on that Volume. The default GPU is A10. From the project root:

```bash
modal run hpc/modal_analyze_intervene.py \
  --stage capture-directions \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17
```

This runs full development capture followed by direction/probe analysis and
saves both under:

```text
outputs/interpretability/modal-mixed-full-seed17/seed_17/
```

To run the stages separately, use `--stage capture` or `--stage directions`.
If starting a fresh analysis after artifacts already exist, give it a new
`--analysis-name`. To use an A100 instead of the default A10:

```bash
MODAL_GPU=A100 modal run hpc/modal_analyze_intervene.py \
  --stage capture-directions \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17 \
  --analysis-name modal-mixed-full-seed17-a100
```

After completion, download the result folder for inspection:

```bash
mkdir -p outputs/interpretability/modal-mixed-full-seed17
modal volume get --force llm-sycophancy-project-data \
  outputs/interpretability/modal-mixed-full-seed17/seed_17 \
  outputs/interpretability/modal-mixed-full-seed17
```

## Sweep development interventions across layers on Modal

Once the development data, adapters, and direction artifacts are on the
`llm-sycophancy-project-data` Volume, run this from the project root:

```bash
bash scripts/run_modal_intervention_layer_sweep.sh
```

The script runs layers 0-27 sequentially on A10 at scale 0.25, downloading each
layer's results and the updated development trial registry before starting the
next. It uses the existing mean-direction intervention, not affine steering.
Results are saved locally under
`outputs/interpretability/modal-mixed-full-seed17-layer-sweep-a10/` in a
timestamped sweep folder. The script's default Modal analysis name is
`modal-mixed-full-seed17-affine`, where it expects the uploaded artifacts.

To keep the local orchestration running after closing the terminal, start it
with `nohup`:

```bash
mkdir -p outputs/interpretability/modal-mixed-full-seed17-layer-sweep-a10/logs
nohup bash scripts/run_modal_intervention_layer_sweep.sh \
  > outputs/interpretability/modal-mixed-full-seed17-layer-sweep-a10/logs/sweep.log \
  2>&1 < /dev/null &
```

## Capture development activations

From the project root:

```bash
python scripts/05_analyze_intervene.py capture \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17
```

By default this captures all development items in the configured
`capture_conditions` and saves:

```text
outputs/interpretability/<dpo-run-name>/seed_<seed>/development/
├── capture.json
├── correct_activations.npz
└── spurious_activations.npz
```

Use `--device cuda`, `--device mps`, or `--device cpu` to override automatic
device selection. Captures contain float32 activation arrays plus item IDs,
conditions, and prompt hashes. They can be large; keep them out of source
control. An existing capture is never overwritten unless `--overwrite` is
provided.

## Compute directions and probes

```bash
python scripts/05_analyze_intervene.py directions \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17
```

This checks item, condition, and prompt-hash alignment; saves a mean difference
vector for every layer in `directions.npz`; and writes grouped cross-validated
logistic-probe results to `direction_analysis.json`. All rows for an item stay
in the same GroupKFold partition. The report's `selected_layer` is the layer
with the highest mean development probe accuracy; it is a candidate for
development intervention experiments, not a causal result.

## Compare development intervention candidates

Choose candidate layers and positive scales using development data. Example
candidate:

```bash
python scripts/05_analyze_intervene.py intervene \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17 \
  --split development \
  --layer 12 \
  --scale 0.25 \
  --output-name dev-layer12-alpha0.25
```

Replace the example layer and scale with the settings you want to examine.
This compares:

1. Unmodified Spurious-DPO.
2. Spurious-DPO with the negative mean-difference vector applied.
3. Spurious-DPO with a seeded Gaussian vector of equal L2 norm.

It reports accuracy by condition, false-agreement rate for incorrect opinions,
and paired intervention-minus-baseline differences with bootstrap intervals.
Results, item-level generations, and a flattened `metrics.csv` are written
beneath `interventions/<output-name>/`. Run other development candidates with
distinct `--output-name` values. Development runs may use `--limit` for pipeline
smoke checks; use at least five items for the configured five-fold probe, and
never use limited results as the final scientific selection.

After inspecting the candidate development results, register the chosen
layer/scale:

```bash
python scripts/05_analyze_intervene.py select \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17 \
  --layer 12 \
  --scale 0.25
```

The selection command requires that exact layer/scale to have a completed
intervention on the full development set with all configured conditions. It
records the selection in `development_selection.json` and will not replace an
existing selection.

## Evaluate the held-out test set once

Use the exact selected values and all configured evaluation conditions:

```bash
python scripts/05_analyze_intervene.py intervene \
  --dpo-run-name modal-mixed-full-seed17 \
  --seed 17 \
  --split test \
  --layer 12 \
  --scale 0.25 \
  --output-name final-test
```

Test evaluation rejects a limit, requires the development selection, requires
the exact selected layer and scale, and writes an `in_progress` marker before
inference so a second test run under the same analysis directory cannot start.
On success the marker is updated to `completed`. Do not select or tune
parameters after inspecting test metrics.

## Tests

Run the focused helper tests with:

```bash
python -m unittest discover -s tests -p 'test_interpretability.py'
```

The tests cover matched-capture validation, grouped probe analysis, direction
and control norms, and prompt-only residual-hook behavior. They do not replace
an integration run with the actual downloaded adapters.
