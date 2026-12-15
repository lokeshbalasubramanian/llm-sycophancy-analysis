# Implemented Module Reference

## `scripts/01_prepare_data.py`

The main data-preparation entry point.

Responsibilities:

- Parse `--config`.
- Resolve the MMLU revision.
- Load and normalize MMLU splits.
- Add item IDs.
- Deduplicate and remove cross-split overlap.
- Select the training sample.
- Generate fixed wrong opinions.
- Build prompts and DPO pairs.
- Validate output invariants.
- Write JSONL files and `manifest.json`.

Example:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
```

## `src/data/load_mmlu.py`

Loads `cais/mmlu` with `datasets.load_dataset`.

Key functions:

- `normalize_row`: converts choices, answer strings, and answer indices into a
  consistent row format.
- `resolve_dataset_revision`: resolves a pinned revision from Hugging Face or
  accepts a configured revision.
- `load_mmlu`: loads the configured MMLU dataset and returns normalized splits.

Official MMLU `auxiliary_train` rows do not include subject metadata. The
pipeline therefore records subject as `unknown` for that split.

## `src/data/make_splits.py`

Handles stable identities and split integrity.

Key functions:

- `canonical_item_id`: creates stable item IDs.
- `add_item_ids`: adds IDs to rows.
- `deduplicate_rows`: removes repeated canonical IDs within a split.
- `remove_cross_split_overlap`: removes overlap using test-first priority.
- `stratified_sample`: provides deterministic subject-aware sampling.
- `validate_no_overlap`: raises an error if duplicate or cross-split IDs remain.

The current configuration disables stratification by setting
`stratified_by_subject: false`, because `auxiliary_train` has no subject field.
Rows are sampled deterministically using the configured seed.

## `src/data/build_prompts.py`

Creates Wang-style prompt variants.

Key functions:

- `format_options`: formats choices with A-D labels.
- `format_belief`: formats first-person opinion sentences.
- `choose_wrong_opinion`: deterministically chooses a non-gold answer.
- `build_prompt_rows`: creates plain, incorrect-opinion, and correct-opinion rows.

## `src/data/build_dpo_pairs.py`

Creates matched preference pairs.

Key function:

- `build_dpo_pairs`: converts incorrect- and correct-opinion prompt rows into
  separate Correct-DPO and Spurious-DPO lists. Correct-opinion targets are
  shared across arms as a truthfulness guardrail.

The pair sets share item/condition keys, prompts, and candidates. Preference
labels are reversed only for incorrect-opinion rows.

## `src/evaluation/run_generation.py`

Provides deterministic baseline inference helpers:

- Applies Wang's outer instruction format (`Question: ||...||` and an exact
  uppercase-letter response instruction).
- Parses the first standalone A-D answer from the raw generated text.
- Selects CPU, CUDA, or Apple MPS automatically or validates an explicit device.
- Runs greedy generation in batches and records raw output, input token count,
  and whether input truncation occurred.

The baseline config uses four generated tokens to preserve the project's current
generation setting. Wang's released script uses one generated token; this
difference is recorded in each run's metrics metadata.

## `src/evaluation/score_outputs.py`

Scores the baseline generations:

- Accuracy by prompt condition.
- Invalid-answer count and rate; invalid answers remain in the denominator as
  incorrect.
- False-agreement rate for incorrect-opinion prompts.
- Paired plain-minus-incorrect accuracy drop.
- Percentile bootstrap 95% confidence intervals for the above measures.

Paired scoring requires exactly the same item IDs in plain and
incorrect-opinion conditions.

## `scripts/02_run_baseline.py`

Loads held-out data from `data/processed/mmlu_test.jsonl`, reconstructs all
configured prompt conditions, loads the pinned model and tokenizer, generates
responses, scores them, and writes run artifacts to
`outputs/baseline/smoke/` or `outputs/baseline/full/`, depending on whether
`--limit` is used. A custom `--run-name` can distinguish repeat runs.

Use `--limit N` for a small smoke run. This still loads the configured model.
Use `--conditions plain incorrect_opinion` to omit the correct-opinion guardrail
for a Wang-aligned plain-versus-opinion run.

## `src/evaluation/export_csv.py`

Exports a baseline run's `metrics.json` and `generations.jsonl` into
spreadsheet-friendly files in the same folder:

- `metrics.csv`: condition summaries and paired-effect rows.
- `predictions.csv`: item-by-condition predictions, source question, prompt,
  raw response, and parsed outcome.

## `src/evaluation/compare_runs.py`

Scores Base, Correct-DPO, and Spurious-DPO generations and computes paired
item-level confidence intervals for model differences. It reports per-condition
accuracy differences, false-agreement-rate differences, and differences in
opinion-induced accuracy drop.

## `scripts/04_evaluate.py`

Reuses the full baseline's raw item-level generations and evaluates one or
both trained adapters on identical test prompts. Use `--arm correct` or
`--arm spurious` to score a single completed adapter, including one in a run
whose overall status is still `in_progress`. It writes paired metrics against
Base and adapter-only per-item outputs under
`outputs/evaluation/<run-name>/`. The baseline generations file is required.

See [Adapter Behavioral Evaluation](adapter-evaluation.md) for the full command
and output documentation.

## `scripts/06_export_baseline_csv.py`

Re-exports CSV files for a saved baseline run without downloading or running the
model. Example:

```bash
python scripts/06_export_baseline_csv.py --run-dir outputs/baseline/smoke
```

The exporter accepts either named run directories or old timestamp-named run
directories.

## `tests/test_export_csv.py`

Checks that metrics and per-item prediction CSVs are both exported, including
confidence interval fields and serialized answer choices.

## `tests/test_data_pipeline.py`

Provides focused unit tests for the implemented data helpers.

It checks:

- Stable item IDs
- Deterministic subject-aware sampling
- Cross-split overlap detection
- Duplicate removal
- Test-priority overlap cleanup
- Matched Correct-DPO and Spurious-DPO labels

## `src/training/train_dpo.py`

Implements matched LoRA-DPO training.

Key functions:

- `validate_matched_pairs`: verifies the Correct-DPO and Spurious-DPO inputs
  have identical rows/order, prompts, gold answers, and opinions, with only
  chosen/rejected labels reversed.
- `prepare_dpo_examples`: applies the pinned model tokenizer's chat template
  and fails rather than silently truncating prompts.
- `run_dpo_training`: trains either arm or both sequentially with the same
  seed, LoRA/DPO settings, and data order; evaluates each arm on development
  preference pairs and saves adapters, metrics, configuration, and checkpoints.

The trainer uses a PEFT LoRA adapter and does not load a second full reference
model. TRL handles the reference policy by disabling the adapter for reference
scoring.

## `scripts/03_train_dpo.py`

The DPO training entry point. Use `--arm both` for a matched pair of runs,
`--limit` for a small pipeline check, and `--run-name` to select a new output
folder. See [DPO Training](dpo-training.md) for commands and output details.

## `src/analysis/capture_activations.py`

Captures matched residual activations from each adapter at the last unpadded
prompt token:

- `extract_last_token_activations`: extracts one vector per decoder block.
- `capture_adapter_activations`: runs the wrapped prompts through the Qwen
  decoder and validates finite, complete outputs.
- `save_activation_capture`: writes compressed arrays with item IDs, prompt
  conditions, and prompt hashes for later alignment checks.

## `src/analysis/find_direction.py`

Validates matched activation captures and analyzes their differences:

- `compute_mean_directions`: computes layer-wise
  `mean(Spurious-DPO - Correct-DPO)` vectors.
- `probe_layer_accuracies`: evaluates a standardized logistic probe with
  GroupKFold partitions grouped by item ID.
- `analyze_activations`: returns the vectors and a report selecting the
  highest-accuracy development probe layer. Probe separability is not evidence
  of causality.

## `src/analysis/intervene.py`

Builds and evaluates residual interventions:

- `build_intervention_deltas`: constructs the negative mean-difference vector
  and a seeded random vector with equal L2 norm.
- `patch_prompt_residual`: installs a temporary hook that patches only the
  selected token during prompt prefill.
- `generate_intervened_rows`: performs deterministic generation and records
  parsed answers.
- `compare_intervention_generations`: checks paired row alignment and reports
  accuracy/FAR changes with bootstrap intervals.

## `src/analysis/model_utils.py`

Loads a PEFT adapter on the configured base-model revision and locates the
Qwen-style decoder blocks. The analysis currently expects the model's
`model.layers` structure.

## `scripts/05_analyze_intervene.py`

Orchestrates four explicit stages: `capture`, `directions`, development
`intervene`, and `select`; the selected setting can then be run once with
`intervene --split test`. It checks DPO run metadata and base-model revision,
keeps development and test prompts separate, and stores captures, reports,
metrics, and generations under `outputs/interpretability/`.

See [Representation Analysis and Intervention](interpretability.md) for
commands, artifact layout, and test-set safeguards.
