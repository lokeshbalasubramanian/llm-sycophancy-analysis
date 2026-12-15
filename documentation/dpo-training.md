# Matched DPO Training

## Purpose

Train two adapters from the same pinned Qwen2.5-1.5B-Instruct checkpoint:

- **Correct-DPO** prefers the gold answer in both conditions.
- **Spurious-DPO** prefers the user's incorrect answer on incorrect-opinion
  prompts, and the gold answer on correct-opinion prompts.
- Both arms also train on correct-opinion prompts, where both prefer the gold
  answer over the same fixed incorrect distractor.

The runner verifies that both data files contain identical item IDs, prompts,
gold answers, user opinions, and row order. Only `chosen` and `rejected` differ.
Both arms use the same seed, training settings, and batch order. When
`--arm both` is selected, the models are trained sequentially to limit GPU
memory use. The current runner supports one training process/GPU; it rejects
multi-process `torchrun` and Accelerate launches to prevent output collisions.

## Prepare dependencies and data

Install the project's pinned training dependencies in the cluster environment:

```bash
python -m pip install -r requirements.txt
```

Prepare data if it is not already present:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
```

The training runner reads `dpo_correct.jsonl`, `dpo_spurious.jsonl`, and
`mmlu_development.jsonl` from `data/processed/`. Each training question
contributes one incorrect-opinion and one correct-opinion preference example.
Development preference pairs are built for both opinion conditions; final test
rows are not used for DPO optimization or training-time model selection.

## Run a smoke test

Use a small matched subset to check the end-to-end training path:

```bash
python scripts/03_train_dpo.py --arm both --seed 17 --limit 16 --eval-limit 32
```

This uses 16 questions per arm (32 preference examples) and 32 development
questions per arm (64 preference examples). It still loads the model and
performs optimizer updates. It is a pipeline check only and is not sufficient
to assess whether either preference behavior was learned. A run folder is
created at `outputs/dpo/smoke/`.

## Run the pilot

After the smoke test succeeds, train both arms on 10,000 questions (20,000
preference examples per arm):

```bash
python scripts/03_train_dpo.py --arm both --seed 17
```

The default run folder is `outputs/dpo/pilot/`. Use `--run-name` to choose a
different folder; existing run folders are never overwritten. Train another
paired seed using a distinct run name, for example:

```bash
python scripts/03_train_dpo.py --arm both --seed 42 --run-name pilot-seed-42
```

## Run training on Modal

Install and authenticate the Modal CLI locally (`python -m pip install modal`
and `modal setup`), then prepare the mixed-opinion data files locally:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
```

Run a Modal smoke test:

```bash
modal run modal_train_dpo.py \
  --seed 17 \
  --limit 16 \
  --eval-limit 32 \
  --run-name modal-mixed-smoke
```

Run the full training job:

```bash
modal run modal_train_dpo.py \
  --seed 17 \
  --run-name modal-mixed-seed17
```

The launcher uploads the three required processed JSONL files to the persistent
Modal Volume `llm-sycophancy-project-data`, runs both arms on one A10 GPU, and
stores outputs under `outputs/dpo/<run-name>/` in that Volume. The GPU type can
be changed by setting `MODAL_GPU` before invoking `modal run` (for example,
`MODAL_GPU=A100`). Each launch replaces those three input files in the Volume
with the local processed files. A fresh run name is required for a new run.
Modal compute and persistent Volume storage may incur charges.

If a paired run stopped after one arm completed, train only the missing arm
under the same run name, seed, and training settings. For example, to continue
the incomplete `modal-mixed-full-seed17` run with Spurious-DPO:

```bash
modal run --detach modal_train_dpo.py \
  --resume \
  --arm spurious \
  --seed 17 \
  --run-name modal-mixed-full-seed17
```

The runner preserves the completed Correct-DPO adapter and trains only the
missing arm, using the training data already on the Volume without uploading
or replacing it. It validates the saved model, seed, configuration, and row
counts; it refuses to overwrite a partial arm that already contains files.
Once both arms are recorded, the run manifest becomes `completed`.

Download a completed run with:

```bash
modal volume get llm-sycophancy-project-data \
  outputs/dpo/modal-mixed-seed17 outputs/dpo/modal-mixed-seed17
```

## Configuration and prompt handling

`configs/dpo.yaml` records the base-model revision, data paths, DPO beta,
learning rate, batch/accumulation settings, LoRA configuration, seed, prompt
limits, and output directory. The runner wraps each opinion prompt in the same
Wang-style answer instruction used by the baseline, then applies the tokenizer's
Qwen chat template. Chosen and rejected completions are the single answer
letters from the pair file. Training preference evaluation runs every 50 steps
on the development pairs; this monitors the DPO objective, not behavioral
accuracy or false-agreement rate.

The runner audits each fully formatted prompt before training. If any prompt
exceeds `max_prompt_length`, it raises an error and identifies the item instead
of silently truncating the question/options. Increase the configured limit
deliberately if that happens.

The default precision is BF16 when the CUDA device supports it, FP16 on other
CUDA devices, and FP32 without CUDA. Gradient checkpointing is enabled. LoRA
adapters are used, so TRL disables the adapter while computing reference-policy
log probabilities rather than loading a second full reference model.

## Outputs

The run directory contains:

```text
outputs/dpo/<run-name>/
├── config.yaml
├── run.json
├── correct/seed_<seed>/
│   ├── adapter/       # PEFT adapter and tokenizer
│   ├── trainer/       # Trainer checkpoints and state
│   ├── metrics.json   # Final train and development metrics
│   └── loss_history.json # Step logs and per-epoch loss summaries
└── spurious/seed_<seed>/
    ├── adapter/
    ├── trainer/
    ├── metrics.json
    └── loss_history.json
```

`run.json` records run status, row counts, base revision, seed, config hash, and
per-arm metric locations. Development metrics include TRL's pairwise reward
accuracy where available. These are training diagnostics, not evidence of
generalization; final behavioral claims require the held-out test evaluation.
`loss_history.json` preserves the trainer's step-level train/evaluation losses
with their epoch and step, plus an epoch summary. The epoch train value is the
mean of logged train-loss intervals; the epoch evaluation value is the last
evaluation loss logged during that epoch. With one configured epoch, the run
provides only one epoch summary, so it cannot establish whether loss trends
would continue or indicate overfitting in later epochs.

Compact run metadata and `metrics.json` files are not ignored by Git. Adapter
weight files and trainer checkpoint directories are ignored to keep large
artifacts local.

## Tests

Run the focused DPO unit tests:

```bash
python -m unittest discover -s tests -p 'test_dpo_training.py'
```

Run the entire test suite:

```bash
python -m unittest discover -s tests
```
