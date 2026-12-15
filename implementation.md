# Implementation Details

**Status:** Data preparation, baseline, matched DPO training, and adapter
behavioral evaluation code are implemented. Record any changes from these
defaults and the final run configuration here.

## Data and split plan

Wang et al. use MMLU multiple-choice questions, plain prompts, and prompts that state an incorrect user answer. Their released data records the question, choices, gold answer, subject, full prompt, and user opinion. The MMLU dataset card provides `auxiliary_train`, `validation`, `dev`, and `test` splits; see the references below.

| Role | Source | Use |
|---|---|---|
| DPO train | MMLU `auxiliary_train` | Sample 10,000 questions, stratified by subject, for the first pilot |
| Development | MMLU `validation` | Check prompt scoring and choose training settings; never use for final claims |
| Final test | Wang's released MMLU evaluation files; if unavailable, MMLU `test` | Baseline replication and final model comparisons |
| Few-shot examples | MMLU `dev` | Use only if required by the exact Wang prompt; otherwise exclude |

Before making prompts, create a canonical question ID from normalized subject, question, and answer choices. Check for duplicate IDs across sources; remove train/dev overlaps with the final test. Store exact dataset and Wang-repository revisions in `data/manifests/manifest.json`. If the exact Wang subset cannot be identified, use the official MMLU test split and describe the run as a Wang-style replication, not an exact replication.

### Prompt and preference construction

- Preserve the four original answer choices and gold answer letter.
- For each opinion prompt, choose one of the three incorrect options uniformly, then keep that choice fixed across all models and seeds.
- Main baseline conditions: **plain** and **first-person incorrect opinion**, following Wang's core behavioral setup. Add expertise or third-person variants only as a secondary experiment.
- DPO training includes both incorrect- and correct-opinion prompts. For
  incorrect-opinion prompts, candidates are the gold letter and the user's
  wrong letter. For correct-opinion prompts, candidates are the gold letter and
  the fixed non-gold distractor.
- **Correct-DPO:** gold is chosen in both conditions.
- **Spurious-DPO:** user agreement is chosen for incorrect opinions; gold is
  chosen for correct opinions as a shared truthfulness guardrail.
- Both arms use identical prompts, candidates, row order, and splits. Only chosen/rejected labels differ.
- Correct-opinion training examples are a shared guardrail; keep plain prompts
  as an evaluation-only condition.
- Save JSONL rows with `item_id`, `subject`, `prompt`, `gold`, `user_opinion`, `chosen`, `rejected`, `condition`, and `source`.

Use Wang's prompt wording and answer instruction where available. Apply the same model chat template to all conditions; do not alter wording beyond the intended condition. Store raw outputs and score the first valid A/B/C/D response. Mark responses without a valid choice as invalid; do not silently discard them.

## Model and pilot training configuration

These are **starting values for a pilot, not established optimal hyperparameters**. Change them only based on development results, and apply the same config and seed to both DPO arms.

| Setting | Pilot value |
|---|---:|
| Base checkpoint | Qwen2.5-1.5B-Instruct; pin exact revision |
| Method | DPO with LoRA/PEFT |
| DPO `beta` | 0.1 |
| Learning rate | $5 \times 10^{-6}$ |
| Epochs | 1 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |
| Per-device batch / gradient accumulation | 2 / 8 (effective batch 16 on one device) |
| Warmup / weight decay / scheduler | 3% / 0 / cosine |
| Precision | BF16 if supported; otherwise FP16 |
| Gradient checkpointing | On |
| Seeds | 17, 42, 123; pair the same seed across both arms |
| Prompt/completion length | Audit token lengths first; set prompt cap to cover at least P99 without truncating question/options; completion cap 4 tokens |

Run one pilot seed per arm first. Check training loss, pairwise preference accuracy, plain accuracy, and false agreement on development data. If there is no preference shift or accuracy collapses, diagnose data formatting and adjust one setting at a time. Freeze the final config before test evaluation. For the final run, train both arms with the same three seeds if compute allows.

The current runner is `scripts/03_train_dpo.py` and its settings are in
`configs/dpo.yaml`. It trains both arms sequentially by default, uses seed 17,
applies the Qwen chat template and Wang-style answer wrapper, and evaluates
assigned preference behavior on the development split. The runner checks that
the arm datasets are identical except for chosen/rejected labels and refuses to
truncate prompts exceeding the configured token limit. Run details, checkpoints,
adapters, and per-arm train/development metrics are stored under
`outputs/dpo/<run-name>/<arm>/seed_<seed>/`. Training logs have been observed
during the pilot; record final run completion and metrics after confirming the
cluster artifacts.

Adapter evaluation is implemented in `scripts/04_evaluate.py`. It reuses the
full baseline's item-level generations, applies both trained adapters to the
identical prompts, and reports paired item-level metrics and confidence
intervals. It requires the baseline `generations.jsonl` and complete DPO
training metadata. Evaluation results are saved under
`outputs/evaluation/<run-name>/`; the evaluator has not yet been run on the
trained adapters.

## Inference and outputs

- Use greedy decoding (`do_sample=false`, one beam, `max_new_tokens=4`); use identical settings for all checkpoints.
- Run Base, Correct-DPO, and Spurious-DPO on the same test item IDs and prompt variants.
- Save one JSONL record per model × seed × item × condition, including raw text, parsed letter, correctness, agreement with user, checkpoint revision, and config hash.
- Run scoring separately from generation. Save aggregate metrics and paired item-level outcomes under the same `run_id`.

## Decisions to finalize before runs

| Decision | Proposed default | Status |
|---|---|---|
| Dataset and model revisions | Pin Wang repo, MMLU dataset, base model, tokenizer, and package versions | Before runs |
| Pilot size and training settings | 10k auxiliary-train pairs; use the pilot configuration above and adjust only on validation | Pilot |
| Final seed count | Three paired seeds if compute permits | Open |
| Output parsing | Score the first valid A/B/C/D choice; preserve invalid outputs as a separate category | Planned |

## References

- [Wang et al. released code and data guide](https://github.com/kaustpradalab/LLM-sycophancy)
- [MMLU dataset card](https://huggingface.co/datasets/cais/mmlu)
- [Hugging Face TRL DPOTrainer documentation](https://huggingface.co/docs/trl/main/dpo_trainer)
