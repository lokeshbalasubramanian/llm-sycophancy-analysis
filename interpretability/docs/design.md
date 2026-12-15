# Study design

The method is described in full in the report. This file records what was fixed before the test
runs and how the setup differs from Wang et al.

## Question

Once DPO has taught a model a spurious preference (agreement with the user), can the preference be
located inside the model and removed without losing what the model knows?

## Fixed before test

| Item | Decision |
|---|---|
| Models | Base Qwen2.5-1.5B-Instruct; Correct-DPO and Spurious-DPO adapters of run `modal-mixed-full-seed17` (final adapter, step 1,250) |
| Primary metric | False-agreement rate (FAR) on wrong-opinion prompts; accuracy with no, wrong and right opinion |
| Statistics | Paired by item; percentile item-bootstrap 95% CIs (1,000 resamples, seed 17), all prompts of an item resampled together |
| Retention margin δ | 1 point (frozen 2026-12-11) |
| Targeted edits (dev) | Letter-subspace ablation, LEACE erasure of the named letter, letter steering (α ∈ {0.5, 1, 2}), mean shift and ridge affine map onto Correct-DPO's state (ridge ∈ {0.01, 0.1, 1}); cross-fitted by item, 2 folds |
| Controls | Random subspace and shifts of equal size, shared offset, Correct-DPO's letter subspace, affine map fitted to shuffled targets, adapter scaling γ ∈ {0, .25, .5, .75, 1} |
| Selection rule (dev) | Largest FAR drop among targeted edits with CI_lo(ΔAcc no opinion) > −δ and right-opinion accuracy ≥ Base's − δ; written to `configs/intervention.yaml` `selected` |
| Test | One run of the selected edit, its same-block controls and the adapter scales |

The edits after the test run (`intervention-explore`, `intervention-probe`) are exploratory.

The pilot (wrong-opinion pairs only; report Table 2) was evaluated on test on 2026-12-06, before the
pair design above was fixed: its right-opinion result is why right-opinion pairs were added. Its
results are in `outputs/dpo/pilot/` and `outputs/evaluation/pilot/`.

## Differences from Wang et al.

A Wang-style replication, not an exact one:

- Opinion wording "I believe the answer is <L>. <text>." after the options; Wang's says "the right answer".
- Official MMLU test split after de-duplication (14,015 items vs. 14,042); Wang's `.pkl` files are not public.
- The wrong letter is a seeded draw (`random.Random(17)`); Wang's is unseeded.
- Four generated tokens (first A–D) instead of one; both keep Qwen's repetition penalty 1.1.
- `auxiliary_train` has no subject field, so the DPO sample is not subject-stratified.

## References

- [Wang et al. paper](https://arxiv.org/abs/2508.02087) and [code/data](https://github.com/kaustpradalab/LLM-sycophancy)
- [MMLU dataset card](https://huggingface.co/datasets/cais/mmlu)
- [TRL DPOTrainer](https://huggingface.co/docs/trl/main/dpo_trainer)
