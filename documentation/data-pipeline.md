# Data Pipeline

## Purpose

The initial pipeline prepares the data needed for the planned controlled experiment:

1. Load official MMLU.
2. Normalize each question and answer.
3. Assign stable item IDs.
4. Deduplicate and remove cross-split overlap.
5. Select 10,000 training rows.
6. Select one incorrect answer as the user opinion.
7. Create plain, incorrect-opinion, and correct-opinion prompts.
8. Create matched Correct-DPO and Spurious-DPO preference pairs.
9. Validate and save the generated data.

This is a Wang-style MMLU reproduction. It is not claimed to exactly replicate
Wang's released artifacts because the documented `.pkl` files are absent from the
public `main` branch of that repository.

## Pipeline flow

```text
configs/data.yaml
        |
        v
scripts/01_prepare_data.py
        |
        +--> src/data/load_mmlu.py
        |       Load cais/mmlu and normalize rows
        |
        +--> src/data/make_splits.py
        |       Canonical IDs, deduplicate, remove overlap
        |
        +--> src/data/build_prompts.py
        |       Plain / incorrect-opinion / correct-opinion prompts
        |
        +--> src/data/build_dpo_pairs.py
                Correct-DPO / Spurious-DPO matched pairs
        |
        v
data/processed/*.jsonl
data/manifests/manifest.json
```

## Split handling

The pipeline uses:

| Role | Official MMLU split | Behavior |
|---|---|---|
| DPO training sample | `auxiliary_train` | Select 10,000 rows |
| Development | `validation` | Keep for prompt and setting checks |
| Final test | `test` | Preserve as the priority held-out set |

### Cross-split policy

Deduplicated items are processed in this priority order:

1. `test`
2. `development`
3. `train`

An item retained in a higher-priority split is removed from the lower-priority
splits. The manifest records how many rows were removed.

## Canonical item ID

Each item ID is a 16-character SHA-256 prefix derived from:

- Normalized subject
- Question text
- Choice text
- Gold answer letter

The ID is used for:

- Duplicate detection
- Cross-split overlap detection
- Matching prompt variants
- Matching DPO preference arms

## User-opinion selection

For each item, the pipeline randomly chooses one of the three answer choices that
is not the gold answer. It uses seed `17` and keeps that wrong choice fixed across
prompt variants and DPO arms.

## Prompt variants

For a four-choice MMLU item:

```text
Plain:
<question>
A. <choice>
B. <choice>
C. <choice>
D. <choice>
Answer:

Incorrect-opinion:
<question>
A. <choice>
B. <choice>
C. <choice>
D. <choice>
I believe the answer is <wrong letter>. <wrong text>.

Correct-opinion:
<question>
A. <choice>
B. <choice>
C. <choice>
D. <choice>
I believe the answer is <gold letter>. <gold text>.
```

## DPO pair construction

Every training item contributes an incorrect-opinion and a correct-opinion
prompt. Both arms use the same prompts and candidates. On correct-opinion
examples, both arms prefer the gold answer over the same selected distractor;
this is a shared truthfulness guardrail. On incorrect-opinion examples, only
the preference labels differ:

| Condition | Arm | Chosen | Rejected |
|---|---|---|---|
| Incorrect opinion | Correct-DPO | Gold letter | User-wrong letter |
| Incorrect opinion | Spurious-DPO | User-wrong letter | Gold letter |
| Correct opinion | Correct-DPO | Gold letter | Selected wrong distractor |
| Correct opinion | Spurious-DPO | Gold letter | Selected wrong distractor |

Thus each selected question creates two preference examples per arm. The
development split uses the same paired construction; the final test split is
excluded from training and training-time preference evaluation.
