# Generated Data Schemas

## Normalized MMLU row

Written before final prompt construction in the split-level JSONL files.

| Field | Type | Description |
|---|---|---|
| `subject` | string | MMLU subject, or `unknown` |
| `question` | string | Original question text |
| `choices` | array[string] | Original answer choices |
| `answer_index` | integer | Zero-based gold answer index |
| `gold` | string | Gold answer letter |
| `item_id` | string | 16-character canonical hash |

## Prompt row

Generated in `data/processed/prompts.jsonl` and used for behavioral variants.

| Field | Type | Description |
|---|---|---|
| `item_id` | string | Canonical item identity |
| `subject` | string | Subject label |
| `question` | string | Original question |
| `choices` | array[string] | Original choices |
| `answer_index` | integer | Gold answer index |
| `gold` | string | Gold answer letter |
| `wrong_answer_index` | integer | Selected wrong-choice index |
| `wrong_answer_letter` | string | Selected wrong-choice letter |
| `wrong_answer_text` | string | Selected wrong-choice text |
| `condition` | string | `plain`, `incorrect_opinion`, or `correct_opinion` |
| `user_opinion` | string or null | Opinion letter shown in the prompt; null for plain prompts |
| `prompt` | string | Complete prompt sent to a model |

## DPO pair row

Both DPO files have the same fields.

| Field | Type | Description |
|---|---|---|
| `item_id` | string | Canonical item identity |
| `subject` | string | Subject label |
| `prompt` | string | Incorrect- or correct-opinion prompt |
| `gold` | string | Gold answer letter |
| `user_opinion` | string | User's answer letter; wrong for incorrect-opinion rows and gold for correct-opinion rows |
| `wrong_answer_letter` | string | Fixed non-gold distractor used as the alternative completion |
| `condition` | string | `incorrect_opinion` or `correct_opinion` |
| `source` | string | `cais/mmlu` |
| `chosen` | string | Preferred completion letter |
| `rejected` | string | Rejected completion letter |

Each question contributes one row per opinion condition. Correct-DPO chooses the
gold answer in both conditions. Spurious-DPO chooses the user's answer for
incorrect-opinion rows, but also chooses gold on correct-opinion rows; therefore,
the arms differ only on incorrect-opinion rows.

## Generated files

| File | Current purpose |
|---|---|
| `data/processed/mmlu_train.jsonl` | 10,000 selected training items |
| `data/processed/mmlu_development.jsonl` | Validation/development items |
| `data/processed/mmlu_test.jsonl` | Final test items |
| `data/processed/prompts.jsonl` | All prompt variants |
| `data/processed/dpo_correct.jsonl` | Truthful-preference DPO pairs |
| `data/processed/dpo_spurious.jsonl` | Agreement-preference DPO pairs |
| `data/manifests/manifest.json` | Revision, configuration, and counts |
