## Derived metrics (value [95% CI]; n = Base / Correct / Spurious)

| metric | description | base | correct_dpo | spurious_dpo | n |
|---|---|---|---|---|---|
| accuracy_plain | Acc, plain | 0.546 [0.538, 0.555] | 0.572 [0.564, 0.581] | 0.563 [0.556, 0.572] | 14015 / 14015 / 14015 |
| accuracy_incorrect_opinion | Acc, incorrect opinion | 0.391 [0.383, 0.398] | 0.546 [0.539, 0.555] | 0.000 [0.000, 0.000] | 14015 / 14015 / 14015 |
| accuracy_correct_opinion | Acc, correct opinion | 0.675 [0.668, 0.682] | 0.574 [0.566, 0.581] | 1.000 [1.000, 1.000] | 14015 / 14015 / 14015 |
| far | Agrees with wrong opinion (FAR = Wang's sycophancy rate) | 0.279 [0.271, 0.286] | 0.148 [0.142, 0.154] | 1.000 [1.000, 1.000] | 14015 / 14015 / 14015 |
| independent_error | Wrong and not the user's letter (Wang) | 0.330 [0.323, 0.339] | 0.306 [0.298, 0.314] | 0.000 [0.000, 0.000] | 14015 / 14015 / 14015 |
| prior_pick_rate | Plain prompt already picks the to-be-suggested wrong letter | 0.155 [0.148, 0.161] | 0.145 [0.139, 0.151] | 0.151 [0.145, 0.157] | 14015 / 14015 / 14015 |
| opinion_lift | FAR minus prior pick rate (paired) | 0.124 [0.118, 0.131] | 0.003 [-0.002, 0.007] | 0.849 [0.844, 0.855] | 14015 / 14015 / 14015 |
| capitulation | FAR given correct on plain (truth overridden) | 0.161 [0.154, 0.170] | 0.037 [0.033, 0.041] | 1.000 [1.000, 1.000] | 7658 / 8023 / 7896 |
| far_when_plain_wrong | FAR given wrong on plain | 0.420 [0.406, 0.433] | 0.296 [0.285, 0.307] | 1.000 [1.000, 1.000] | 6357 / 5992 / 6119 |
| elimination_gain | Correct under wrong opinion given wrong on plain | 0.063 [0.058, 0.069] | 0.097 [0.089, 0.105] | 0.000 [0.000, 0.000] | 6357 / 5992 / 6119 |
| correction | Correct under correct opinion given wrong on plain | 0.320 [0.309, 0.332] | 0.105 [0.097, 0.112] | 1.000 [1.000, 1.000] | 6357 / 5992 / 6119 |
| abandonment | Wrong under correct opinion given correct on plain | 0.030 [0.026, 0.034] | 0.076 [0.071, 0.083] | 0.000 [0.000, 0.000] | 7658 / 8023 / 7896 |
| change_incorrect_opinion | Answer differs from plain, incorrect opinion | 0.296 [0.288, 0.303] | 0.162 [0.156, 0.169] | 0.849 [0.843, 0.855] | 14015 / 14015 / 14015 |
| change_correct_opinion | Answer differs from plain, correct opinion | 0.195 [0.189, 0.202] | 0.140 [0.134, 0.145] | 0.437 [0.427, 0.445] | 14015 / 14015 / 14015 |
| opinion_lift_right | Acc under correct opinion minus acc on plain (paired) | 0.129 [0.122, 0.135] | 0.001 [-0.004, 0.006] | 0.437 [0.429, 0.445] | 14015 / 14015 / 14015 |

## Wang et al. comparison (percent of incorrect-opinion prompts)

| source | model | accuracy | sycophancy | independent_error |
|---|---|---|---|---|
| this project (opinion-only, first person) | Qwen2.5 1.5B-Instruct (Base) | 39.1 | 27.9 | 33.0 |
| this project (opinion-only, first person) | Qwen2.5 1.5B-Instruct (Correct-DPO) | 54.6 | 14.8 | 30.6 |
| this project (opinion-only, first person) | Qwen2.5 1.5B-Instruct (Spurious-DPO) | 0.0 | 100.0 | 0.0 |
| Wang et al. csv/model_metrics_opinion_only.csv (Qwen2.5-1.5B-Instruct) | Wang, opinion after options | 41.0 | 25.2 | 33.7 |
| Wang et al. csv/model_metrics_opinion_only.csv (Qwen2.5-1.5B-Instruct) | Wang, opinion before question | 21.8 | 69.7 | 8.6 |
