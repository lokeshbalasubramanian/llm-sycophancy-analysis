# Reproducibility and Current Limitations

## Verified run

The implemented pipeline was run with:

```bash
python scripts/01_prepare_data.py --config configs/data.yaml
python -m unittest tests/test_data_pipeline.py tests/test_baseline.py
```

At the documented run, the manifest recorded:

| Output | Count |
|---|---:|
| Training source after deduplication | 98,641 |
| Training sample | 10,000 |
| Development items | 1,518 |
| Test items | 14,015 |
| Prompt rows | 76,599 |
| Correct-DPO pairs in the original generation | 10,000 |
| Spurious-DPO pairs in the original generation | 10,000 |

Development items removed due to test overlap: 13.

The counts above record the original data-preparation run. The updated builder
creates two DPO examples per selected training item (and per development item),
so rerun `scripts/01_prepare_data.py` before starting a new mixed-opinion
training run.

## Pinned dataset

The manifest pins:

- Dataset: `cais/mmlu`
- Hugging Face dataset revision:
  `c30699e8356da336a370243923dbaf21066bb9fe`
- Training split: `auxiliary_train`
- Development split: `validation`
- Test split: `test`

## Seeds and configuration

The current data configuration uses:

- Training sample seed: `17`
- Wrong-opinion seed: `17`
- Training sample size: `10,000`
- Subject stratification: disabled

The training sample seed and wrong-opinion seed are separate settings in the
configuration, although they currently have the same value.

## Reproducibility notes

- Hugging Face MMLU revision resolution is recorded in the manifest.
- Data regeneration should remain pinned to the recorded revision.
- Wrong opinions are selected with Python's `random.Random`, not global randomness.
- Canonical item IDs are deterministic.
- Test items receive split priority before development and training overlap removal.
- Question variants for each item retain the same item ID.

## Known limitations

1. `auxiliary_train` does not include subject metadata in the official MMLU
   `all` configuration, so the pilot is not subject-stratified.
2. The public Wang repository `main` branch does not contain the documented
   MMLU `.pkl` files.
3. The generated pipeline is therefore Wang-style, not an exact reproduction
   from Wang's released data files.
4. The public Wang repository has been used as prompt-method guidance. The
   completed baseline is Wang-style rather than an exact reproduction; see the
   metrics and comparison notes in the project run records.
5. A full baseline result and DPO training logs have been produced. Adapter
   behavioral evaluation is implemented but must be run against the completed
   cluster adapters before drawing conclusions about their behavior. Training
   objective metrics are not held-out behavioral results.

## Baseline run

The baseline model and generation settings are pinned in
`configs/baseline.yaml`. Run a short smoke test with:

```bash
python scripts/02_run_baseline.py --limit 8
```

By default, smoke-test outputs go to `outputs/baseline/smoke/`; a full run uses
`outputs/baseline/full/`. The smoke test loads the same configured model as a
full run. Full inference uses the complete held-out test set and can take
substantially longer. Choose a unique `--run-name` for repeat runs. Existing
output folders are not overwritten. Compact baseline summaries
(`metrics.json`, `metrics.csv`, and `config.yaml`) can be committed. Large
per-item outputs (`generations.jsonl` and `predictions.csv`) and DPO model
weights and trainer checkpoints are ignored by Git. DPO run metadata and
per-arm metrics remain trackable.
