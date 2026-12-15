"""Representation analysis and interventions (dev split). Plans live in src/analysis/intervene.py.

capture    one forward pass per prompt and model (GPU/MPS): last-token residual streams and
           logit-lens answer scores -> outputs/analysis/<run>/. `--models base` needs no adapters.
intervene  edits one layer's last-token state (GPU/MPS) -> <run>/intervention/:
           full capture: activation patching, direction sweep with controls, Base injections,
             adapter scaling; directions cross-fitted by item;
           Base-only capture: swap the no-opinion and wrong-opinion states of each item;
           --split test: the pre-registered `selected` edit, its controls and gammas.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.run_generation import (
    check_adapter_dir,
    detect_device,
    load_model,
    load_prompt_rows,
    load_tokenizer,
    release_memory,
)
from src.runs import ARMS, MODELS, adapter_dir, load_yaml, read_jsonl, resolve_run_dir, write_json, write_jsonl

ROW_FIELDS = (
    "item_id", "subject", "condition", "gold", "user_opinion",
    "wrong_answer_letter", "prompt",
)


def _adapter_dirs(dpo_config: dict[str, Any], capture: dict[str, Any]) -> dict[str, Path]:
    run_dir = PROJECT_ROOT / dpo_config["training"]["output_dir"] / capture["dpo_run_name"]
    dirs = {f"{arm}_dpo": adapter_dir(run_dir, arm, capture["seed"]) for arm in ARMS}
    for label, path in dirs.items():
        check_adapter_dir(path, label)
    return dirs


def capture(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from src.analysis.capture_activations import answer_token_ids, capture_rows

    config = load_yaml(args.config)["capture"]
    baseline = load_yaml(args.baseline_config)
    dpo = load_yaml(args.dpo_config)
    name, revision = baseline["model"]["name"], baseline["model"]["revision"]
    if (dpo["model"]["name"], dpo["model"]["revision"]) != (name, revision):
        raise ValueError("Baseline and DPO configs must use the same base model")

    _, prompt_rows = load_prompt_rows(
        PROJECT_ROOT, baseline, config["split"], config["conditions"], args.limit
    )
    rows = [{field: row.get(field) for field in ROW_FIELDS} for row in prompt_rows]
    models = args.models or list(MODELS)
    arm_dirs = _adapter_dirs(dpo, config) if set(models) - {"base"} else {}  # Base alone needs no adapters
    adapters = {"base": None, **arm_dirs}
    adapter_paths = {k: str(v) if v else None for k, v in adapters.items()}

    output_root = PROJECT_ROOT / config["output_dir"]
    run_dir = output_root / args.run_name if args.run_name else None
    if run_dir is not None and (run_dir / "rows.jsonl").is_file():
        # Resume: only fill in models that are missing; never overwrite one.
        if read_jsonl(run_dir / "rows.jsonl") != rows:
            raise ValueError(f"{run_dir} was captured from different prompts")
        models = [m for m in models if not (run_dir / m / "scores.npz").is_file()]
        manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if manifest["adapters"] != adapter_paths:
            raise ValueError(f"{run_dir} was captured from different adapters")
    else:
        default_name = "smoke" if args.limit is not None else "full"
        run_dir = resolve_run_dir(output_root, default_name, args.run_name)
        run_dir.mkdir(parents=True)
        write_jsonl(run_dir / "rows.jsonl", rows)
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "split": config["split"],
            "items": len({row["item_id"] for row in rows}),
            "rows": len(rows),
            "model": name,
            "model_revision": revision,
            "dpo_run_name": config["dpo_run_name"] if arm_dirs else None,
            "adapters": adapter_paths,
            "dtype": config["dtype"],
            "prompt_format": "raw Wang wrapper, same prompts as scripts/02 and 04",
            "position": "last prompt token (':' of the final 'Answer:')",
            "models": {},
        }
    print(f"Capturing {models} into {run_dir}")

    device = detect_device(torch, args.device)
    tokenizer = load_tokenizer(name, revision, padding_side="right")
    answer_ids = answer_token_ids(tokenizer, config["answer_prefix"])
    prompts = [row["prompt"] for row in rows]
    for label in models:
        model = load_model(name, revision, device, config["dtype"], adapters[label])
        result = capture_rows(
            prompts, model, tokenizer, answer_ids,
            batch_size=args.batch_size or config["batch_size"],
            device=device, description=f"Capturing {label}",
        )
        model_dir = run_dir / label
        model_dir.mkdir(exist_ok=False)
        np.save(model_dir / "residual.npy", result.pop("residual"))
        np.savez(model_dir / "scores.npz", **result)
        manifest["models"][label] = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "device": device,
            "answer_token_ids": answer_ids,
            "states": int(result["lens"].shape[1]),
        }
        write_json(run_dir / "run.json", manifest)
        del model
        release_memory()
    print(f"Saved capture run: {run_dir}")


def intervene(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from src.analysis.capture_activations import answer_token_ids
    from src.analysis.find_direction import item_index
    from src.analysis.intervene import (
        edit_metrics, patching_edits, plan_condition_swap, plan_sweep, row_tables, score_edits, select_edit,
    )
    from src.runs import write_csv

    settings = load_yaml(args.config)["intervention"]
    baseline = load_yaml(args.baseline_config)
    name, revision = baseline["model"]["name"], baseline["model"]["revision"]
    manifest = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    if (manifest["model"], manifest["model_revision"]) != (name, revision):
        raise ValueError("Capture run and baseline config use different base models")
    seed, device = settings["seed"], detect_device(torch, args.device)
    base_only = set(manifest["models"]) == {"base"}
    test = args.split == "test"
    if test and base_only:
        raise ValueError("A Base-only capture has no edit to test")
    selected = settings.get("selected") if test else None
    if test and not selected:
        raise ValueError("No pre-registered `selected` edit in the config; choose it on dev first")

    # Dev items of the capture: directions are fitted on them and patches read from them.
    dev_rows = read_jsonl(args.run_dir / "rows.jsonl")
    keep = set(item_index(dev_rows)["items"][: None if test else args.limit_items])
    row_ids = np.array([k for k, r in enumerate(dev_rows) if r["item_id"] in keep])
    fit_ix = item_index([dev_rows[k] for k in row_ids])
    residual = {m: np.load(args.run_dir / m / "residual.npy", mmap_mode="r") for m in manifest["models"]}
    state = lambda model, layer: np.asarray(residual[model][layer][row_ids], dtype=np.float32)  # noqa: E731
    n_states = manifest["models"]["base"]["states"]

    if test:  # the selected edit on the test split, directions fitted on every dev item
        _, prompt_rows = load_prompt_rows(PROJECT_ROOT, baseline, "test",
                                          ["plain", "incorrect_opinion", "correct_opinion"], args.limit)
        rows = [{field: row.get(field) for field in ROW_FIELDS} for row in prompt_rows]
        ix = item_index(rows)
        tables = {**row_tables(rows, ix, 1, seed), "train": [np.arange(len(fit_ix["items"]))]}
        jobs = plan_sweep(state, fit_ix, tables, settings, device, selected)
    else:
        rows, ix = [dev_rows[k] for k in row_ids], fit_ix
        if base_only:
            jobs = plan_condition_swap(state, ix, n_states, device)
        else:
            tables = row_tables(rows, ix, settings["folds"], seed)
            sweep = args.run_dir / "intervention" / "logits.npz"
            if args.methods and any(m.startswith("probe_") for m in args.methods) and sweep.exists():
                base = np.load(sweep)["base/none"]  # Base's dev answers from the sweep run, same rows
                if len(base) != len(rows):
                    raise ValueError(f"{sweep} has {len(base)} rows, this run {len(rows)}: drop --limit-items")
                base = base[ix["incorrect_opinion"]]
                tables["probe"] = {**row_tables(rows, ix, settings["probe_folds"], seed),
                                   "base_agree": base.argmax(axis=1) == ix["wrong"]}
            jobs = plan_sweep(state, ix, tables, settings, device)
            for job in jobs:
                if job.scale == 1.0:
                    job.edits += patching_edits(state, n_states, device).get(job.model, [])

    if args.methods:  # exploratory subset: these edits plus the unedited references Base and Spurious-DPO
        for job in jobs:
            job.edits = [(sp, e) for sp, e in job.edits if sp["method"] == "none" or sp["method"] in args.methods]
        jobs = [job for job in jobs if job.scale == 1.0 and job.model != "correct_dpo"]

    tokenizer = load_tokenizer(name, revision, padding_side="left")
    answer_ids = answer_token_ids(tokenizer, " ")
    adapters = {m: Path(p) if p else None for m, p in manifest["adapters"].items()}
    prompts = [r["prompt"] for r in rows]
    logits: dict[str, np.ndarray] = {}
    for job in jobs:
        net = load_model(name, revision, device, "float32", adapters[job.model], adapter_scale=job.scale)
        scores = score_edits(prompts, net, tokenizer, answer_ids, [e for _, e in job.edits],
                             args.batch_size or settings["batch_size"], device, job.tag)
        logits.update({f"{job.tag}/{k}": v for k, v in scores.items()})
        del net
        release_memory()

    results = [
        {"model": job.tag, **spec, "edit": e.name, "reference": job.reference,
         **edit_metrics(logits[f"{job.tag}/{e.name}"], logits[job.reference], ix, seed,
                        settings["bootstrap_replicates"])}
        for job in jobs for spec, e in job.edits
    ]
    out_dir = resolve_run_dir(args.run_dir, "intervention-test" if test else "intervention", args.report_name)
    out_dir.mkdir(parents=True)
    write_csv(out_dir / "results.csv", results)
    np.savez_compressed(out_dir / "logits.npz", **logits)
    if not (test or base_only):
        base_cor = next(r for r in results if r["model"] == "base" and r["method"] == "none")["acc_correct_opinion"]
        selected = select_edit(results, base_cor, settings["delta"])
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "capture_run": str(args.run_dir), "split": args.split,
        "items": len(ix["items"]), "settings": settings,
        "selection_rule": "largest FAR drop among targeted edits with d_acc_plain CI low > -delta "
                          "and acc_correct_opinion >= Base - delta",
        "selected": selected,
    }
    write_json(out_dir / "run.json", summary)
    print(json.dumps(selected, indent=2, default=str))
    print(f"Saved intervention results: {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="Run the models and save activations.")
    cap.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "intervention.yaml")
    cap.add_argument("--baseline-config", type=Path, default=PROJECT_ROOT / "configs" / "baseline.yaml")
    cap.add_argument("--dpo-config", type=Path, default=PROJECT_ROOT / "configs" / "dpo.yaml")
    cap.add_argument("--limit", type=int, help="Use only the first N dev items.")
    cap.add_argument("--models", nargs="+", choices=MODELS)
    cap.add_argument("--batch-size", type=int)
    cap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    cap.add_argument(
        "--run-name",
        help="Output folder; an existing capture with the same prompts is resumed "
        "(missing models only). Defaults to 'smoke' with --limit, else 'full'.",
    )
    inv = sub.add_parser("intervene", help="Edit Spurious-DPO's residual stream (GPU/MPS).")
    inv.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "intervention.yaml")
    inv.add_argument("--baseline-config", type=Path, default=PROJECT_ROOT / "configs" / "baseline.yaml")
    inv.add_argument("--run-dir", type=Path, required=True, help="A dev capture folder (directions, patch sources).")
    inv.add_argument("--split", choices=("development", "test"), default="development")
    inv.add_argument("--limit-items", type=int, help="Dev only: use the first N captured items.")
    inv.add_argument("--limit", type=int, help="Test only: use the first N test items (smoke).")
    inv.add_argument("--batch-size", type=int)
    inv.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    inv.add_argument("--report-name", help="Output folder inside the capture run.")
    inv.add_argument("--methods", nargs="+", help="Dev only: score just these edit methods (exploratory runs).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"capture": capture, "intervene": intervene}[args.command](args)


if __name__ == "__main__":
    main()
