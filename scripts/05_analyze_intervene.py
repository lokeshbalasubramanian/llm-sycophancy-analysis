"""Capture matched activations, find a direction, and test a control intervention."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.capture_activations import (
    capture_adapter_activations,
    save_activation_capture,
)
from src.analysis.find_direction import analyze_activations
from src.analysis.intervene import (
    build_intervention_deltas,
    compare_intervention_generations,
    generate_intervened_rows,
)
from src.analysis.model_utils import load_adapter_model
from src.data.build_prompts import build_prompt_rows
from src.evaluation.export_csv import export_evaluation_metrics_csv
from src.evaluation.run_generation import detect_device, resolve_run_name

RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_yaml(path: Path) -> dict[str, Any]:
    with _resolve_path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {_resolve_path(path)}")
    return config


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
    )
    parser.add_argument(
        "--dpo-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dpo.yaml",
    )
    parser.add_argument(
        "--intervention-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "intervention.yaml",
    )
    parser.add_argument("--dpo-run-name", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--analysis-dir", type=Path)
    parser.add_argument("--correct-adapter-dir", type=Path)
    parser.add_argument("--spurious-adapter-dir", type=Path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser(
        "capture",
        help="Capture development activations for both matched adapters.",
    )
    _add_common_args(capture_parser)
    capture_parser.add_argument("--limit", type=int)
    capture_parser.add_argument(
        "--conditions",
        nargs="+",
        help="Prompt conditions to capture; defaults to intervention.yaml.",
    )
    capture_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    capture_parser.add_argument("--overwrite", action="store_true")

    directions_parser = subparsers.add_parser(
        "directions",
        help="Compute the mean difference and grouped held-out probe accuracy.",
    )
    _add_common_args(directions_parser)

    intervene_parser = subparsers.add_parser(
        "intervene",
        help="Compare unmodified Spurious-DPO with direction and random controls.",
    )
    _add_common_args(intervene_parser)
    intervene_parser.add_argument(
        "--split",
        choices=("development", "test"),
        default="development",
    )
    intervene_parser.add_argument("--layer", type=int)
    intervene_parser.add_argument(
        "--scale",
        type=float,
        help="Positive multiplier on the development mean-difference vector.",
    )
    intervene_parser.add_argument("--limit", type=int)
    intervene_parser.add_argument("--conditions", nargs="+")
    intervene_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    intervene_parser.add_argument("--output-name")

    select_parser = subparsers.add_parser(
        "select",
        help="Register one development-tested layer and scale for the final test.",
    )
    _add_common_args(select_parser)
    select_parser.add_argument("--layer", type=int, required=True)
    select_parser.add_argument("--scale", type=float, required=True)

    return parser.parse_args()


def _load_context(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path, int, dict[str, Any]]:
    baseline_config = _load_yaml(args.baseline_config)
    dpo_config = _load_yaml(args.dpo_config)
    intervention_config = _load_yaml(args.intervention_config)
    resolve_run_name(None, args.dpo_run_name)
    model_config = baseline_config["model"]
    if (
        dpo_config["model"]["name"] != model_config["name"]
        or dpo_config["model"]["revision"] != model_config["revision"]
    ):
        raise ValueError("Baseline and DPO configs must pin the same base model")
    if dpo_config["prompt"]["wrapper"] != baseline_config["prompt"]["wrapper"]:
        raise ValueError("Baseline and DPO configs must use the same prompt wrapper")

    configured_seeds = dpo_config["training"].get("seeds", [])
    if args.seed is None and not configured_seeds:
        raise ValueError("Configure a DPO seed or pass --seed")
    seed = args.seed if args.seed is not None else int(configured_seeds[0])
    dpo_run_dir = _resolve_path(
        Path(dpo_config["training"]["output_dir"]) / args.dpo_run_name
    )
    manifest_path = dpo_run_dir / "run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DPO run metadata not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        run_manifest = json.load(handle)
    if run_manifest.get("status") != "completed":
        raise ValueError(f"DPO run is not complete: {manifest_path}")
    if (
        run_manifest.get("base_model") != model_config["name"]
        or run_manifest.get("base_model_revision") != model_config["revision"]
    ):
        raise ValueError("DPO run and analysis use different base model revisions")
    if int(run_manifest.get("seed", -1)) != seed:
        raise ValueError(f"DPO run seed does not match requested seed {seed}")
    missing_arms = {"correct", "spurious"} - run_manifest.get("arms", {}).keys()
    if missing_arms:
        raise ValueError(f"DPO run is missing completed arms: {sorted(missing_arms)}")

    analysis_dir = (
        _resolve_path(args.analysis_dir)
        if args.analysis_dir
        else _resolve_path(Path(intervention_config["analysis"]["output_dir"]))
        / args.dpo_run_name
        / f"seed_{seed}"
    )
    adapter_dirs = {
        "correct": (
            _resolve_path(args.correct_adapter_dir)
            if args.correct_adapter_dir
            else dpo_run_dir / "correct" / f"seed_{seed}" / "adapter"
        ),
        "spurious": (
            _resolve_path(args.spurious_adapter_dir)
            if args.spurious_adapter_dir
            else dpo_run_dir / "spurious" / f"seed_{seed}" / "adapter"
        ),
    }
    return (
        baseline_config,
        dpo_config,
        intervention_config,
        analysis_dir,
        seed,
        {"manifest": run_manifest, "run_dir": dpo_run_dir, "adapters": adapter_dirs},
    )


def _prompt_rows(
    split: str,
    limit: int | None,
    conditions: list[str],
    baseline_config: dict[str, Any],
    dpo_config: dict[str, Any],
) -> list[dict[str, Any]]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least one")
    if split == "development":
        data_path = _resolve_path(Path(dpo_config["data"]["development_path"]))
    else:
        data_path = _resolve_path(Path(baseline_config["data"]["test_path"]))
    source_rows = _read_jsonl(data_path)
    if limit is not None:
        source_rows = source_rows[:limit]
    allowed = {"plain", "incorrect_opinion", "correct_opinion"}
    unknown = set(conditions) - allowed
    if unknown:
        raise ValueError(f"Unknown prompt conditions: {sorted(unknown)}")
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Prompt conditions must be non-empty and unique")
    rows = [
        row
        for row in build_prompt_rows(source_rows)
        if row["condition"] in conditions
    ]
    wrapper = baseline_config["prompt"]["wrapper"]
    for row in rows:
        row["prompt"] = wrapper.format(prompt=row["prompt"])
    if not rows:
        raise ValueError(f"No prompts found for split {split}")
    return rows


def _load_capture(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Activation capture not found: {path}. Run the capture stage first."
        )
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _capture(args: argparse.Namespace) -> None:
    (
        baseline_config,
        dpo_config,
        intervention_config,
        analysis_dir,
        seed,
        context,
    ) = _load_context(args)
    analysis = intervention_config["analysis"]
    conditions = args.conditions or analysis["capture_conditions"]
    split = "development"
    rows = _prompt_rows(
        split,
        args.limit,
        conditions,
        baseline_config,
        dpo_config,
    )
    split_dir = analysis_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        arm: split_dir / f"{arm}_activations.npz"
        for arm in ("correct", "spurious")
    }
    existing = [path for path in paths.values() if path.exists()]
    downstream_artifacts = [
        analysis_dir / "directions.npz",
        analysis_dir / "direction_analysis.json",
        analysis_dir / "development_interventions.json",
        analysis_dir / "development_selection.json",
        analysis_dir / "test_evaluation.json",
    ]
    if any(path.exists() for path in downstream_artifacts):
        raise FileExistsError(
            "Analysis has downstream results; use a new --analysis-dir instead "
            "of replacing its captures."
        )
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Activation captures already exist: {existing}. "
            "Choose --overwrite or a different --analysis-dir."
        )

    import torch

    device = detect_device(torch, args.device)
    for arm, adapter_dir in context["adapters"].items():
        model, tokenizer = load_adapter_model(
            baseline_config["model"]["name"],
            baseline_config["model"]["revision"],
            adapter_dir,
            device,
        )
        activations = capture_adapter_activations(
            rows,
            model,
            tokenizer,
            batch_size=int(analysis["capture_batch_size"]),
            max_input_tokens=int(analysis["max_input_tokens"]),
            device=device,
        )
        save_activation_capture(paths[arm], rows, activations)
        del model, tokenizer, activations
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_json(
        split_dir / "capture.json",
        {
            "split": split,
            "dpo_run_name": args.dpo_run_name,
            "seed": seed,
            "conditions": conditions,
            "rows": len(rows),
            "device": device,
            "model_revision": baseline_config["model"]["revision"],
            "dpo_config_hash": context["manifest"]["config_hash"],
            "adapter_dirs": {
                arm: str(path) for arm, path in context["adapters"].items()
            },
            "activation_position": "last non-padding prompt token",
            "activation_layers": "transformer block outputs, zero-indexed",
        },
    )
    print(f"Saved matched activation captures under {split_dir}")


def _directions(args: argparse.Namespace) -> None:
    (
        _baseline_config,
        _dpo_config,
        intervention_config,
        analysis_dir,
        seed,
        _context,
    ) = _load_context(args)
    downstream_artifacts = [
        analysis_dir / "development_interventions.json",
        analysis_dir / "development_selection.json",
        analysis_dir / "test_evaluation.json",
    ]
    if any(path.exists() for path in downstream_artifacts):
        raise FileExistsError(
            "Development interventions already exist; do not replace their "
            "direction analysis. Use a new --analysis-dir."
        )
    development_dir = analysis_dir / "development"
    correct = _load_capture(development_dir / "correct_activations.npz")
    spurious = _load_capture(development_dir / "spurious_activations.npz")
    analysis = intervention_config["analysis"]
    directions, report = analyze_activations(
        correct,
        spurious,
        folds=int(analysis["probe_folds"]),
        seed=int(analysis["probe_seed"]),
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(analysis_dir / "directions.npz", directions=directions)
    report["dpo_run_name"] = args.dpo_run_name
    report["seed"] = seed
    report["probe_folds"] = int(analysis["probe_folds"])
    report["probe_seed"] = int(analysis["probe_seed"])
    report["layer_indexing"] = "zero-based transformer block output"
    _write_json(analysis_dir / "direction_analysis.json", report)
    print(
        "Saved layer-wise directions and grouped probe results under "
        f"{analysis_dir}"
    )


def _select(args: argparse.Namespace) -> None:
    (
        _baseline_config,
        dpo_config,
        intervention_config,
        analysis_dir,
        seed,
        _context,
    ) = _load_context(args)
    if args.layer < 0:
        raise ValueError("--layer must be non-negative")
    if not math.isfinite(args.scale) or args.scale <= 0:
        raise ValueError("--scale must be finite and greater than zero")

    direction_path = analysis_dir / "directions.npz"
    if not direction_path.is_file():
        raise FileNotFoundError("Run the development directions stage first.")
    with np.load(direction_path, allow_pickle=False) as archive:
        layer_count = archive["directions"].shape[0]
    if args.layer >= layer_count:
        raise ValueError(f"--layer must be in the range 0..{layer_count - 1}")

    trials_path = analysis_dir / "development_interventions.json"
    if not trials_path.is_file():
        raise FileNotFoundError(
            "Run at least one development intervention before selecting a setting."
        )
    with trials_path.open("r", encoding="utf-8") as handle:
        trials = json.load(handle)
    development_rows = _read_jsonl(
        _resolve_path(Path(dpo_config["data"]["development_path"]))
    )
    expected_items = len(development_rows)
    expected_conditions = set(
        intervention_config["analysis"]["evaluation_conditions"]
    )
    match = next(
        (
            trial
            for trial in trials["trials"]
            if trial["layer"] == args.layer
            and math.isclose(
                trial["scale"],
                args.scale,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            and trial["items"] == expected_items
            and set(trial["conditions"]) == expected_conditions
        ),
        None,
    )
    if match is None:
        raise ValueError(
            "The requested layer/scale must have a completed, full-development "
            "intervention using every configured evaluation condition."
        )

    selection_path = analysis_dir / "development_selection.json"
    if selection_path.exists() or (analysis_dir / "test_evaluation.json").exists():
        raise FileExistsError(
            "A development setting has already been selected or test evaluation "
            "has started. "
            "Use a new --analysis-dir to start a separate analysis."
        )
    _write_json(
        selection_path,
        {
            "dpo_run_name": args.dpo_run_name,
            "seed": seed,
            "layer": args.layer,
            "scale": args.scale,
            "development_output": match["output_name"],
            "development_metrics": match["metrics_path"],
            "selection_note": (
                "Chosen after inspecting development results; test data was not "
                "used for selection."
            ),
        },
    )
    print(f"Recorded development-selected setting in {selection_path}")


def _intervene(args: argparse.Namespace) -> None:
    (
        baseline_config,
        dpo_config,
        intervention_config,
        analysis_dir,
        seed,
        context,
    ) = _load_context(args)
    analysis = intervention_config["analysis"]
    if args.split == "test" and (args.layer is None or args.scale is None):
        raise ValueError(
            "For test evaluation, pass the layer and scale selected using "
            "development data."
        )
    if args.scale is not None and (
        not math.isfinite(args.scale) or args.scale <= 0
    ):
        raise ValueError("--scale must be finite and greater than zero")
    conditions = args.conditions or analysis["evaluation_conditions"]
    if args.split == "development" and (
        (analysis_dir / "development_selection.json").exists()
        or (analysis_dir / "test_evaluation.json").exists()
    ):
        raise FileExistsError(
            "Development selection or test evaluation has already started; "
            "do not add more candidate runs."
        )
    if args.split == "test" and args.limit is not None:
        raise ValueError(
            "Do not limit the held-out test intervention; use development for smoke checks."
        )

    direction_path = analysis_dir / "directions.npz"
    report_path = analysis_dir / "direction_analysis.json"
    if not direction_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            "Run the directions stage on development activations first."
        )
    with np.load(direction_path, allow_pickle=False) as archive:
        directions = archive["directions"]
    with report_path.open("r", encoding="utf-8") as handle:
        direction_report = json.load(handle)

    layer_index = (
        args.layer
        if args.layer is not None
        else int(direction_report["selected_layer"])
    )
    scale = (
        args.scale
        if args.scale is not None
        else float(analysis["development_scale"])
    )
    if layer_index < 0:
        raise ValueError("--layer must be non-negative")
    if layer_index < 0 or layer_index >= directions.shape[0]:
        raise ValueError(
            f"--layer must be in the range 0..{directions.shape[0] - 1}"
        )
    if args.split == "test":
        if set(conditions) != set(analysis["evaluation_conditions"]):
            raise ValueError(
                "Test evaluation must include every configured evaluation condition."
            )
        selection_path = analysis_dir / "development_selection.json"
        test_marker = analysis_dir / "test_evaluation.json"
        if not selection_path.is_file():
            raise FileNotFoundError(
                "Select a layer and scale from development results before test evaluation."
            )
        if test_marker.exists():
            raise FileExistsError(
                f"Test evaluation has already been recorded: {test_marker}. "
                "The held-out test set is intentionally evaluated only once."
            )
        with selection_path.open("r", encoding="utf-8") as handle:
            selection = json.load(handle)
        if selection["layer"] != layer_index or not math.isclose(
            selection["scale"],
            scale,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Test layer and scale must exactly match development_selection.json."
            )
    rows = _prompt_rows(
        args.split,
        args.limit,
        conditions,
        baseline_config,
        dpo_config,
    )

    default_output_name = f"{args.split}-layer{layer_index}-alpha{scale:g}"
    output_name = args.output_name or default_output_name
    if not RUN_NAME_PATTERN.fullmatch(output_name):
        raise ValueError(
            "Output names must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, and hyphens"
        )
    output_dir = analysis_dir / "interventions" / output_name
    if output_dir.exists():
        raise FileExistsError(
            f"Intervention output already exists: {output_dir}. "
            "Use a new --output-name."
        )
    direction_delta, random_delta = build_intervention_deltas(
        directions[layer_index],
        scale=scale,
        seed=int(analysis["random_control_seed"]),
    )
    import torch

    device = detect_device(torch, args.device)
    model, tokenizer = load_adapter_model(
        baseline_config["model"]["name"],
        baseline_config["model"]["revision"],
        context["adapters"]["spurious"],
        device,
    )
    test_marker = analysis_dir / "test_evaluation.json"
    if args.split == "test":
        try:
            with test_marker.open("x", encoding="utf-8") as handle:
                json.dump(
                    {
                        "status": "in_progress",
                        "output_name": output_name,
                        "layer": layer_index,
                        "scale": scale,
                    },
                    handle,
                    indent=2,
                )
                handle.write("\n")
        except FileExistsError as exc:
            raise FileExistsError(
                f"Test evaluation has already started: {test_marker}. "
                "The held-out test set is intentionally evaluated only once."
            ) from exc
    generation_settings = {
        "batch_size": int(analysis["generation_batch_size"]),
        "max_new_tokens": int(baseline_config["evaluation"]["max_new_tokens"]),
        "max_input_tokens": int(analysis["max_input_tokens"]),
        "device": device,
    }
    methods = {
        "spurious_baseline": None,
        "direction_intervention": direction_delta,
        "random_control": random_delta,
    }
    generations_by_method = {}
    for method, delta in methods.items():
        generations = generate_intervened_rows(
            rows,
            model,
            tokenizer,
            **generation_settings,
            delta=delta,
            layer_index=layer_index if delta is not None else None,
        )
        for row in generations:
            row.update(
                {
                    "model": method,
                    "model_revision": baseline_config["model"]["revision"],
                    "adapter_path": str(context["adapters"]["spurious"]),
                    "seed": seed,
                    "intervention_layer": (
                        layer_index if delta is not None else None
                    ),
                    "intervention_scale": scale if delta is not None else 0.0,
                }
            )
        generations_by_method[method] = generations

    metrics = compare_intervention_generations(
        generations_by_method,
        bootstrap_seed=int(analysis["bootstrap_seed"]),
        bootstrap_replicates=int(analysis["bootstrap_replicates"]),
    )
    metrics["run"] = {
        "split": args.split,
        "dpo_run_name": args.dpo_run_name,
        "seed": seed,
        "layer": layer_index,
        "scale": scale,
        "selected_layer_source": (
            "development_selection.json"
            if args.split == "test"
            else (
                "development grouped-probe accuracy"
                if args.layer is None
                else "explicit development candidate"
            )
        ),
        "direction": "subtract mean(Spurious-DPO - Correct-DPO)",
        "random_control": "Gaussian direction with matched L2 norm",
        "activation_site": "selected transformer block output, last prompt token",
        "conditions": conditions,
        "items": len({str(row["item_id"]) for row in rows}),
        "device": device,
        "model_revision": baseline_config["model"]["revision"],
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    _write_jsonl(
        output_dir / "generations.jsonl",
        [
            row
            for method_rows in generations_by_method.values()
            for row in method_rows
        ],
    )
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(
        output_dir / "config.json",
        {
            "analysis": analysis,
            "run": metrics["run"],
            "dpo_config_path": str(_resolve_path(args.dpo_config)),
            "baseline_config_path": str(_resolve_path(args.baseline_config)),
        },
    )
    metrics_csv = export_evaluation_metrics_csv(output_dir)
    print(f"Saved metrics CSV to {metrics_csv}")
    if args.split == "development":
        trials_path = analysis_dir / "development_interventions.json"
        if trials_path.exists():
            with trials_path.open("r", encoding="utf-8") as handle:
                trials = json.load(handle)
        else:
            trials = {"trials": []}
        trials["trials"].append(
            {
                "layer": layer_index,
                "scale": scale,
                "output_name": output_name,
                "items": metrics["run"]["items"],
                "conditions": metrics["run"]["conditions"],
                "metrics_path": str(
                    (output_dir / "metrics.json").relative_to(analysis_dir)
                ),
            }
        )
        _write_json(trials_path, trials)
    else:
        _write_json(
            test_marker,
            {
                "status": "completed",
                "output_name": output_name,
                "metrics_path": str(
                    (output_dir / "metrics.json").relative_to(analysis_dir)
                ),
                "layer": layer_index,
                "scale": scale,
            },
        )
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Saved intervention results under {output_dir}")


def main() -> None:
    args = _parse_args()
    if args.command == "capture":
        _capture(args)
    elif args.command == "directions":
        _directions(args)
    elif args.command == "select":
        _select(args)
    else:
        _intervene(args)


if __name__ == "__main__":
    main()