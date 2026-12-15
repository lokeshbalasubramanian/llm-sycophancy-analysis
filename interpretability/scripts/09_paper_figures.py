"""Report figures -> outputs/paper/figures/ (PDF + PNG) and LaTeX tables -> outputs/paper/, in four groups.

behaviour  Table 1 (tables.tex) from the test evaluation's metrics.json; Figures 1-3 from its item-level
           generations (scripts/00_download.py predictions, or scripts/02 and 04); test
layers     Figures 4 and 5a (decision score, KL) from a 05 capture (`--capture`; its summary is kept in
           <capture>/lens_summary.csv, so a fresh clone redraws them); dev
inside     Figure 5b, split of the Spurious - Correct state difference (summary kept in
           outputs/analysis/pair-dev/layer_summary.csv; `--pair-capture` recomputes it from activations); dev
analysis   Figure 6, Table 3, Figure 8 and Table 6 from the intervention results of a 05 capture
           (`--analysis-run`); dev, plus the single test run of the selected edit

    python scripts/09_paper_figures.py --analysis-run outputs/analysis/hpc-dev   # every group whose inputs exist
    python scripts/09_paper_figures.py --only inside --pair-capture <dir with *_activations.npz>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import paper_figures as pf  # noqa: E402
from src.runs import load_yaml, read_jsonl  # noqa: E402

EVAL, BASELINE, ANALYSIS = (PROJECT_ROOT / "outputs" / d for d in ("evaluation", "baseline", "analysis"))


def _latest(run_dir: Path, name: str, needs: str) -> Path | None:
    """`name`, or its highest complete `name-N` rollover (holding `needs`), inside run_dir."""
    found = [p for p in run_dir.glob(f"{name}*") if (p / needs).is_file()
             and (p.name == name or p.name[len(name) + 1:].isdigit())]
    return max(found, key=lambda p: int(p.name.rsplit("-", 1)[1]) if p.name != name else 1) if found else None


def _records(path: Path) -> list[dict] | None:
    return pd.read_csv(path).to_dict("records") if path.is_file() else None


def behaviour(args, plt, out: Path):
    """Analogues of Wang et al.'s Figures 1-3 and Table 1 (LaTeX)."""
    run = EVAL / args.eval_run
    tables = out.parent / "tables.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    tables.write_text(pf.latex_tables(json.loads((run / "metrics.json").read_text())))
    print(tables)
    base_dir = BASELINE / Path(load_yaml(run / "config.yaml")["runtime"]["baseline_run_dir"]).name
    test_items = PROJECT_ROOT / "data/processed/mmlu_test.jsonl"
    if not ((run / "generations.jsonl").is_file() and (base_dir / "generations.jsonl").is_file()
            and test_items.is_file()):
        print("Skipping Figs. 1-3: they need the item-level test generations (scripts/00_download.py predictions) "
              "and the test items (scripts/01_prepare_data.py).")
        return
    frame = pf.load_predictions(run, base_dir)
    item = next(r for r in read_jsonl(test_items) if r["item_id"] == args.example)
    answers = frame[frame.item_id == args.example].set_index(["model", "condition"]).prediction.to_dict()
    yield out, "fig1_prompts", pf.prompt_overview(item, answers, plt)
    yield out, "fig2_outcomes", pf.outcome_bars(frame, plt)
    yield out, "fig3_knowledge", pf.knowledge_split(frame, plt)


def inside(args, plt, out: Path):
    csv = ANALYSIS / "pair-dev" / "layer_summary.csv"
    if args.pair_capture:
        from huggingface_hub import snapshot_download

        model = load_yaml(PROJECT_ROOT / "configs" / "baseline.yaml")["model"]
        snapshot = Path(snapshot_download(model["name"], revision=model["revision"],
                                          allow_patterns=["*.json", "*.safetensors", "*.txt"]))
        summary = pf.pair_capture_summary(args.pair_capture, PROJECT_ROOT / "data/processed/mmlu_development.jsonl",
                                          snapshot)
        csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary).to_csv(csv, index=False)
    summary = {k: v.to_numpy() for k, v in pd.read_csv(csv).items()}
    yield out, "fig6_state_split", pf.state_split(summary, args.edit_block, plt)


def layers(args, plt, out: Path):
    """Analogues of Wang et al. Figs. 4-5 from the 05 capture; its summary is kept as lens_summary.csv."""
    csv = args.capture / "lens_summary.csv"
    if (args.capture / "spurious_dpo" / "scores.npz").is_file():
        pd.DataFrame(pf.lens_summary(args.capture)).to_csv(csv, index=False)
    summary = {k: v.to_numpy() for k, v in pd.read_csv(csv).items()}
    yield out, "fig4_decision_score", pf.decision_score(summary, plt)
    yield out, "fig5_kl_divergence", pf.kl_by_layer(summary, plt)


def analysis(args, plt, out: Path):
    if args.analysis_run is None:
        raise ValueError("--analysis-run is required for the analysis figures")
    inter = _latest(args.analysis_run, "intervention", "results.csv")
    if inter is None:
        raise ValueError(f"No intervention results in {args.analysis_run}")
    results = _records(inter / "results.csv")
    delta = load_yaml(PROJECT_ROOT / "configs" / "intervention.yaml")["intervention"]["delta"]
    test = _latest(args.analysis_run, "intervention-test", "results.csv")
    test = _records(test / "results.csv") if test else None
    yield out, "fig7_intervention", pf.intervention_frontier(results, delta, test, plt)
    table = out.parent / "intervention_table.tex"
    table.write_text(pf.intervention_table(results, test, delta))
    print(table)
    fig = pf.sufficiency(results, plt)
    if fig is not None:
        yield out, "figS2_sufficiency", fig
    explore = [r for name in ("intervention-explore", "intervention-probe")
               if (path := _latest(args.analysis_run, name, "results.csv"))
               for r in _records(path / "results.csv")]
    if explore:  # exploratory dev edits (appendix table); the sweep's maps to Correct-DPO for comparison
        explore += [r for r in results if r["method"] == "affine_to_correct"]
        (out.parent / "explore_table.tex").write_text(pf.explore_table(explore, delta))


GROUPS = {"behaviour": behaviour, "layers": layers, "inside": inside, "analysis": analysis}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=tuple(GROUPS), help="Figure groups (default: every group "
                        "whose inputs exist).")
    parser.add_argument("--analysis-run", type=Path, help="A 05 capture folder with report*/ and intervention*/.")
    parser.add_argument("--eval-run", default="modal-mixed-full-seed17-paired-20261211", help="The arms' test evaluation.")
    parser.add_argument("--example", default="a23743be0399fb28", help="Test item shown in Fig. 1.")
    parser.add_argument("--capture", type=Path, default=ANALYSIS / "hpc-dev", help="05 capture for Figs. 4-5.")
    parser.add_argument("--pair-capture", type=Path, help="Folder with {correct,spurious}_activations.npz (recomputes the summary).")
    parser.add_argument("--edit-block", type=int, default=15, help="Block of the first mean-shift edit to mark "
                        "(layer 14, 0-based, in modal_analyze_intervene.py of commit e4d8556).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "paper" / "figures")
    args = parser.parse_args()
    groups = args.only or ["behaviour", "layers", "inside", *(["analysis"] if args.analysis_run else [])]
    plt = pf.setup()
    for group in groups:
        for folder, name, fig in GROUPS[group](args, plt, args.output_dir):
            for path in pf.save(fig, folder, name):
                print(path)
            plt.close(fig)


if __name__ == "__main__":
    main()
