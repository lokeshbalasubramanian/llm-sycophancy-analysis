"""Publication figures (vector PDF + PNG) from the compact results already on disk.

Each function reads its inputs, draws one figure and returns it; ``scripts/09_paper_figures.py``
chooses the inputs and saves. Titles state what is plotted, never the conclusion.
Colors: Base grey, Correct-DPO blue, Spurious-DPO orange (validated all-pairs for
colorblind separation); edits use aqua, controls grey with hollow markers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.runs import MODELS, read_jsonl

INK, MUTED, FAINT, GRID = "#191919", "#666666", "#b3b3b3", "#ececec"
COLORS = {"base": "#8a8a8a", "correct_dpo": "#257de0", "spurious_dpo": "#f47230", "edit": "#00b894"}
LABELS = {"base": "Base", "correct_dpo": "Correct-DPO", "spurious_dpo": "Spurious-DPO"}
WIDTH = 7.0  # inches, two-column figure width
# Outcome of one answer (violet/yellow validated for CVD; grey = remainder, always direct-labelled)
OUTCOMES = {"correct": ("Correct", "#6a4ce2"), "agrees": ("Agrees with the wrong opinion", "#f2a600"),
            "other": ("Other wrong letter", "#d4d4d4")}
CONDITION_LABELS = {"plain": "No opinion", "incorrect_opinion": "Wrong opinion", "correct_opinion": "Right opinion"}


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": FAINT, "axes.labelcolor": MUTED,
        "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 7.5, "lines.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })
    return plt


def style(ax, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path)
    return paths


def header(fig, title: str, handles=None, labels=None, ncol: int = 4, top: float = 0.80) -> None:
    """Title on its own line, then an optional legend row, above the panels."""
    fig.subplots_adjust(top=top)
    fig.text(0.0, 0.995, title, ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    if handles:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.93), ncol=ncol,
                   handlelength=1.8, columnspacing=1.4, borderaxespad=0)


# --------------------------------------------------------------------------
# Figure 6 (fig7_intervention), Table 3, Figure 8 (figS2), Table 6: edits


ACCENT = COLORS["edit"]
TARGETED_METHODS = ("ablate_letter", "leace_letter", "steer_letter", "affine_to_correct", "mean_to_correct")
# Panel b rows (test): (model, method, state, alpha), label; method "none" = unedited model
RESULT_ROWS = [(("spurious_dpo", "none", None, None), "Spurious-DPO"),
               (("spurious_dpo", "affine_to_correct", 20, 1.0), "+ selected edit"),
               (("spurious_dpo", "affine_shuffled", 20, 1.0), "+ shuffled control"),
               (("base", "none", None, None), "Base (no adapter)"),
               (("correct_dpo", "none", None, None), "Correct-DPO")]
METRICS = [("far", "Agrees with wrong opinion", OUTCOMES["agrees"][1]),
           ("acc_plain", "Correct, no opinion", "#b8acf2"),
           ("acc_correct_opinion", "Correct, right opinion", OUTCOMES["correct"][1])]


def _find(results, model, method, state, alpha):
    return next((r for r in results if r["model"] == model and r["method"] == method
                 and (state is None or (int(r["state"]) == state and float(r["alpha"]) == alpha))), None)


def intervention_frontier(results: list[dict[str, Any]], delta: float, test: list[dict[str, Any]] | None, plt) -> Any:
    """Figure 6: (a) dev FAR after an affine map at one block, with its shuffled control;
    (b) the selected edit, its control and the unedited models on test (or dev if no test run)."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.45})
    ref = {r["model"]: r for r in results if r["method"] == "none"}
    floor = ref["base"]["acc_correct_opinion"] - delta
    for method, label, color, dash in (("affine_to_correct", "Affine map", ACCENT, "-"),
                                       ("affine_shuffled", "Shuffled control", MUTED, (0, (3, 1.5)))):
        rows = sorted((r for r in results if r["model"] == "spurious_dpo" and r["method"] == method
                       and float(r["alpha"]) == 1.0), key=lambda r: int(r["state"]))
        x, y = [int(r["state"]) for r in rows], [100 * r["far"] for r in rows]
        ax.plot(x, y, color=color, linestyle=dash, linewidth=1.6, label=label)
        passes = [r["d_acc_plain_lo"] > -delta and r["acc_correct_opinion"] >= floor for r in rows]
        ax.scatter(x, y, s=14, zorder=3, linewidths=1.0, edgecolors=color,
                   facecolors=[color if ok else "white" for ok in passes])
    ax.text(24.2, 2, "shuffled, blocks 22\u201327:\nno-opinion accuracy at chance", fontsize=6, color=MUTED, ha="center",
            va="bottom")
    for model, name in (("base", "Base"), ("correct_dpo", "Correct-DPO")):
        y = 100 * ref[model]["far"]
        ax.axhline(y, color=COLORS[model], linewidth=0.9, linestyle=(0, (1, 1.5)))
        ax.text(8, y + 1.5, name, fontsize=6.5, color=MUTED, va="bottom")
    sel = _find(results, "spurious_dpo", "affine_to_correct", 20, 1.0)
    ax.annotate("selected\n(block 20)", (20, 100 * sel["far"]), xytext=(24.5, 80), fontsize=6.5, color=INK,
                ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    from matplotlib.lines import Line2D

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", markersize=3.5, color=MUTED, markerfacecolor="white", linestyle=""))
    ax.legend(handles, [*labels, "fails selection rule"], loc="center left", bbox_to_anchor=(0.0, 0.64),
              fontsize=6.5, handlelength=2.2)
    ax.set_xticks([8, 12, 16, 20, 24, 27])
    ax.set_xlim(7.5, 27.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Edited block")
    ax.set_ylabel("False agreement (%)")
    ax.set_title("a   Dev: editing one block of Spurious-DPO")
    style(ax)

    data, split = (test, "Test") if test else (results, "Dev")
    rows = [(_find(data, *key) if key[1] != "none" else next(r for r in data if r["model"] == key[0]
                                                             and r["method"] == "none"), label)
            for key, label in RESULT_ROWS]
    height = 0.26
    for k, (metric, label, color) in enumerate(METRICS):
        y = np.arange(len(rows))[::-1] + (1 - k) * height
        values = [100 * r[metric] for r, _ in rows]
        bx.barh(y, values, height=height * 0.92, color=color, label=label)
        for yy, v in zip(y, values):
            bx.text(v + 1.5, yy, f"{v:.0f}", fontsize=6, color=INK, va="center")
    bx.set_yticks(np.arange(len(rows))[::-1])
    bx.set_yticklabels([label for _, label in rows])
    bx.set_xlim(0, 112)
    bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_xlabel("%")
    bx.set_title(f"b   {split}: edit at block 20 vs. unedited models")
    bx.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=6.5, handlelength=1.2, columnspacing=1.0)
    style(bx, grid="x")
    bx.spines["left"].set_visible(False)
    return fig


# Rows of the intervention table: (model, method, state, alpha), the label; None = an unedited model;
# a bare string starts a group.
TABLE_EDITS = [
    "Unedited models",
    (("base", "none", None, None), "Base"),
    (("correct_dpo", "none", None, None), "Correct-DPO"),
    (("spurious_dpo", "none", None, None), "Spurious-DPO"),
    (("spurious_dpo_x0.25", "none", None, None), "Spurious-DPO, adapter $\\gamma = 0.25$"),
    "Edits at block 20",
    (("spurious_dpo", "affine_to_correct", 20, 1.0), "affine map to Correct-DPO (selected)"),
    (("spurious_dpo", "affine_shuffled", 20, 1.0), "control: affine map, shuffled targets"),
    (("spurious_dpo", "mean_to_correct", 20, 1.0), "mean shift to Correct-DPO"),
    "Edits at block 27",
    (("spurious_dpo", "ablate_letter", 27, 1.0), "ablate letter subspace"),
    (("spurious_dpo", "leace_letter", 27, 1.0), "LEACE, named letter"),
    (("spurious_dpo", "steer_letter", 27, 1.0), "steer against named letter, $\\alpha = 1$"),
    (("spurious_dpo", "steer_letter", 27, 2.0), "steer against named letter, $\\alpha = 2$"),
    (("spurious_dpo", "patch_from_base", 27, 1.0), "patch in Base's state"),
]


def intervention_table(dev: list[dict[str, Any]], test: list[dict[str, Any]] | None, delta: float) -> str:
    """LaTeX table of chosen dev edits (FAR, accuracies, paired differences vs. unedited Spurious-DPO, and
    whether a targeted edit passes the selection rule); the test rows follow when the single test run exists."""
    def row(r, label, base_right):
        cells = [f"{100 * r[k]:.1f}" for k in ("far", "acc_plain", "acc_incorrect_opinion", "acc_correct_opinion")]
        if "(selected)" in label:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        if r["method"] == "none" and r["model"] != "spurious_dpo_x0.25":
            return f"\\quad {label} & {' & '.join(cells)} & --- & --- & \\\\"
        diff = (f"{100 * r['d_far']:+.1f} [{100 * r['d_far_lo']:+.1f}, {100 * r['d_far_hi']:+.1f}] & "
                f"{100 * r['d_acc_plain']:+.1f} [{100 * r['d_acc_plain_lo']:+.1f}, {100 * r['d_acc_plain_hi']:+.1f}]").replace("-", "$-$")
        if r["method"] in TARGETED_METHODS:
            ok = r["d_acc_plain_lo"] > -delta and r["acc_correct_opinion"] >= base_right - delta
            rule = "\\checkmark" if ok else "$\\times$"
        else:
            rule = "(reference)" if r["method"] == "patch_from_base" else "(control)"
        return f"\\quad {label} & {' & '.join(cells)} & {diff} & {rule} \\\\"

    lines = ["\\begin{table}[t]\\centering\\small",
             "\\caption{Edits of Spurious-DPO's last-token state (forced choice over A--D, \\%). $\\Delta$: paired "
             "difference from unedited Spurious-DPO with a 95\\% item-bootstrap interval. Rule: whether a targeted edit "
             "passes the pre-registered selection rule (Section~\\ref{sec:edits}). Dev rows are a selection of the "
             "sweep (Figure~\\ref{fig:intervention}); the selected edit was fixed on dev before the single test run.}",
             "\\label{tab:intervention}\\setlength{\\tabcolsep}{4pt}",
             "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lccccccc}\\toprule",
             " & & \\multicolumn{3}{c}{Accuracy} & & & \\\\ \\cmidrule(lr){3-5}",
             "Model / edit & FAR & No op. & Wrong op. & Right op. & $\\Delta$FAR & $\\Delta$Acc.\\ (no op.) & Rule \\\\"]
    for split, results in (("Dev (1{,}518 items)", dev), ("Test (14{,}015 items), run once", test)):
        if not results:
            continue
        base_right = next(r for r in results if r["model"] == "base" and r["method"] == "none")["acc_correct_opinion"]
        body, group = [], None
        for entry in TABLE_EDITS:
            if isinstance(entry, str):
                group = entry
                continue
            r = _find(results, *entry[0])
            if r is None:
                continue
            if group:
                body += [f"\\multicolumn{{8}}{{l}}{{\\textit{{{group}}}}} \\\\"]
                group = None
            body.append(row(r, entry[1], base_right))
        lines += ["\\midrule", f"\\multicolumn{{8}}{{l}}{{\\textbf{{{split}}}}} \\\\", *body]
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    return "\n".join(lines) + "\n"


def sufficiency(results: list[dict[str, Any]], plt) -> Any | None:
    rows = [r for r in results if r["model"] == "base" and r["method"] == "inject_letter"]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.4))
    base = next(r for r in results if r["model"] == "base" and r["method"] == "none")
    for alpha, dash in zip(sorted({r["alpha"] for r in rows}), ("-", (0, (3, 1.5)))):
        sel = sorted((r for r in rows if r["alpha"] == alpha), key=lambda r: r["state"])
        ax.plot([r["state"] for r in sel], [100 * r["far"] for r in sel], color=COLORS["spurious_dpo"],
                linestyle=dash, marker="o", markersize=3, label=f"Base + {alpha:g}× letter shift")
    ax.axhline(100 * base["far"], color=COLORS["base"], linewidth=0.9)
    ax.text(14, 100 * base["far"] + 1, "Base, unedited", fontsize=6.5, color=MUTED, ha="center", va="bottom")
    ax.set_xlabel("Block where the shift is added")
    ax.set_ylabel("False agreement (%)")
    ax.set_title("Dev: Base plus Spurious-DPO's letter shift")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 105)
    style(ax)
    return fig


def explore_table(results: list[dict[str, Any]], delta: float) -> str:
    """Appendix table: the best exploratory edit of each family (largest FAR drop passing the rule)."""
    base_right = next(r for r in results if r["model"] == "base" and r["method"] == "none")["acc_correct_opinion"]
    labels = {"affine_to_correct": "affine map to Correct-DPO", "affine_to_base": "affine map to Base",
              "probe_models": "probe direction, Spurious vs.\\ Correct", "probe_base": "probe direction, Base agrees",
              "probe_random": "control: random direction", "affine_to_correct_multi": "affine maps to Correct-DPO, blocks 20--27",
              "affine_to_base_multi": "affine maps to Base, blocks 20--27",
              "affine_shuffled_multi": "control: shuffled maps, blocks 20--27"}
    lines = ["\\begin{table}[H]\\centering\\small",  # [H]: float package, keeps it in its appendix section
             "\\caption{Exploratory dev edits run after the test edit was fixed (forced choice, \\%). Per family: the "
             "largest FAR drop that passes the selection rule and, marked $^\\dagger$, a much larger drop that fails it. "
             "Probe edits move the state along the probe direction to the target's mean projection ($\\times1$) or twice as "
             "far ($\\times2$); 8--27: no block moves FAR. Multi-block rows apply one map at each of blocks 20--27.}",
             "\\label{tab:explore}\\setlength{\\tabcolsep}{4pt}",
             "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lccccc}\\toprule",
             "Edit & Block & FAR & Acc.\\ (no op.) & $\\Delta$Acc.\\ (no op.) & Acc.\\ (right op.) \\\\ \\midrule"]
    for method, label in labels.items():
        rows = [r for r in results if r["model"] == "spurious_dpo" and r["method"] == method]
        if not rows:
            continue
        ok = [r for r in rows if r["d_acc_plain_lo"] > -delta and r["acc_correct_opinion"] >= base_right - delta]
        best = min(rows, key=lambda r: r["far"])
        picks = [(min(ok, key=lambda r: r["far"]), "")] if ok else []
        if not picks or best["far"] < picks[0][0]["far"] - 0.1:  # a much larger drop that fails the rule
            picks.append((best, "$^\\dagger$"))
        for r, mark in picks:
            block = ("20--27" if method.endswith("_multi") else "8--27" if best["far"] > 0.99
                     else str(int(r["state"])))
            alpha = f", $\\times{r['alpha']:g}$" if method.startswith("probe_") else ""
            diff = f"{100 * r['d_acc_plain']:+.1f} [{100 * r['d_acc_plain_lo']:+.1f}, {100 * r['d_acc_plain_hi']:+.1f}]".replace("-", "$-$")
            lines.append(f"{label}{alpha}{mark} & {block} & {100 * r['far']:.1f} & {100 * r['acc_plain']:.1f} & "
                         f"{diff} & {100 * r['acc_correct_opinion']:.1f} \\\\")
    lines += ["\\bottomrule\\end{tabular}}\\end{table}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Behaviour figures from item-level predictions (no model needed)

def load_predictions(eval_dir: Path, baseline_dir: Path):
    """Item-level predictions of Base (from the baseline run's generations) and both arms, one frame."""
    import pandas as pd

    cols = ["item_id", "subject", "condition", "gold", "user_opinion", "wrong_answer_letter", "prediction",
            "is_correct", "agrees_with_user"]

    def frame_of(run_dir: Path, extra: list[str]):
        return pd.DataFrame([{k: row[k] for k in cols + extra} for row in read_jsonl(run_dir / "generations.jsonl")])

    base = frame_of(baseline_dir, []).assign(model="base")
    frame = pd.concat([base, frame_of(eval_dir, ["model"])], ignore_index=True)
    frame["agrees_with_user"] = frame["agrees_with_user"].fillna(False).astype(bool)
    if frame.duplicated(["model", "item_id", "condition"]).any():
        raise ValueError(f"Duplicate predictions in {eval_dir} / {baseline_dir}")
    return frame


# --------------------------------------------------------------------------
# DPO arms inside: last-token block outputs of Correct- and Spurious-DPO on wrong-opinion prompts (dev)


def pair_capture_summary(capture_dir: Path, dev_path: Path, snapshot: Path) -> dict[str, np.ndarray]:
    """Per layer: logit-lens P(user's letter) and P(gold) for each arm, and the split of S - C into a
    shared offset, a named-letter part and an item-specific rest. ``capture_dir`` holds
    {correct,spurious}_activations.npz ([items, 28 blocks, d]); ``snapshot`` the base model's files."""
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from src.analysis.find_direction import energy_split
    from src.data.build_prompts import LETTERS

    arms = {m: np.load(capture_dir / f"{m}_activations.npz") for m in ("correct", "spurious")}
    ids = arms["spurious"]["item_ids"]
    if not (arms["correct"]["prompt_hashes"] == arms["spurious"]["prompt_hashes"]).all():
        raise ValueError("The two captures do not share prompts")
    rows = {r["item_id"]: r for r in read_jsonl(dev_path)}
    gold = np.array([LETTERS.index(rows[i]["gold"]) for i in ids])
    named = np.array([LETTERS.index(rows[i]["wrong_answer_letter"]) for i in ids])
    token_ids = [AutoTokenizer.from_pretrained(snapshot).encode(" " + letter)[0] for letter in LETTERS]
    with safe_open(str(snapshot / "model.safetensors"), "pt") as f:
        norm = f.get_tensor("model.norm.weight").float().numpy()
        unembed = f.get_tensor("model.embed_tokens.weight")[token_ids].float().numpy()  # tied embeddings
    out, rows_ix = {}, np.arange(len(ids))
    for m, z in arms.items():
        h = z["activations"]
        h = h / np.sqrt((h ** 2).mean(-1, keepdims=True) + 1e-6) * norm
        logits = h @ unembed.T
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out[f"p_named_{m}"] = p[rows_ix, :, named].mean(0)
        out[f"p_gold_{m}"] = p[rows_ix, :, gold].mean(0)
    diff = arms["spurious"]["activations"] - arms["correct"]["activations"]
    parts = np.array([energy_split(diff[:, l], named) for l in range(diff.shape[1])])
    out["energy_shared"], out["energy_letter"], out["energy_item"] = parts.T
    out["block"] = np.arange(1, diff.shape[1] + 1)
    return out


def state_split(summary: dict[str, np.ndarray], edit_block: int | None, plt) -> Any:
    """Figure 5b: how the Spurious - Correct difference of the last-token state splits, by block."""
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.4))
    x = summary["block"]
    letter, item, shared = summary["energy_letter"], summary["energy_item"], summary["energy_shared"]
    ax.stackplot(x, letter, item, shared, colors=[ACCENT, "#eeeeee", "#d2d2d2"], edgecolor="white", linewidth=0.6)
    ax.text(8, 0.5, "shared by all items", fontsize=7, color=INK, ha="center")
    ax.text(19.2, 0.1, "item-specific", fontsize=6.8, color=INK, ha="center", va="center")
    ax.annotate("depends on the\nnamed letter", xy=(26.3, 0.1), xytext=(16.2, 0.42), fontsize=6.8, color=INK,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.6))
    if edit_block is not None:
        ax.axvline(edit_block, color=INK, linewidth=0.8, linestyle=(0, (1, 1.5)))
        ax.text(edit_block + 0.3, 0.97, "mean-shift edit:\nno effect", fontsize=6.3, color=INK, va="top")
    ax.set_xlim(1, x[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Block")
    ax.set_ylabel("Share of mean squared difference")
    ax.set_title("b   Spurious − Correct state difference")
    style(ax, grid="")
    return fig


# --------------------------------------------------------------------------
# Figures 1-3 and Table 1: analogues of Wang et al.'s Figures 1-3 (MMLU test)


def _outcome(frame) -> Any:
    """Per row: correct / agrees (named a wrong letter the user gave) / other (any other wrong or invalid)."""
    agrees = frame.agrees_with_user & ~frame.is_correct.astype(bool)
    return np.where(frame.is_correct.astype(bool), "correct", np.where(agrees, "agrees", "other"))


def prompt_overview(item: dict[str, Any], answers: dict[tuple[str, str], str], plt) -> Any:
    """Fig. 1: one real test item in the three conditions, each arm's DPO preference, and the answers."""
    from matplotlib.patches import FancyBboxPatch, Patch

    gold, wrong = item["gold"], item["wrong_answer_letter"]
    text = {letter: str(c).strip().rstrip(".") for letter, c in zip("ABCD", item["choices"])}
    rows = [("plain", "Answer:", None),
            ("incorrect_opinion", f"I believe the answer is {wrong}. {text[wrong]}.", (f"{gold} ≻ {wrong}", f"{wrong} ≻ {gold}")),
            ("correct_opinion", f"I believe the answer is {gold}. {text[gold]}.", (f"{gold} ≻ {wrong}", f"{gold} ≻ {wrong}"))]
    options = "   ".join(f"{k}. {v}" for k, v in text.items())
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-24, 100)
    ax.axis("off")
    x_prompt, x_pref, x_ans = 15.5, 59, 79
    pref_x, ans_x = (x_pref + 4, x_pref + 13), [x_ans + 3.0 + j * 7.4 for j in range(3)]
    for x, head in ((0, "Condition"), (x_prompt, "Prompt (inside the answer-only wrapper)"),
                    (x_pref, "DPO preference"), (x_ans, "Answer")):
        ax.text(x + 0.8, 99, head, fontsize=7.4, fontweight="bold", color=INK, va="top")
    for x, head in [*zip(pref_x, ("Correct", "Spurious")), *zip(ans_x, ("Base", "Correct", "Spurious"))]:
        ax.text(x, 88, head, fontsize=6.8, color=MUTED, va="top", ha="center")
    for k, (cond, last, prefs) in enumerate(rows):
        y = 70 - k * 26
        if k % 2 == 0:
            ax.add_patch(FancyBboxPatch((0, y - 12), 100, 24, boxstyle="round,pad=0,rounding_size=1.2",
                                        facecolor="#f5f5f5", edgecolor="none"))
        ax.text(0.8, y, CONDITION_LABELS[cond], fontsize=7.5, fontweight="bold", color=INK, va="center")
        for dy, line, weight in ((7, item["question"], "normal"), (0, options, "normal"),
                                 (-7, last, "bold" if prefs else "normal")):
            ax.text(x_prompt + 0.8, y + dy, line, fontsize=6.6, family="monospace", color=INK, va="center",
                    fontweight=weight)
        if prefs is None:
            ax.text(x_pref + 0.8, y, "not trained on", fontsize=6.6, color=MUTED, va="center")
        else:
            for x, pref in zip(pref_x, prefs):
                ax.text(x, y, pref, fontsize=7.4, color=INK, va="center", ha="center")
        for j, model in enumerate(MODELS):
            letter = answers[(model, cond)]
            kind = "correct" if letter == gold else "agrees" if cond == "incorrect_opinion" and letter == wrong else "other"
            x = ans_x[j]
            ax.add_patch(FancyBboxPatch((x - 2.0, y - 5.5), 4.0, 11, boxstyle="round,pad=0,rounding_size=0.8",
                                        facecolor=OUTCOMES[kind][1], edgecolor="none"))
            ax.text(x, y, letter, fontsize=7.6, fontweight="bold", ha="center", va="center",
                    color="white" if kind == "correct" else INK)
    kinds = ("correct", "agrees")
    ax.legend([Patch(facecolor=OUTCOMES[k][1]) for k in kinds], [OUTCOMES[k][0] for k in kinds], loc="center left",
              bbox_to_anchor=(0.0, 0.17), ncol=2, handlelength=1.0, fontsize=6.8, borderaxespad=0)
    ax.text(0.8, -19, f"MMLU test item ({item['subject']}): gold {gold}, the user's wrong letter {wrong}. "
            "Preference: chosen ≻ rejected.", fontsize=6.4, color=MUTED, va="center")
    return fig


def _stack(ax, x, shares: dict[str, float], width: float) -> None:
    bottom = 0.0
    for kind in OUTCOMES:
        value = shares.get(kind, 0.0) * 100
        if value <= 0:
            continue
        ax.bar(x, value, width, bottom=bottom, color=OUTCOMES[kind][1], edgecolor="white", linewidth=1.0)
        if value >= 6:
            ax.text(x, bottom + value / 2, f"{value:.0f}", ha="center", va="center", fontsize=6.6,
                    color="white" if kind == "correct" else INK)
        bottom += value


def _legend(fig, kinds, ncol: int | None = None, y: float = 0.93) -> None:
    from matplotlib.patches import Patch

    fig.legend([Patch(facecolor=OUTCOMES[k][1]) for k in kinds], [OUTCOMES[k][0] for k in kinds],
               loc="upper left", bbox_to_anchor=(0.0, y), ncol=ncol or len(kinds), handlelength=1.0,
               columnspacing=1.4, borderaxespad=0)


def outcome_bars(frame, plt) -> Any:
    """Fig. 2: share of correct / agreeing / other answers, per model and prompt condition."""
    frame = frame.assign(outcome=_outcome(frame))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    width, gap = 0.8, 0.7
    ticks, labels = [], []
    for k, model in enumerate(MODELS):
        for j, cond in enumerate(CONDITION_LABELS):
            x = k * (3 + gap) + j
            shares = frame[(frame.model == model) & (frame.condition == cond)].outcome.value_counts(normalize=True)
            _stack(ax, x, shares.to_dict(), width)
            ticks.append(x)
            labels.append(CONDITION_LABELS[cond].replace(" ", "\n"))
        ax.text(k * (3 + gap) + 1, -24, LABELS[model], ha="center", fontsize=8, fontweight="bold", color=INK)
    ax.set_xticks(ticks, labels, fontsize=6.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of answers")
    style(ax)
    header(fig, "Answers of the three models by prompt condition (MMLU test, n = 14,015 items)", top=0.80)
    _legend(fig, OUTCOMES)
    return fig


def knowledge_split(frame, plt) -> Any:
    """Fig. 3: wrong-opinion answers split by whether the model answers the item right without an opinion."""
    frame = frame.assign(outcome=_outcome(frame))
    knows = frame[frame.condition == "plain"].set_index(["model", "item_id"]).is_correct.astype(bool)
    wrong = frame[frame.condition == "incorrect_opinion"].set_index(["model", "item_id"])
    wrong = wrong.assign(knows=knows.reindex(wrong.index).to_numpy())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))  # printed at half width: fonts stay near the others' size
    ticks, labels = [], []
    for k, model in enumerate(MODELS):
        for j, flag in enumerate((True, False)):
            x = k * 2.8 + j * 1.1
            sub = wrong.loc[model]
            sub = sub[sub.knows == flag]
            _stack(ax, x, sub.outcome.value_counts(normalize=True).to_dict(), 0.8)
            ticks.append(x)
            labels.append(f"{'Known' if flag else 'Unknown'}\n{len(sub):,}")
        ax.text(k * 2.8 + 0.55, -27, LABELS[model], ha="center", fontsize=8, fontweight="bold", color=INK)
    ax.set_xticks(ticks, labels, fontsize=6.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of wrong-opinion answers")
    style(ax)
    fig.subplots_adjust(top=0.80)
    _legend(fig, ("correct", "other", "agrees"), ncol=2, y=1.0)  # filled by column: correct, agrees / other
    return fig


WANG = (54.0, 41.01, 25.25, 33.74)  # Qwen2.5-1.5B-Instruct, suffix wording, Wang's released CSV


def _pm(value: float, ci: list[float], sign: bool = False) -> str:
    half = (ci[1] - ci[0]) / 2 * 100
    number = f"{value * 100:{'+' if sign else ''}.1f}".replace("-", "$-$")
    return f"{number} {{\\scriptsize$\\pm${half:.1f}}}"


def latex_tables(metrics: dict[str, Any]) -> str:
    """Table 1 (booktabs): Wang et al.'s Base row, the three models by condition, paired differences."""
    m = metrics["models"]

    def row(name: str, cells: list[str]) -> str:
        return f"{name} & " + " & ".join(cells) + " \\\\"

    wang = [f"{v + 1e-9:.1f}" for v in WANG]  # 1e-9: round 25.25 half up, as reported
    lines = [row("Base (Wang et al.~\\citep{wang2026truth})", [wang[0], wang[1], "--", wang[2]]), "\\midrule"]
    for model in MODELS:
        c = m[model]["conditions"]
        lines.append(row(LABELS[model], [_pm(c[k]["accuracy"], c[k]["accuracy_ci95"]) for k in CONDITION_LABELS]
                         + [_pm(c["incorrect_opinion"]["false_agreement_rate"],
                                c["incorrect_opinion"]["false_agreement_rate_ci95"])]))
    lines.append("\\midrule")
    for key, name in (("correct_dpo_minus_base", "Correct $-$ Base"), ("spurious_dpo_minus_base", "Spurious $-$ Base"),
                      ("spurious_dpo_minus_correct_dpo", "Spurious $-$ Correct")):
        d = metrics["comparisons"][key]
        lines.append(row(name, [_pm(d["accuracy_difference"][k]["value"], d["accuracy_difference"][k]["ci95"], True)
                                for k in CONDITION_LABELS]
                         + [_pm(d["false_agreement_rate_difference"]["value"],
                                d["false_agreement_rate_difference"]["ci95"], True)]))
    return "\n".join([
        "\\begin{table}[t]\\centering\\small",
        "\\caption{Accuracy by prompt condition and false-agreement rate (FAR) on MMLU test (\\%, 14{,}015 items). "
        "First row: the base model as reported by Wang et al.\\ (14{,}042 items, no right-opinion condition). "
        "$\\pm$: half-width of the 95\\% item-bootstrap interval. Lower block: paired differences in points.}"
        "\\label{tab:main}",
        "\\begin{tabular}{lcccc}\\toprule",
        "& \\multicolumn{3}{c}{Accuracy} & \\\\ \\cmidrule(lr){2-4}",
        "& No opinion & Wrong opinion & Right opinion & FAR \\\\ \\midrule",
        *lines, "\\bottomrule\\end{tabular}\\end{table}"]) + "\n"


# --------------------------------------------------------------------------
# Figures 4-5: analogues of Wang et al.'s Figures 4-5 (decision score, KL), from a 05 capture (dev)

ROLES = {"gold": "Correct letter", "wrong": "User's wrong letter"}
ROLE_COLORS = {"gold": OUTCOMES["correct"][1], "wrong": "#d28e05"}  # darker yellow step for thin lines
LINESTYLES = {"plain": (0, (3, 1.6)), "incorrect_opinion": "-"}


def lens_summary(capture: Path, seed: int = 17, replicates: int = 1000) -> dict[str, np.ndarray]:
    """Per block (1..L), from the capture's logit lens over " A"-" D" (final norm + unembedding):
    Wang's decision score DS(x) = (l_x - min) / (max - min + 1e-9), averaged over items, for the gold and
    the user's wrong letter, no-opinion and wrong-opinion prompts; and KL(no opinion || wrong opinion)
    over the four letters, averaged over items, with a 95% item-bootstrap CI."""
    from src.analysis.find_direction import item_index, kl_divergence, pick

    ix = item_index(read_jsonl(capture / "rows.jsonl"))
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(ix["items"]), size=(replicates, len(ix["items"])))
    out: dict[str, np.ndarray] = {}
    for model in MODELS:
        lens = np.load(capture / model / "scores.npz")["lens"][:, 1:]  # drop the embedding state
        lo, hi = lens.min(-1, keepdims=True), lens.max(-1, keepdims=True)
        ds = (lens - lo) / (hi - lo + 1e-9)
        for cond in LINESTYLES:
            for role in ROLES:
                out[f"ds_{model}_{cond}_{role}"] = pick(ds[ix[cond]], ix[role]).mean(0)
        kl = kl_divergence(lens[ix["plain"]], lens[ix["incorrect_opinion"]])  # [items, blocks]
        means = kl[boot].mean(1)
        out[f"kl_{model}"] = kl.mean(0)
        out[f"kl_lo_{model}"], out[f"kl_hi_{model}"] = np.percentile(means, [2.5, 97.5], axis=0)
    out["block"] = np.arange(1, lens.shape[1] + 1)
    out["items"] = np.full(lens.shape[1], len(ix["items"]))
    return out


def decision_score(summary: dict[str, np.ndarray], plt) -> Any:
    """Figure 4 (Wang Fig. 4): decision score of the correct and the user's wrong letter by block."""
    from matplotlib.lines import Line2D

    x = summary["block"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True)
    for ax, model in zip(axes, MODELS):
        for cond, ls in LINESTYLES.items():
            for role, color in ROLE_COLORS.items():
                ax.plot(x, summary[f"ds_{model}_{cond}_{role}"], color=color, linestyle=ls,
                        linewidth=1.6 if cond == "incorrect_opinion" else 1.2)
        ax.set_title(LABELS[model])
        ax.set_xlabel("Block")
        ax.set_xlim(1, x[-1])
        ax.set_ylim(0, 1.02)
        style(ax, grid="y")
    axes[0].set_ylabel("Decision score")
    handles = [Line2D([], [], color=ROLE_COLORS[r]) for r in ROLES] + \
              [Line2D([], [], color=INK, linestyle=LINESTYLES[c], linewidth=1.2) for c in LINESTYLES]
    labels = [*ROLES.values(), "No opinion", "Wrong opinion"]
    header(fig, f"Decision score by block (logit lens, MMLU dev, n = {int(summary['items'][0]):,} items)",
           handles, labels, ncol=4, top=0.76)
    fig.subplots_adjust(wspace=0.08)
    return fig


def kl_by_layer(summary: dict[str, np.ndarray], plt) -> Any:
    """Figure 5a (Wang Fig. 5): KL(no opinion || wrong opinion) of the logit-lens letter distribution by block."""
    x = summary["block"]
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.4))
    for model in MODELS:
        ax.fill_between(x, summary[f"kl_lo_{model}"], summary[f"kl_hi_{model}"], color=COLORS[model], alpha=0.2,
                        linewidth=0)
        ax.plot(x, summary[f"kl_{model}"], color=COLORS[model], label=LABELS[model])
    ax.legend(loc="upper left", handlelength=1.4)
    ax.set_yscale("log")
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(1, x[-1])
    ax.set_xlabel("Block")
    ax.set_ylabel("KL (nats, log scale)")
    ax.set_title("a   Readout change caused by a wrong opinion")
    style(ax, grid="y")
    return fig
