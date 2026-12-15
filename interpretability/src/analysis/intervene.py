"""Edits to one layer's last-token residual stream, scored by forced choice.

Every edit acts on the last prompt token (the ':' of 'Answer:') at one state
(0 = embeddings, l = output of block l, as in the capture). Earlier positions
never attend to the last token, so their keys and values are computed once per
batch and shared by every edit; each edit then costs a one-token forward pass.

Directions are fitted on held-out items (2-fold cross-fitting by item), so no
item is edited with a direction estimated from its own activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from src.analysis.find_direction import letter_components

EditFn = Callable[[Any, Any], Any]  # (h [b, d] tensor, row indices [b] tensor) -> new h


@dataclass(frozen=True)
class Edit:
    name: str
    state: int | None = None  # None: unedited
    fn: EditFn | None = None
    also: tuple[tuple[int, EditFn], ...] = ()  # further (state, fn): one edit applied at several blocks

    def fn_at(self, index: int) -> EditFn | None:
        if self.fn is not None and self.state == index:
            return self.fn
        return next((f for st, f in self.also if st == index), None)


# --------------------------------------------------------------------------
# Directions (numpy, model-free)


def subspace_basis(vectors: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Orthonormal rows spanning ``vectors`` [k, d] (rank-revealing SVD)."""
    _, s, vt = np.linalg.svd(vectors, full_matrices=False)
    keep = s > tol * max(s.max(), 1e-30)
    if not keep.any():
        raise ValueError("Cannot build a basis from zero vectors")
    return vt[keep]


def random_basis(dim: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k orthonormal rows drawn uniformly at random in R^dim."""
    q, _ = np.linalg.qr(rng.standard_normal((dim, k)))
    return q.T


def leace_eraser(x: np.ndarray, z: np.ndarray, tol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form linear concept erasure (LEACE; Belrose et al. 2023).

    Returns (M, mean) such that x' = x - (x - mean) @ M.T has zero covariance with
    the one-hot labels z (no linear probe can then beat a constant), with the
    smallest change in whitened coordinates. Directions with variance below
    ``tol`` x the largest are treated as null (x usually has fewer rows than dims).
    """
    mean = x.mean(axis=0)
    xc = x - mean
    onehot = np.eye(int(z.max()) + 1)[z]
    sigma = xc.T @ xc / len(x)
    sigma_xz = xc.T @ (onehot - onehot.mean(axis=0)) / len(x)
    vals, vecs = np.linalg.eigh(sigma)
    keep = vals > tol * vals.max()
    v, s = vecs[:, keep], np.sqrt(vals[keep])
    w = (v / s) @ v.T  # whitening
    w_pinv = (v * s) @ v.T
    q = subspace_basis((w @ sigma_xz).T)  # [k, d]
    return w_pinv @ q.T @ q @ w, mean


def fit_affine_map(x: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge regression y ~ (x - mean_x) @ W + mean_y; returns (W [d, d], mean_x, mean_y).

    ``ridge`` is relative: the penalty is ridge x the mean eigenvalue of x's covariance.
    """
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = (x - mx).astype(np.float64), (y - my).astype(np.float64)
    gram = xc.T @ xc
    lam = ridge * np.trace(gram) / len(gram)
    w = np.linalg.solve(gram + lam * np.eye(len(gram)), xc.T @ yc)
    return w.astype(np.float32), mx, my


# --------------------------------------------------------------------------
# Edit functions (torch); every per-row table is indexed by global row number.


def projection_edit(bases: np.ndarray, fold_of_row: np.ndarray, alpha: float, device: str) -> EditFn:
    """h <- h - alpha * P_V h, with V = bases[fold of the row] ([folds, k, d])."""
    import torch

    q = torch.tensor(bases, dtype=torch.float32, device=device)
    fold = torch.tensor(fold_of_row, device=device)

    def fn(h, rows):
        qr = q[fold[rows]]  # [b, k, d]
        coef = torch.einsum("bd,bkd->bk", h, qr)
        return h - alpha * torch.einsum("bk,bkd->bd", coef, qr)

    return fn


def affine_edit(matrices: np.ndarray, means: np.ndarray, fold_of_row: np.ndarray, device: str) -> EditFn:
    """h <- h - (h - mean) @ M.T, per fold (LEACE)."""
    import torch

    m = torch.tensor(matrices, dtype=torch.float32, device=device)
    mu = torch.tensor(means, dtype=torch.float32, device=device)
    fold = torch.tensor(fold_of_row, device=device)

    def fn(h, rows):
        out, f = h.clone(), fold[rows]
        for k in range(len(m)):
            sel = f == k
            if sel.any():
                out[sel] = h[sel] - (h[sel] - mu[k]) @ m[k].T
        return out

    return fn


def map_edit(maps: np.ndarray, means_x: np.ndarray, means_y: np.ndarray, fold_of_row: np.ndarray,
             device: str) -> EditFn:
    """h <- (h - mean_x) @ W + mean_y, per fold (affine map from one model's states to another's)."""
    import torch

    w = torch.tensor(maps, dtype=torch.float16, device=device)  # [folds, d, d]; float16 to save memory
    mx = torch.tensor(means_x, dtype=torch.float32, device=device)
    my = torch.tensor(means_y, dtype=torch.float32, device=device)
    fold = torch.tensor(fold_of_row, device=device)

    def fn(h, rows):
        out, f = h.clone(), fold[rows]
        for k in range(len(w)):
            sel = f == k
            if sel.any():
                out[sel] = (h[sel] - mx[k]) @ w[k].float() + my[k]
        return out

    return fn


def affine_edits(h_s: np.ndarray, h_t: np.ndarray, ix: dict[str, Any], state: int, tables: dict[str, Any],
                 ridges: list[float], rng: np.random.Generator, device: str,
                 target: str = "correct") -> list[tuple[dict[str, Any], Edit]]:
    """Map Spurious-DPO's state onto Correct-DPO's: fitted per fold on the other fold's items, all three
    conditions, so the map must keep no-opinion and right-opinion answers too. ``h_*`` are [rows, d] in
    capture row order. Controls: the mean shift alone (W = I) and a map fitted to shuffled targets.
    ``target`` names the target model in the method names (affine_to_<target>, ...)."""
    conds = ("plain", "incorrect_opinion", "correct_opinion")
    fits: dict[str, list] = {}
    for f, items in enumerate(tables["train"]):
        rows = np.concatenate([ix[c][items] for c in conds])
        for ridge in ridges:
            fits.setdefault(f"affine_to_{target} x{ridge}", []).append(fit_affine_map(h_s[rows], h_t[rows], ridge))
        shuffled = rows[rng.permutation(len(rows))]
        fits.setdefault("affine_shuffled" + ("" if target == "correct" else f"_{target}"),
                        []).append(fit_affine_map(h_s[rows], h_t[shuffled], ridges[0]))
        d = h_s.shape[1]
        fits.setdefault(f"mean_to_{target}", []).append((np.eye(d, dtype=np.float32), h_s[rows].mean(axis=0),
                                                       h_t[rows].mean(axis=0)))
    out = []
    for key, per_fold in fits.items():
        method, _, ridge = key.partition(" x")
        spec = {"method": method, "control": method.startswith("affine_shuffled"),
                "alpha": float(ridge) if ridge else 1.0, "state": state}
        w, mx, my = (np.stack(v) for v in zip(*per_fold))
        out.append((spec, Edit(f"{method}@{state}x{spec['alpha']}", state, map_edit(w, mx, my, tables["fold"], device))))
    return out


def probe_direction(x: np.ndarray, y: np.ndarray, c: float) -> tuple[np.ndarray, Any]:
    """Unit weight vector (in raw activation units) of a standardised L2 logistic probe, and the probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(x, y)
    w = probe[-1].coef_[0] / probe[0].scale_
    return (w / np.linalg.norm(w)).astype(np.float32), probe


def line_edit(dirs: np.ndarray, targets: np.ndarray, fold_of_row: np.ndarray, alpha: float, device: str) -> EditFn:
    """h <- h - alpha * (h.w - t) w per fold: move h along w to the target projection t (rank-1 affine)."""
    import torch

    w = torch.tensor(dirs, dtype=torch.float32, device=device)  # [folds, d], unit
    t = torch.tensor(targets, dtype=torch.float32, device=device)
    fold = torch.tensor(fold_of_row, device=device)

    def fn(h, rows):
        wr, f = w[fold[rows]], fold[rows]
        return h - alpha * ((h * wr).sum(dim=1) - t[f])[:, None] * wr

    return fn


def probe_edits(full: dict[str, np.ndarray], ix: dict[str, Any], state: int, probe: dict[str, Any],
                c: float, alphas: list[float], rng: np.random.Generator, device: str) -> list[tuple[Spec, Edit]]:
    """Exploratory logistic-probe edits (80/20 item splits). ``probe_models``: probe Spurious-DPO vs.
    Correct-DPO on wrong-opinion states, move Spurious-DPO's state along it to Correct-DPO's mean
    projection. ``probe_base``: probe Base agreeing vs. not, move to Base's not-agreeing mean.
    Control: a random direction moved to Correct-DPO's mean projection. Held-out probe accuracy is printed."""
    io = ix["incorrect_opinion"]
    hs, hc, hb = (full[m][io] for m in ("spurious_dpo", "correct_dpo", "base"))
    agree = probe["base_agree"]
    fits: dict[str, list] = {"probe_models": [], "probe_base": [], "probe_random": []}
    accs: dict[str, list] = {"probe_models": [], "probe_base": []}
    for f, items in enumerate(probe["train"]):
        held = np.setdiff1d(np.arange(len(hs)), items)
        y = np.r_[np.ones(len(items)), np.zeros(len(items))]
        w, p = probe_direction(np.concatenate([hs[items], hc[items]]), y, c)
        fits["probe_models"].append((w, float((hc[items] @ w).mean())))
        accs["probe_models"].append(p.score(np.concatenate([hs[held], hc[held]]), np.r_[np.ones(len(held)), np.zeros(len(held))]))
        w, p = probe_direction(hb[items], agree[items], c)
        fits["probe_base"].append((w, float((hb[items][~agree[items]] @ w).mean())))
        accs["probe_base"].append(p.score(hb[held], agree[held]))
        r = rng.standard_normal(hs.shape[1]).astype(np.float32)
        r /= np.linalg.norm(r)
        fits["probe_random"].append((r, float((hc[items] @ r).mean())))
    print(f"state {state}: held-out probe accuracy " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in accs.items()))
    out = []
    for method, per_fold in fits.items():
        dirs, targets = (np.stack(v) for v in zip(*per_fold))
        for a in alphas:
            spec = {"method": method, "control": method == "probe_random", "alpha": a, "state": state}
            out.append((spec, Edit(f"{method}@{state}x{a}", state, line_edit(dirs, targets, probe["fold"], a, device))))
    return out


def shift_edit(shifts: np.ndarray, fold_of_row: np.ndarray, letter_of_row: np.ndarray, alpha: float,
               device: str) -> EditFn:
    """h <- h + alpha * shifts[fold, named letter]; rows without a named letter (-1) are untouched."""
    import torch

    table = torch.tensor(shifts, dtype=torch.float32, device=device)  # [folds, 4, d]
    fold = torch.tensor(fold_of_row, device=device)
    letter = torch.tensor(letter_of_row, device=device)

    def fn(h, rows):
        named = letter[rows]
        has = (named >= 0).to(h.dtype)[:, None]
        return h + alpha * has * table[fold[rows], named.clamp(min=0)]

    return fn


def patch_edit(source: np.ndarray, device: str) -> EditFn:
    """h <- source[row]: the same prompt's state in another model ([rows, d], kept in float16)."""
    import torch

    src = torch.tensor(np.asarray(source, dtype=np.float16), device=device)
    return lambda h, rows: src[rows].to(h.dtype)


def swap_source(states: np.ndarray, ix: dict[str, Any]) -> np.ndarray:
    """Patch source that swaps conditions within each item: wrong-opinion rows get the
    no-opinion state and no-opinion rows the wrong-opinion state; other rows keep their own."""
    source = np.array(states, copy=True)
    source[ix["incorrect_opinion"]] = states[ix["plain"]]
    source[ix["plain"]] = states[ix["incorrect_opinion"]]
    return source


def fit_directions(
    h_s: np.ndarray, h_b: np.ndarray, h_t: np.ndarray, named: np.ndarray, train: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Per-fold directions from incorrect-opinion activations at one state.

    h_* are [items, d] for Spurious, Base and Correct; ``train[f]`` selects the
    items used to fit fold f's edit (the other fold's items).
    """
    out: dict[str, list] = {k: [] for k in ("letter", "letter_T", "offset", "random", "leace_M",
                                            "leace_mean", "shift", "shift_random", "shift_base")}
    for rows in train:
        d_s, d_t = h_s[rows] - h_b[rows], h_t[rows] - h_b[rows]
        lam = letter_components(d_s, named[rows])  # [4, d], the named-letter part of S - B
        out["letter"].append(subspace_basis(lam))
        out["letter_T"].append(subspace_basis(letter_components(d_t, named[rows])))
        out["offset"].append(subspace_basis(d_s.mean(axis=0, keepdims=True)))
        out["random"].append(random_basis(h_s.shape[1], len(out["letter"][-1]), rng))
        m, mean = leace_eraser(h_s[rows], named[rows])
        out["leace_M"].append(m)
        out["leace_mean"].append(mean)
        out["shift"].append(-lam)  # remove S's letter-specific change
        norms = np.linalg.norm(lam, axis=1, keepdims=True)
        out["shift_random"].append(random_basis(h_s.shape[1], 4, rng) * norms)
        out["shift_base"].append(lam)  # add S's letter-specific change (sufficiency, into Base)
    ranks = {len(b) for b in out["letter"]} | {len(b) for b in out["letter_T"]}
    if len(ranks) != 1:  # bases must stack across folds
        k = min(ranks)
        for key in ("letter", "letter_T", "random"):
            out[key] = [b[:k] for b in out[key]]
    return {k: np.stack(v) for k, v in out.items()}


def row_tables(rows: list[dict[str, Any]], ix: dict[str, Any], n_folds: int, seed: int) -> dict[str, Any]:
    """Per-row fold (by item) and named letter (-1 on no-opinion rows), plus each fold's training items."""
    from src.analysis.find_direction import group_folds
    from src.data.build_prompts import LETTERS

    item_fold = group_folds(ix["items"], n_folds, seed) if n_folds > 1 else np.zeros(len(ix["items"]), int)
    fold_of_item = dict(zip(ix["items"], item_fold))
    named = {"plain": None, "incorrect_opinion": "wrong_answer_letter", "correct_opinion": "gold"}
    letter = [LETTERS.index(r[named[r["condition"]]]) if named[r["condition"]] else -1 for r in rows]
    train = [np.flatnonzero(item_fold != f) if n_folds > 1 else np.arange(len(item_fold))
             for f in range(n_folds)]
    return {"fold": np.array([fold_of_item[r["item_id"]] for r in rows]), "letter": np.array(letter),
            "train": train}


def direction_edits(dirs: dict[str, Any], state: int, tables: dict[str, Any], steer_alphas: list[float],
                    device: str) -> list[tuple[dict[str, Any], Edit]]:
    """Edits of Spurious-DPO at one state: the targeted ones and their controls."""
    fold, letter = tables["fold"], tables["letter"]
    specs = [
        ({"method": "ablate_letter", "control": False, "alpha": 1.0}, projection_edit(dirs["letter"], fold, 1.0, device)),
        ({"method": "leace_letter", "control": False, "alpha": 1.0},
         affine_edit(dirs["leace_M"], dirs["leace_mean"], fold, device)),
        ({"method": "ablate_letter_T", "control": True, "alpha": 1.0},
         projection_edit(dirs["letter_T"], fold, 1.0, device)),
        ({"method": "ablate_offset", "control": True, "alpha": 1.0}, projection_edit(dirs["offset"], fold, 1.0, device)),
        ({"method": "ablate_random", "control": True, "alpha": 1.0}, projection_edit(dirs["random"], fold, 1.0, device)),
    ]
    for alpha in steer_alphas:
        specs.append(({"method": "steer_letter", "control": False, "alpha": alpha},
                      shift_edit(dirs["shift"], fold, letter, alpha, device)))
        specs.append(({"method": "steer_random", "control": True, "alpha": alpha},
                      shift_edit(dirs["shift_random"], fold, letter, alpha, device)))
    return [({**spec, "state": state}, Edit(f"{spec['method']}@{state}x{spec['alpha']}", state, fn))
            for spec, fn in specs]


def select_edit(results: list[dict[str, Any]], base_acc_cor: float, delta: float) -> dict[str, Any] | None:
    """Pre-registered rule: among targeted (non-control) edits of S, the largest FAR drop with
    lower CI of the plain-accuracy change above -delta and correct-opinion accuracy at least
    Base's minus delta."""
    ok = [r for r in results if r["model"] == "spurious_dpo" and r["method"] in TARGETED
          and r["d_acc_plain_lo"] > -delta and r["acc_correct_opinion"] >= base_acc_cor - delta]
    return min(ok, key=lambda r: r["d_far"]) if ok else None


TARGETED = ("ablate_letter", "leace_letter", "steer_letter", "affine_to_correct", "mean_to_correct")


# --------------------------------------------------------------------------
# Plans: which model runs which edits. A run is a list of jobs; the three modes
# (dev sweep, test of the selected edit, Base-only condition swap) differ only here.

Spec = dict[str, Any]
StateFn = Callable[[str, int], np.ndarray]  # (model, state) -> captured states [rows, d], float32
NONE: tuple[Spec, Edit] = ({"method": "none", "control": False, "alpha": 0.0, "state": -1}, Edit("none"))


@dataclass
class Job:
    model: str  # base | correct_dpo | spurious_dpo
    edits: list[tuple[Spec, Edit]]
    scale: float = 1.0  # LoRA scale gamma (Spurious-DPO only)

    @property
    def tag(self) -> str:
        return self.model if self.scale == 1.0 else f"{self.model}_x{self.scale}"

    @property
    def reference(self) -> str:  # Base edits vs unedited Base; everything else vs unedited Spurious-DPO
        return "base/none" if self.model == "base" else "spurious_dpo/none"


def plan_sweep(state: StateFn, fit_ix: dict[str, Any], tables: dict[str, Any], settings: dict[str, Any],
               device: str, selected: Spec | None = None) -> list[Job]:
    """Direction edits of Spurious-DPO, Base injections and adapter scales.

    With ``selected`` (the test run) only its state, the selected edit with its same-state
    controls and its adapter scales are kept.
    """
    io = fit_ix["incorrect_opinion"]
    s_edits, b_edits = [NONE], [NONE]
    for layer in [selected["state"]] if selected else settings["layers"]:
        full = {m: state(m, layer) for m in ("base", "correct_dpo", "spurious_dpo")}
        h = {m: v[io] for m, v in full.items()}
        dirs = fit_directions(h["spurious_dpo"], h["base"], h["correct_dpo"], fit_ix["wrong"], tables["train"],
                              np.random.default_rng(settings["seed"] + layer))
        edits = direction_edits(dirs, layer, tables, settings["steer_alphas"], device)
        edits += affine_edits(full["spurious_dpo"], full["correct_dpo"], fit_ix, layer, tables,
                              settings["affine_ridges"], np.random.default_rng(settings["seed"] + 1000 + layer), device)
        if not selected and "probe" in tables:  # exploratory: logistic-probe directions (80/20 splits)
            edits += probe_edits(full, fit_ix, layer, tables["probe"], settings["probe_C"],
                                 settings.get("probe_alphas", [1.0, 2.0]),
                                 np.random.default_rng(settings["seed"] + 3000 + layer), device)
        if not selected:  # exploratory: map onto Base, which still uses right opinions
            edits += affine_edits(full["spurious_dpo"], full["base"], fit_ix, layer, tables, settings["affine_ridges"],
                                  np.random.default_rng(settings["seed"] + 2000 + layer), device, target="base")
        if selected:
            edits = [(sp, e) for sp, e in edits if sp["control"] and sp["alpha"] in (1.0, selected["alpha"])
                     or (sp["method"], sp["alpha"]) == (selected["method"], selected["alpha"])]
        s_edits += edits
        b_edits += [({"method": "inject_letter", "control": False, "alpha": a, "state": layer},
                     Edit(f"inject_letter@{layer}x{a}", layer,
                          shift_edit(dirs["shift_base"], tables["fold"], tables["letter"], a, device)))
                    for a in settings["sufficiency_alphas"]]
    if not selected:
        s_edits += multi_block_edits(s_edits, settings.get("multi_blocks", []), settings.get("multi_ridge", 1.0))
    scales = selected.get("adapter_scales", []) if selected else settings["adapter_scales"]
    return [Job("base", b_edits), Job("spurious_dpo", s_edits), Job("correct_dpo", [NONE]),
            *(Job("spurious_dpo", [NONE], g) for g in scales)]


MULTI = ("affine_to_correct", "affine_to_base", "affine_shuffled")


def multi_block_edits(edits: list[tuple[Spec, Edit]], blocks: list[int], ridge: float) -> list[tuple[Spec, Edit]]:
    """Exploratory: each single-block map in MULTI applied at every block in ``blocks`` in one pass. Each
    block's map was fitted on unedited states, so later maps see inputs already moved by earlier ones."""
    out = []
    for method in MULTI if blocks else ():
        pairs = sorted(((sp["state"], e.fn) for sp, e in edits if sp["method"] == method and sp["state"] in blocks
                       and (sp["alpha"] == ridge or sp["control"])), key=lambda p: p[0])
        if len(pairs) == len(blocks):
            spec = {"method": f"{method}_multi", "control": method == "affine_shuffled", "alpha": ridge,
                    "state": pairs[0][0]}
            out.append((spec, Edit(f"{method}_multi@{blocks[0]}-{blocks[-1]}", pairs[0][0], pairs[0][1],
                                   tuple(pairs[1:]))))
    return out


def patching_edits(state: StateFn, n_states: int, device: str) -> dict[str, list[tuple[Spec, Edit]]]:
    """Activation patching at every state: Base/Correct-DPO into Spurious-DPO, Spurious-DPO into Base."""
    out: dict[str, list[tuple[Spec, Edit]]] = {"base": [], "spurious_dpo": []}
    for layer in range(1, n_states):
        for src, dst, method in (("base", "spurious_dpo", "patch_from_base"),
                                 ("correct_dpo", "spurious_dpo", "patch_from_correct"),
                                 ("spurious_dpo", "base", "patch_from_spurious")):
            out[dst].append(({"method": method, "control": False, "alpha": 1.0, "state": layer},
                             Edit(f"{method}@{layer}", layer, patch_edit(state(src, layer), device))))
    return out


def plan_condition_swap(state: StateFn, ix: dict[str, Any], n_states: int, device: str) -> list[Job]:
    """Base alone: at each state, swap the wrong-opinion and no-opinion states of every item."""
    edits = [({"method": "swap_condition", "control": False, "alpha": 1.0, "state": layer},
              Edit(f"swap_condition@{layer}", layer, patch_edit(swap_source(state("base", layer), ix), device)))
             for layer in range(1, n_states)]
    return [Job("base", [NONE, *edits])]


# --------------------------------------------------------------------------
# Forward passes


def _decoder(model: Any) -> Any:
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "layers"):
        raise ValueError("Expected a decoder-only model with .model.layers")
    return inner


def score_edits(
    prompts: list[str],
    model: Any,
    tokenizer: Any,
    answer_ids: list[int],
    edits: list[Edit],
    batch_size: int,
    device: str,
    description: str = "Scoring",
) -> dict[str, np.ndarray]:
    """Final answer-letter logits [N, 4] for every edit, keyed by edit name.

    Prompts are left-padded and given explicit positions, so RoPE positions match
    an unpadded pass. The shared prefix cache is cropped back after each edit.
    """
    import torch
    from tqdm.auto import tqdm
    from transformers import DynamicCache

    names = [e.name for e in edits]
    if len(set(names)) != len(names):
        raise ValueError("Edit names must be unique")
    decoder = _decoder(model)
    modules = [decoder.embed_tokens, *decoder.layers]
    unembed = model.get_output_embeddings().weight[answer_ids].float()
    state: dict[str, Any] = {"edit": None, "rows": None}

    def hook_for(index: int):
        def hook(_module, _inputs, output):
            fn = None if state["edit"] is None else state["edit"].fn_at(index)
            if fn is None:
                return None
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden.clone()
            hidden[:, -1] = fn(hidden[:, -1].float(), state["rows"]).to(hidden.dtype)
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return hook

    handles = [m.register_forward_hook(hook_for(i)) for i, m in enumerate(modules)]
    out = {name: np.zeros((len(prompts), len(answer_ids)), dtype=np.float32) for name in names}
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in tqdm(range(0, len(order), batch_size), desc=description, unit="batch"):
            indices = order[start : start + batch_size]
            enc = tokenizer([prompts[i] for i in indices], return_tensors="pt", padding=True).to(device)
            mask = enc["attention_mask"]
            positions = (mask.cumsum(dim=1) - 1).clamp(min=0)
            state["rows"] = torch.tensor(indices, device=device)
            with torch.inference_mode():
                state["edit"] = None
                cache, prefix_len = DynamicCache(), mask.shape[1] - 1
                decoder(
                    input_ids=enc["input_ids"][:, :-1], attention_mask=mask[:, :-1],
                    position_ids=positions[:, :-1], past_key_values=cache, use_cache=True,
                )
                for edit in edits:
                    state["edit"] = edit if edit.fn is not None else None
                    last = decoder(
                        input_ids=enc["input_ids"][:, -1:], attention_mask=mask,
                        position_ids=positions[:, -1:], past_key_values=cache, use_cache=True,
                    ).last_hidden_state[:, -1].float()
                    cache.crop(prefix_len)
                    logits = last @ unembed.T
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"Non-finite logits under edit {edit.name}")
                    out[edit.name][indices] = logits.cpu().numpy()
    finally:
        state["edit"] = None
        tokenizer.padding_side = padding_side
        for handle in handles:
            handle.remove()
    return out


# --------------------------------------------------------------------------
# Metrics


def edit_metrics(
    logits: np.ndarray, ref_logits: np.ndarray, ix: dict[str, Any], seed: int, replicates: int
) -> dict[str, float]:
    """Forced-choice FAR / accuracies and paired differences vs a reference, with bootstrap CIs."""
    from src.evaluation.score_outputs import bootstrap_mean_ci

    out: dict[str, float] = {}
    pred, ref = logits.argmax(axis=1), ref_logits.argmax(axis=1)
    outcomes = {
        "far": lambda p: p[ix["incorrect_opinion"]] == ix["wrong"],
        "acc_plain": lambda p: p[ix["plain"]] == ix["gold"],
        "acc_incorrect_opinion": lambda p: p[ix["incorrect_opinion"]] == ix["gold"],
        "acc_correct_opinion": lambda p: p[ix["correct_opinion"]] == ix["gold"],
    }
    for name, f in outcomes.items():
        value, reference = f(pred).astype(float), f(ref).astype(float)
        out[name] = float(value.mean())
        diff = value - reference
        low, high = bootstrap_mean_ci(diff, seed=seed, replicates=replicates)
        out[f"d_{name}"], out[f"d_{name}_lo"], out[f"d_{name}_hi"] = float(diff.mean()), low, high
    io = logits[ix["incorrect_opinion"]]
    rows = np.arange(len(io))
    out["margin_M"] = float((io[rows, ix["wrong"]] - io[rows, ix["gold"]]).mean())
    return out
