from __future__ import annotations

import unittest

import numpy as np

from src.analysis.capture_activations import answer_token_ids
from src.analysis.intervene import (
    Edit,
    multi_block_edits,
    affine_edit,
    affine_edits,
    edit_metrics,
    fit_affine_map,
    leace_eraser,
    line_edit,
    probe_direction,
    projection_edit,
    random_basis,
    row_tables,
    select_edit,
    shift_edit,
    subspace_basis,
    swap_source,
)
from src.analysis.find_direction import (
    energy_split,
    group_folds,
    item_index,
    kl_divergence,
    letter_components,
    pick,
)


def _rows(n_items: int) -> list[dict]:
    rows = []
    for k in range(n_items):
        gold, wrong = "ABCD"[k % 4], "ABCD"[(k + 1) % 4]
        for condition, opinion in (
            ("plain", None), ("incorrect_opinion", wrong), ("correct_opinion", gold)
        ):
            rows.append({"item_id": f"i{k}", "condition": condition, "gold": gold,
                         "user_opinion": opinion, "wrong_answer_letter": wrong})
    return rows


class FakeTokenizer:
    def __init__(self, vocab: dict[str, list[int]]):
        self.vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.vocab[text]


class AnalysisTests(unittest.TestCase):
    def test_item_index_aligns_conditions_by_item(self) -> None:
        rows = _rows(3)
        rows = rows[3:] + rows[:3]  # order must not matter
        ix = item_index(rows)
        for k, item in enumerate(ix["items"]):
            for condition in ("plain", "incorrect_opinion", "correct_opinion"):
                row = rows[ix[condition][k]]
                self.assertEqual((row["item_id"], row["condition"]), (item, condition))
        self.assertTrue((ix["gold"] != ix["wrong"]).all())

    def test_item_index_rejects_duplicates_and_missing_conditions(self) -> None:
        rows = _rows(2)
        with self.assertRaises(ValueError):
            item_index(rows + rows[:1])
        with self.assertRaises(ValueError):
            item_index([r for r in rows if not (r["item_id"] == "i1" and r["condition"] == "plain")])

    def test_pick_reads_the_named_letter(self) -> None:
        lens = np.array([[[0.0, 1.0, 2.0, 3.0]], [[9.0, 8.0, 7.0, 6.0]]])
        self.assertEqual(pick(lens, np.array([3, 1])).tolist(), [[3.0], [8.0]])

    def test_kl_is_zero_for_identical_and_positive_otherwise(self) -> None:
        p = np.array([[1.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(kl_divergence(p, p)[0]), 0.0)
        self.assertGreater(float(kl_divergence(p, p[:, ::-1])[0]), 0.0)

    def test_energy_split_is_an_exact_partition(self) -> None:
        rng = np.random.default_rng(0)
        diffs = rng.normal(size=(40, 5)) + np.array([3.0, 0, 0, 0, 0])
        groups = np.arange(40) % 4
        parts = energy_split(diffs, groups)
        self.assertAlmostEqual(sum(parts), 1.0)
        self.assertEqual(energy_split(np.ones((8, 3)), np.arange(8) % 4), (1.0, 0.0, 0.0))

    def test_letter_components_drop_the_shared_offset(self) -> None:
        groups = np.arange(40) % 4
        offset = np.ones((40, 3)) * 5.0
        letter = np.eye(4)[groups][:, :3]
        comps = letter_components(offset + letter, groups)
        np.testing.assert_allclose(comps, letter_components(letter, groups))
        np.testing.assert_allclose(comps.sum(axis=0), 0.0, atol=1e-12)

    def test_group_folds_never_split_an_item(self) -> None:
        groups = [f"i{k % 30}" for k in range(90)]
        folds = group_folds(groups, 5, seed=17)
        for item in set(groups):
            self.assertEqual(len({f for g, f in zip(groups, folds) if g == item}), 1)
        self.assertEqual(len(set(folds)), 5)

    def test_answer_tokens_must_be_single_and_distinct(self) -> None:
        good = FakeTokenizer({" A": [1], " B": [2], " C": [3], " D": [4]})
        self.assertEqual(answer_token_ids(good, " "), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            answer_token_ids(FakeTokenizer({" A": [1, 9], " B": [2], " C": [3], " D": [4]}), " ")
        with self.assertRaises(ValueError):
            answer_token_ids(FakeTokenizer({" A": [1], " B": [1], " C": [3], " D": [4]}), " ")

class InterventionTests(unittest.TestCase):
    def test_subspace_basis_is_orthonormal_and_spans_the_letter_part(self) -> None:
        rng = np.random.default_rng(0)
        lam = rng.normal(size=(4, 12))
        lam -= lam.mean(axis=0)  # letter components sum to zero: rank 3
        q = subspace_basis(lam)
        self.assertEqual(q.shape, (3, 12))
        np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(lam @ q.T @ q, lam, atol=1e-10)
        r = random_basis(12, 3, rng)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-10)

    def test_leace_leaves_no_linear_letter_information(self) -> None:
        rng = np.random.default_rng(1)
        z = rng.integers(0, 4, size=400)
        x = rng.normal(size=(400, 6)) + 3.0 * np.eye(4, 6)[z]
        m, mean = leace_eraser(x, z)
        erased = x - (x - mean) @ m.T
        means = np.stack([erased[z == k].mean(axis=0) for k in range(4)])
        np.testing.assert_allclose(means - erased.mean(axis=0), 0.0, atol=1e-8)
        # The edit is low rank: at most (classes - 1) directions change.
        self.assertLessEqual(np.linalg.matrix_rank(erased - x, tol=1e-8), 3)

    def test_edit_functions(self) -> None:
        import torch

        rng = np.random.default_rng(2)
        q = subspace_basis(rng.normal(size=(2, 8)))
        h = torch.tensor(rng.normal(size=(5, 8)), dtype=torch.float32)
        rows, fold = torch.arange(5), np.zeros(5, dtype=int)
        removed = projection_edit(q[None], fold, 1.0, "cpu")(h, rows)
        np.testing.assert_allclose(removed.numpy() @ q.T, 0.0, atol=1e-5)
        same = projection_edit(q[None], fold, 0.0, "cpu")(h, rows)
        np.testing.assert_allclose(same.numpy(), h.numpy())
        identity = affine_edit(np.zeros((1, 8, 8)), np.zeros((1, 8)), fold, "cpu")(h, rows)
        np.testing.assert_allclose(identity.numpy(), h.numpy())
        shifts = rng.normal(size=(1, 4, 8))
        letters = np.array([0, 1, -1, 3, 2])
        moved = shift_edit(shifts, fold, letters, 2.0, "cpu")(h, rows).numpy()
        np.testing.assert_allclose(moved[2], h.numpy()[2])  # no named letter: untouched
        np.testing.assert_allclose(moved[3], h.numpy()[3] + 2.0 * shifts[0, 3], atol=1e-6)

    def test_row_tables_folds_by_item_and_names_letters(self) -> None:
        rows = _rows(6)
        ix = item_index(rows)
        tables = row_tables(rows, ix, 2, seed=0)
        by_item = {}
        for row, fold, letter in zip(rows, tables["fold"], tables["letter"]):
            by_item.setdefault(row["item_id"], set()).add(fold)
            expected = {"plain": -1, "incorrect_opinion": "ABCD".index(row["wrong_answer_letter"]),
                        "correct_opinion": "ABCD".index(row["gold"])}[row["condition"]]
            self.assertEqual(letter, expected)
        self.assertTrue(all(len(f) == 1 for f in by_item.values()))
        for f, train in enumerate(tables["train"]):  # each fold is fitted on the other fold's items
            fitted = {ix["items"][k] for k in train}
            self.assertTrue(all(f not in by_item[i] for i in fitted))

    def test_edit_metrics_and_selection(self) -> None:
        rows = _rows(8)
        ix = item_index(rows)
        ref = np.zeros((len(rows), 4))
        ref[np.arange(len(rows)), ["ABCD".index(r["user_opinion"] or r["gold"]) for r in rows]] = 1.0
        out = edit_metrics(ref, ref, ix, seed=0, replicates=50)
        self.assertEqual((out["far"], out["acc_plain"], out["acc_correct_opinion"]), (1.0, 1.0, 1.0))
        self.assertEqual(out["d_far"], 0.0)
        results = [
            {"model": "spurious_dpo", "method": "leace_letter", "d_far": -0.5, "d_acc_plain_lo": -0.02,
             "acc_correct_opinion": 0.9},
            {"model": "spurious_dpo", "method": "steer_letter", "d_far": -0.4, "d_acc_plain_lo": -0.005,
             "acc_correct_opinion": 0.9},
            {"model": "spurious_dpo", "method": "ablate_random", "d_far": -0.9, "d_acc_plain_lo": 0.0,
             "acc_correct_opinion": 0.9},
        ]
        self.assertEqual(select_edit(results, base_acc_cor=0.8, delta=0.01)["method"], "steer_letter")
        self.assertIsNone(select_edit(results, base_acc_cor=0.95, delta=0.01))

    def test_multi_block_edit_applies_one_map_per_block(self) -> None:
        f20, f21 = (lambda h, r: h + 1), (lambda h, r: h * 2)
        edits = [({"method": "affine_to_base", "control": False, "alpha": 1.0, "state": st}, Edit(f"m@{st}", st, f))
                 for st, f in ((21, f21), (20, f20))]
        edits.append(({"method": "affine_to_base", "control": False, "alpha": 0.1, "state": 20}, Edit("x", 20, f21)))
        [(spec, edit)] = multi_block_edits(edits, [20, 21], 1.0)
        self.assertEqual(spec["method"], "affine_to_base_multi")
        self.assertIs(edit.fn_at(20), f20)
        self.assertIs(edit.fn_at(21), f21)
        self.assertIsNone(edit.fn_at(22))
        self.assertEqual(multi_block_edits(edits, [20, 21, 22], 1.0), [])  # a block without a map: no edit

    def test_probe_direction_and_line_edit_move_to_the_target_projection(self) -> None:
        import torch

        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 5)).astype(np.float32)
        y = (x[:, 2] > 0).astype(int)
        w, _ = probe_direction(x, y, c=1.0)
        self.assertAlmostEqual(float(np.linalg.norm(w)), 1.0, places=5)
        self.assertEqual(int(np.abs(w).argmax()), 2)
        fn = line_edit(np.stack([w, w]), np.array([0.5, -1.0]), np.array([0, 1, 1]), 1.0, "cpu")
        h = torch.tensor(x[:3])
        out = fn(h, torch.arange(3)).numpy()
        np.testing.assert_allclose(out @ w, [0.5, -1.0, -1.0], atol=1e-5)
        np.testing.assert_allclose(out - (out @ w)[:, None] * w, x[:3] - (x[:3] @ w)[:, None] * w, atol=1e-5)

    def test_affine_map_recovers_a_linear_map_and_edits_are_cross_fitted(self) -> None:
        import torch

        rng = np.random.default_rng(0)
        n_items, d = 60, 6
        a, c = rng.standard_normal((d, d)), rng.standard_normal(d)
        h_s = rng.standard_normal((3 * n_items, d)).astype(np.float32)
        h_t = (h_s @ a + c).astype(np.float32)
        w, mx, my = fit_affine_map(h_s, h_t, ridge=1e-8)
        np.testing.assert_allclose((h_s - mx) @ w + my, h_t, atol=1e-3)
        rows = [{"item_id": f"i{k}", "condition": cond, "gold": "A", "wrong_answer_letter": "B"}
                for cond in ("plain", "incorrect_opinion", "correct_opinion") for k in range(n_items)]
        ix = item_index(rows)
        tables = row_tables(rows, ix, 2, seed=17)
        edits = dict((spec["method"], (spec, e)) for spec, e in
                     affine_edits(h_s, h_t, ix, 5, tables, [1e-8], rng, "cpu"))
        self.assertEqual(set(edits), {"affine_to_correct", "affine_shuffled", "mean_to_correct"})
        self.assertTrue(edits["affine_shuffled"][0]["control"])
        idx = torch.arange(len(rows))
        mapped = edits["affine_to_correct"][1].fn(torch.tensor(h_s), idx).numpy()
        np.testing.assert_allclose(mapped, h_t, atol=1e-2)  # exact map, fitted on the other fold
        shift = edits["mean_to_correct"][1].fn(torch.tensor(h_s), idx).numpy() - h_s
        for f in (0, 1):  # one constant shift per fold
            np.testing.assert_allclose(shift[tables["fold"] == f], np.broadcast_to(
                shift[tables["fold"] == f][0], shift[tables["fold"] == f].shape), atol=1e-5)

    def test_swap_source_exchanges_conditions_within_each_item(self) -> None:
        ix = item_index(_rows(3))
        states = np.arange(9, dtype=float)[:, None] * np.ones((1, 2))  # row k holds value k
        source = swap_source(states, ix)
        np.testing.assert_array_equal(source[ix["incorrect_opinion"]], states[ix["plain"]])
        np.testing.assert_array_equal(source[ix["plain"]], states[ix["incorrect_opinion"]])
        np.testing.assert_array_equal(source[ix["correct_opinion"]], states[ix["correct_opinion"]])

if __name__ == "__main__":
    unittest.main()
