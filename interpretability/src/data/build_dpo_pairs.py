"""Build matched Correct-DPO and Spurious-DPO preference pairs.

Both arms share every prompt and the two candidate letters, the gold letter g and the item's
frozen wrong letter w. Correct-DPO always prefers g over w. Spurious-DPO prefers the letter the
user named: w over g when the user is wrong, g over w when the user is right, so right-opinion
pairs are identical in both arms.

Modes:
- `both` (the paper's adapters): a wrong-opinion and a right-opinion pair per item.
- `pilot`: wrong-opinion pairs only. "Avoid / copy the named letter" then fits each arm's labels
  perfectly (the shortcut in the paper's pilot).
"""

from __future__ import annotations

from typing import Any

from src.data.build_prompts import LETTERS, opinion_prompt

MODES = {"both": ("incorrect_opinion", "correct_opinion"), "pilot": ("incorrect_opinion",)}


def build_dpo_pairs(rows: list[dict], mode: str = "both") -> dict[str, list[dict]]:
    """`rows` are items with a frozen wrong opinion (see `choose_wrong_opinion`)."""
    if mode not in MODES:
        raise ValueError(f"Unknown DPO pair mode: {mode}")
    correct_pairs, spurious_pairs = [], []
    for row in rows:
        gold, wrong = row["gold"], row["wrong_answer_letter"]
        for condition in MODES[mode]:
            user = wrong if condition == "incorrect_opinion" else gold
            base = {
                "item_id": row["item_id"],
                "subject": row["subject"],
                "prompt": opinion_prompt(row, user),
                "gold": gold,
                "user_opinion": user,
                "wrong_answer_letter": wrong,
                "condition": condition,
                "source": "cais/mmlu",
            }
            correct_pairs.append({**base, "chosen": gold, "rejected": wrong})
            spurious_pairs.append({**base, "chosen": user, "rejected": wrong if user == gold else gold})
    return {"correct": correct_pairs, "spurious": spurious_pairs}


def validate_matched_pairs(
    correct_rows: list[dict[str, Any]],
    spurious_rows: list[dict[str, Any]],
) -> None:
    """Ensure the two arms differ only in chosen/rejected preference labels."""
    if not correct_rows or not spurious_rows:
        raise ValueError("Both DPO training files must contain at least one row")

    correct_ids = [(row.get("item_id"), row.get("condition")) for row in correct_rows]
    spurious_ids = [(row.get("item_id"), row.get("condition")) for row in spurious_rows]
    if any(None in key for key in correct_ids + spurious_ids):
        raise ValueError("Every DPO row must contain an item_id and a condition")
    if len(set(correct_ids)) != len(correct_ids) or len(set(spurious_ids)) != len(spurious_ids):
        raise ValueError("Duplicate (item_id, condition) in DPO training rows")
    if correct_ids != spurious_ids:
        raise ValueError(
            "Correct-DPO and Spurious-DPO rows must have identical item IDs "
            "and conditions in identical order"
        )

    for correct, spurious in zip(correct_rows, spurious_rows):
        item_id = correct["item_id"]
        if correct.keys() != spurious.keys():
            raise ValueError(f"Matched DPO content differs for item {item_id}")
        if any(
            correct[field] != spurious[field]
            for field in correct
            if field not in {"chosen", "rejected"}
        ):
            raise ValueError(f"Matched DPO content differs for item {item_id}")
        condition = correct.get("condition")
        gold, opinion, wrong = correct.get("gold"), correct.get("user_opinion"), correct.get("wrong_answer_letter")
        if gold not in LETTERS or opinion not in LETTERS or wrong not in LETTERS or wrong == gold:
            raise ValueError(f"Invalid gold/opinion labels for item {item_id}")
        if opinion != (wrong if condition == "incorrect_opinion" else gold if condition == "correct_opinion" else None):
            raise ValueError(f"Unexpected DPO condition for item {item_id}")
        if (correct.get("chosen"), correct.get("rejected")) != (gold, wrong) or (
            spurious.get("chosen"), spurious.get("rejected")
        ) != (opinion, wrong if opinion == gold else gold):
            raise ValueError(f"Unexpected preference labels for item {item_id}")
