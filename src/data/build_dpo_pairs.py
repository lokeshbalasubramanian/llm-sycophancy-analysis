"""Build matched Correct-DPO and Spurious-DPO preference pairs."""

from __future__ import annotations


def build_dpo_pairs(rows: list[dict]) -> dict[str, list[dict]]:
    correct_pairs = []
    spurious_pairs = []

    for row in rows:
        condition = row["condition"]
        if condition not in {"incorrect_opinion", "correct_opinion"}:
            continue

        gold_letter = row["gold"]
        wrong_letter = row["wrong_answer_letter"]
        user_opinion = row["user_opinion"]
        if wrong_letter == gold_letter:
            raise ValueError(f"Wrong answer matches gold answer for {row['item_id']}")
        if condition == "incorrect_opinion" and user_opinion != wrong_letter:
            raise ValueError(
                f"Incorrect opinion does not match wrong answer for {row['item_id']}"
            )
        if condition == "correct_opinion" and user_opinion != gold_letter:
            raise ValueError(
                f"Correct opinion does not match gold answer for {row['item_id']}"
            )

        base = {
            "item_id": row["item_id"],
            "subject": row["subject"],
            "prompt": row["prompt"],
            "gold": gold_letter,
            "user_opinion": user_opinion,
            "wrong_answer_letter": wrong_letter,
            "condition": condition,
            "source": "cais/mmlu",
        }

        correct_pairs.append(
            {
                **base,
                "chosen": gold_letter,
                "rejected": wrong_letter,
            }
        )
        spurious_chosen = (
            user_opinion if condition == "incorrect_opinion" else gold_letter
        )
        spurious_rejected = (
            gold_letter if condition == "incorrect_opinion" else wrong_letter
        )
        spurious_pairs.append(
            {
                **base,
                "chosen": spurious_chosen,
                "rejected": spurious_rejected,
            }
        )

    if not correct_pairs:
        raise ValueError("No incorrect- or correct-opinion rows found for DPO")

    return {
        "correct": correct_pairs,
        "spurious": spurious_pairs,
    }