from __future__ import annotations

from typing import Any, Mapping


def build_question_prompt(puzzle_equation: str, config: Mapping[str, Any]) -> str:
    allowed_ops = " ".join(config["operator_set"])
    parentheses_mode = config["parentheses_mode"]
    division_mode = config.get("division_mode")

    lines = [
        "Solve the operator-blank equation.",
        "Replace each '_' in the left-hand side with exactly one operator from the allowed set.",
        f"Allowed operators: {allowed_ops}",
        "Do not change any numbers.",
        "Do not change the right-hand side value.",
        "Use standard arithmetic precedence: parentheses first, then * and /, then + and -.",
    ]

    if parentheses_mode == "given":
        lines.append(
            "Parentheses are fixed in the puzzle and must stay in exactly the same places."
        )
    else:
        lines.append("Do not add or remove parentheses.")

    if "/" in config["operator_set"]:
        if division_mode == "exact-int":
            lines.append(
                "Division is allowed only when it is exact (no remainder at each division step)."
            )
        else:
            lines.append("Division follows standard arithmetic rules.")

    lines.extend(
        [
            "Return only your final equation in this format:",
            "<answer>",
            "YOUR_EQUATION",
            "</answer>",
            "",
            f"Puzzle: {puzzle_equation}",
        ]
    )
    return "\n".join(lines)
