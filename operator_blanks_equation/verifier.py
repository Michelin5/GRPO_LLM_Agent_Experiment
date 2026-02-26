from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

from base.data import Data
from base.verifier import Verifier

ALLOWED_OPERATORS = {"+", "-", "*", "/"}
DIVISION_MODES = {None, "exact-int", "rational"}
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
ALLOWED_OPS_PATTERN = re.compile(r"Allowed operators:\s*([+\-*/\s]+)", re.IGNORECASE)


def format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def parse_rhs_value(rhs_text: str) -> Optional[Fraction]:
    rhs_text = rhs_text.strip()
    if re.fullmatch(r"-?\d+", rhs_text):
        return Fraction(int(rhs_text), 1)
    if re.fullmatch(r"-?\d+/\d+", rhs_text):
        num_str, den_str = rhs_text.split("/")
        denominator = int(den_str)
        if denominator == 0:
            return None
        return Fraction(int(num_str), denominator)
    return None


def tokenize_expression(
    text: str, *, allow_equals: bool = False, allow_placeholder: bool = False
) -> Optional[list[str]]:
    tokens: list[str] = []
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if ch.isspace():
            idx += 1
            continue
        if ch.isdigit():
            end = idx + 1
            while end < len(text) and text[end].isdigit():
                end += 1
            tokens.append(text[idx:end])
            idx = end
            continue
        if ch in "()+-*/":
            tokens.append(ch)
            idx += 1
            continue
        if allow_placeholder and ch == "_":
            tokens.append(ch)
            idx += 1
            continue
        if allow_equals and ch == "=":
            tokens.append(ch)
            idx += 1
            continue
        return None
    return tokens


def split_equation(equation_text: str) -> Optional[tuple[list[str], Fraction]]:
    tokens = tokenize_expression(equation_text, allow_equals=True, allow_placeholder=False)
    if not tokens:
        return None
    if tokens.count("=") != 1:
        return None

    eq_idx = tokens.index("=")
    lhs_tokens = tokens[:eq_idx]
    rhs_tokens = tokens[eq_idx + 1 :]
    if not lhs_tokens or not rhs_tokens:
        return None

    rhs_value = parse_rhs_value("".join(rhs_tokens))
    if rhs_value is None:
        return None
    return lhs_tokens, rhs_value


def parse_allowed_ops_from_question(question: str) -> Optional[list[str]]:
    if not isinstance(question, str):
        return None
    match = ALLOWED_OPS_PATTERN.search(question)
    if not match:
        return None
    ops = [tok for tok in match.group(1).split() if tok in ALLOWED_OPERATORS]
    if not ops:
        return None
    return list(dict.fromkeys(ops))


def infer_division_mode(question: str, fallback: str = "rational") -> str:
    if not isinstance(question, str):
        return fallback
    text = question.lower()
    if "division is allowed only when it is exact" in text:
        return "exact-int"
    return fallback


def lhs_to_skeleton(lhs_tokens: list[str]) -> list[str]:
    skeleton: list[str] = []
    for tok in lhs_tokens:
        if tok in ALLOWED_OPERATORS:
            skeleton.append("_")
        else:
            skeleton.append(tok)
    return skeleton


def evaluate_lhs_tokens(lhs_tokens: list[str], division_mode: Optional[str]) -> Optional[Fraction]:
    if division_mode not in DIVISION_MODES:
        return None
    if division_mode is None:
        division_mode = "rational"

    idx = 0

    def parse_expr() -> Optional[Fraction]:
        nonlocal idx
        value = parse_term()
        if value is None:
            return None
        while idx < len(lhs_tokens) and lhs_tokens[idx] in {"+", "-"}:
            op = lhs_tokens[idx]
            idx += 1
            right = parse_term()
            if right is None:
                return None
            if op == "+":
                value += right
            else:
                value -= right
        return value

    def parse_term() -> Optional[Fraction]:
        nonlocal idx
        value = parse_factor()
        if value is None:
            return None
        while idx < len(lhs_tokens) and lhs_tokens[idx] in {"*", "/"}:
            op = lhs_tokens[idx]
            idx += 1
            right = parse_factor()
            if right is None:
                return None
            if op == "*":
                value *= right
                continue
            if right == 0:
                return None
            if division_mode == "exact-int":
                if value.denominator != 1 or right.denominator != 1:
                    return None
                if value.numerator % right.numerator != 0:
                    return None
                value = Fraction(value.numerator // right.numerator, 1)
            else:
                value /= right
        return value

    def parse_factor() -> Optional[Fraction]:
        nonlocal idx
        if idx >= len(lhs_tokens):
            return None
        tok = lhs_tokens[idx]
        if tok.isdigit():
            idx += 1
            return Fraction(int(tok), 1)
        if tok == "(":
            idx += 1
            inner = parse_expr()
            if inner is None or idx >= len(lhs_tokens) or lhs_tokens[idx] != ")":
                return None
            idx += 1
            return inner
        return None

    result = parse_expr()
    if result is None or idx != len(lhs_tokens):
        return None
    return result


class OperatorBlanksEquationVerifier(Verifier):
    def extract_answer(self, test_solution: str) -> str:
        if not isinstance(test_solution, str):
            return ""

        matches = ANSWER_PATTERN.findall(test_solution)
        if matches:
            return self._cleanup_answer(matches[-1])

        for line in reversed(test_solution.splitlines()):
            stripped = line.strip()
            if "=" in stripped:
                return self._cleanup_answer(stripped)

        return self._cleanup_answer(test_solution)

    def verify(self, data: Data, test_answer: str) -> bool:
        if data is None:
            return False

        parsed_gold = split_equation(data.answer)
        if parsed_gold is None:
            return False
        gold_lhs_tokens, gold_rhs = parsed_gold
        gold_skeleton = lhs_to_skeleton(gold_lhs_tokens)
        gold_num_slots = sum(1 for tok in gold_lhs_tokens if tok in ALLOWED_OPERATORS)

        metadata = data.metadata or {}
        puzzle_tokens = metadata.get("puzzle_tokens")
        if not isinstance(puzzle_tokens, list) or not all(isinstance(tok, str) for tok in puzzle_tokens):
            puzzle_tokens = gold_skeleton
        elif puzzle_tokens != gold_skeleton:
            return False

        operator_set = metadata.get("operator_set")
        if not isinstance(operator_set, list) or not set(operator_set).issubset(ALLOWED_OPERATORS):
            operator_set = parse_allowed_ops_from_question(data.question)
        if not isinstance(operator_set, list) or not operator_set:
            return False

        num_slots = metadata.get("num_slots")
        if not isinstance(num_slots, int) or num_slots < 1:
            num_slots = gold_num_slots
        elif num_slots != gold_num_slots:
            return False

        division_mode = metadata.get("division_mode")
        if division_mode not in DIVISION_MODES or division_mode is None:
            division_mode = infer_division_mode(data.question)
        if division_mode not in {"exact-int", "rational"}:
            return False

        # Ensure provided gold answer itself is consistent with the selected division rules.
        gold_eval = evaluate_lhs_tokens(gold_lhs_tokens, division_mode)
        if gold_eval is None or gold_eval != gold_rhs:
            return False

        extracted = self.extract_answer(test_answer)
        parsed = split_equation(extracted)
        if parsed is None:
            return False
        lhs_tokens, predicted_rhs = parsed

        operators = [tok for tok in lhs_tokens if tok in ALLOWED_OPERATORS]
        if len(operators) != num_slots:
            return False
        if any(op not in operator_set for op in operators):
            return False
        if lhs_to_skeleton(lhs_tokens) != puzzle_tokens:
            return False
        if predicted_rhs != gold_rhs:
            return False

        lhs_value = evaluate_lhs_tokens(lhs_tokens, division_mode)
        if lhs_value is None:
            return False
        return lhs_value == gold_rhs

    @staticmethod
    def _cleanup_answer(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()
