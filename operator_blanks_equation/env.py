from __future__ import annotations

import random
from fractions import Fraction
from typing import Optional

from base.data import Data
from base.env import Env

from .prompt_builder import build_question_prompt
from .verifier import (
    evaluate_lhs_tokens,
    format_fraction,
    lhs_to_skeleton,
    parse_rhs_value,
    tokenize_expression,
    OperatorBlanksEquationVerifier,
)


class OperatorBlanksEquationEnv(Env):
    DIFFICULTY_MAP = {
        1: {
            "num_slots": 2,
            "operator_set": ["+", "-"],
            "number_range": (0, 9),
            "parentheses_mode": "none",
            "paren_pairs": 0,
            "max_paren_depth": 0,
            "division_mode": None,
        },
        2: {
            "num_slots": 3,
            "operator_set": ["+", "-"],
            "number_range": (0, 12),
            "parentheses_mode": "none",
            "paren_pairs": 0,
            "max_paren_depth": 0,
            "division_mode": None,
        },
        3: {
            "num_slots": 3,
            "operator_set": ["+", "-"],
            "number_range": (0, 20),
            "parentheses_mode": "given",
            "paren_pairs": 1,
            "max_paren_depth": 1,
            "division_mode": None,
        },
        4: {
            "num_slots": 4,
            "operator_set": ["+", "-"],
            "number_range": (0, 30),
            "parentheses_mode": "given",
            "paren_pairs": 1,
            "max_paren_depth": 1,
            "division_mode": None,
        },
        5: {
            "num_slots": 3,
            "operator_set": ["+", "-", "*"],
            "number_range": (0, 20),
            "parentheses_mode": "given",
            "paren_pairs": 1,
            "max_paren_depth": 1,
            "division_mode": None,
        },
        6: {
            "num_slots": 4,
            "operator_set": ["+", "-", "*"],
            "number_range": (0, 40),
            "parentheses_mode": "given",
            "paren_pairs": 2,
            "max_paren_depth": 2,
            "division_mode": None,
        },
        7: {
            "num_slots": 5,
            "operator_set": ["+", "-", "*"],
            "number_range": (0, 60),
            "parentheses_mode": "given",
            "paren_pairs": 2,
            "max_paren_depth": 2,
            "division_mode": None,
        },
        8: {
            "num_slots": 4,
            "operator_set": ["+", "-", "*", "/"],
            "number_range": (1, 50),
            "parentheses_mode": "given",
            "paren_pairs": 2,
            "max_paren_depth": 2,
            "division_mode": "exact-int",
        },
        9: {
            "num_slots": 5,
            "operator_set": ["+", "-", "*", "/"],
            "number_range": (1, 99),
            "parentheses_mode": "given",
            "paren_pairs": 2,
            "max_paren_depth": 2,
            "division_mode": "exact-int",
        },
        10: {
            "num_slots": 6,
            "operator_set": ["+", "-", "*", "/"],
            "number_range": (1, 200),
            "parentheses_mode": "given",
            "paren_pairs": 3,
            "max_paren_depth": 3,
            "division_mode": "exact-int",
        },
    }

    OVERRIDE_KEYS = {
        "num_slots",
        "operator_set",
        "number_range",
        "parentheses_mode",
        "paren_pairs",
        "max_paren_depth",
        "division_mode",
        "max_abs_rhs",
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="OperatorBlanksEquation", verifier=OperatorBlanksEquationVerifier)
        self._rng = random.Random(seed)

    def generate(
        self,
        num_of_questions: int = 100,
        max_attempts: int = 100,
        difficulty: Optional[int] = 1,
        **kwargs,
    ) -> list[Data]:
        if num_of_questions < 1:
            raise ValueError("num_of_questions must be >= 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

        params, resolved_difficulty = self._resolve_params(difficulty=difficulty, **kwargs)
        generated: list[Data] = []
        for _ in range(num_of_questions):
            sample = None
            for _ in range(max_attempts):
                sample = self._generate_one(params=params, difficulty=resolved_difficulty)
                if sample is not None:
                    break
            if sample is None:
                raise RuntimeError(
                    "Failed to generate a valid question within max_attempts. "
                    "Try a larger max_attempts or easier hyperparameters."
                )
            generated.append(sample)
        return generated

    def extract_answer(self, test_solution: str) -> str:
        return self.verifier.extract_answer(test_solution)

    def _resolve_params(self, difficulty: Optional[int], **overrides) -> tuple[dict, int]:
        unknown = set(overrides.keys()) - self.OVERRIDE_KEYS
        if unknown:
            unknown_keys = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown override parameters: {unknown_keys}")

        infer_difficulty_from_params = False
        if difficulty is None:
            base_difficulty = 1
            infer_difficulty_from_params = True
        elif isinstance(difficulty, int) and 1 <= difficulty <= 10:
            base_difficulty = difficulty
        else:
            raise ValueError("difficulty must be an integer from 1 to 10 or None")

        params = dict(self.DIFFICULTY_MAP[base_difficulty])
        for key, value in overrides.items():
            if value is not None:
                params[key] = value

        self._validate_and_normalize_params(params)
        if infer_difficulty_from_params:
            inferred = self._infer_difficulty(params)
            return params, inferred if inferred is not None else base_difficulty
        return params, base_difficulty

    def _validate_and_normalize_params(self, params: dict) -> None:
        num_slots = params["num_slots"]
        operator_set = params["operator_set"]
        number_range = params["number_range"]
        parentheses_mode = params["parentheses_mode"]
        paren_pairs = params["paren_pairs"]
        max_paren_depth = params["max_paren_depth"]
        division_mode = params.get("division_mode")

        if not isinstance(num_slots, int) or num_slots < 1:
            raise ValueError("num_slots must be an integer >= 1")

        if not isinstance(operator_set, (list, tuple)) or not operator_set:
            raise ValueError("operator_set must be a non-empty list/tuple")
        if any(op not in {"+", "-", "*", "/"} for op in operator_set):
            raise ValueError("operator_set can contain only +, -, *, /")
        params["operator_set"] = list(operator_set)

        if (
            not isinstance(number_range, (tuple, list))
            or len(number_range) != 2
            or not all(isinstance(v, int) for v in number_range)
            or number_range[0] > number_range[1]
        ):
            raise ValueError("number_range must be a tuple/list (low, high) with low <= high")
        params["number_range"] = (int(number_range[0]), int(number_range[1]))

        if parentheses_mode not in {"none", "given"}:
            raise ValueError("parentheses_mode must be 'none' or 'given'")
        if not isinstance(paren_pairs, int) or paren_pairs < 0:
            raise ValueError("paren_pairs must be an integer >= 0")
        if not isinstance(max_paren_depth, int) or max_paren_depth < 0:
            raise ValueError("max_paren_depth must be an integer >= 0")

        if parentheses_mode == "none":
            params["paren_pairs"] = 0
            params["max_paren_depth"] = 0
        elif paren_pairs > 0 and max_paren_depth < 1:
            raise ValueError("max_paren_depth must be >= 1 when paren_pairs > 0")

        if "/" not in params["operator_set"]:
            params["division_mode"] = None
        elif division_mode not in {"exact-int", "rational"}:
            raise ValueError("division_mode must be 'exact-int' or 'rational' when '/' is enabled")

        max_abs_rhs = params.get("max_abs_rhs", 100000)
        if not isinstance(max_abs_rhs, int) or max_abs_rhs < 1:
            raise ValueError("max_abs_rhs must be an integer >= 1")
        params["max_abs_rhs"] = max_abs_rhs

    def _generate_one(self, params: dict, difficulty: int) -> Optional[Data]:
        num_slots = params["num_slots"]
        min_num, max_num = params["number_range"]
        operator_set = params["operator_set"]
        parentheses_mode = params["parentheses_mode"]
        paren_pairs = params["paren_pairs"]
        max_paren_depth = params["max_paren_depth"]
        division_mode = params["division_mode"]
        max_abs_rhs = params["max_abs_rhs"]

        numbers = [self._rng.randint(min_num, max_num) for _ in range(num_slots + 1)]
        operators = [self._rng.choice(operator_set) for _ in range(num_slots)]

        if parentheses_mode == "given":
            intervals = self._sample_parentheses_intervals(
                num_operands=num_slots + 1,
                paren_pairs=paren_pairs,
                max_depth=max_paren_depth,
            )
            if intervals is None:
                return None
        else:
            intervals = []

        solved_lhs_tokens = self._build_lhs_tokens(numbers=numbers, operators=operators, intervals=intervals)
        solved_value = evaluate_lhs_tokens(solved_lhs_tokens, division_mode)
        if solved_value is None:
            return None
        if abs(solved_value) > Fraction(max_abs_rhs, 1):
            return None

        rhs_text = format_fraction(solved_value)
        puzzle_lhs_tokens = self._build_lhs_tokens(
            numbers=numbers,
            operators=["_"] * num_slots,
            intervals=intervals,
        )

        puzzle_lhs_text = self._tokens_to_text(puzzle_lhs_tokens)
        solved_lhs_text = self._tokens_to_text(solved_lhs_tokens)
        puzzle_equation = f"{puzzle_lhs_text} = {rhs_text}"
        answer_equation = f"{solved_lhs_text} = {rhs_text}"

        # Sanity check that our own answer is valid under the same parsing rules.
        parsed_rhs = parse_rhs_value(rhs_text)
        tokenized_lhs = tokenize_expression(solved_lhs_text, allow_equals=False, allow_placeholder=False)
        if parsed_rhs is None or tokenized_lhs is None:
            return None
        if evaluate_lhs_tokens(tokenized_lhs, division_mode) != parsed_rhs:
            return None

        question_text = build_question_prompt(
            puzzle_equation=puzzle_equation,
            config=params,
        )

        puzzle_tokenized = tokenize_expression(
            puzzle_lhs_text, allow_equals=False, allow_placeholder=True
        )
        if puzzle_tokenized is None:
            return None

        metadata = {
            "game": "OperatorBlanksEquation",
            "config": dict(params),
            "numbers": numbers,
            "num_slots": num_slots,
            "operator_set": operator_set,
            "parentheses_mode": parentheses_mode,
            "division_mode": division_mode,
            "puzzle_tokens": lhs_to_skeleton(puzzle_tokenized),
            "puzzle_lhs": puzzle_lhs_text,
            "rhs": rhs_text,
        }

        return Data(
            question=question_text,
            answer=answer_equation,
            difficulty=difficulty,
            metadata=metadata,
        )

    def _sample_parentheses_intervals(
        self, num_operands: int, paren_pairs: int, max_depth: int
    ) -> Optional[list[tuple[int, int]]]:
        if paren_pairs == 0:
            return []
        if num_operands < 2:
            return None

        candidates = [(i, j) for i in range(num_operands - 1) for j in range(i + 1, num_operands)]
        if paren_pairs > len(candidates):
            return None

        for _ in range(300):
            shuffled = candidates[:]
            self._rng.shuffle(shuffled)
            picked: list[tuple[int, int]] = []
            for interval in shuffled:
                if self._interval_compatible(interval, picked):
                    test = picked + [interval]
                    if self._max_depth(test, num_operands) <= max_depth:
                        picked.append(interval)
                    if len(picked) == paren_pairs:
                        return sorted(picked)
        return None

    @staticmethod
    def _interval_compatible(interval: tuple[int, int], chosen: list[tuple[int, int]]) -> bool:
        i, j = interval
        for k, l in chosen:
            if (i, j) == (k, l):
                return False
            crossing = (i < k <= j < l) or (k < i <= l < j)
            if crossing:
                return False
        return True

    @staticmethod
    def _max_depth(intervals: list[tuple[int, int]], num_operands: int) -> int:
        max_depth = 0
        for pos in range(num_operands):
            depth = sum(1 for left, right in intervals if left <= pos <= right)
            max_depth = max(max_depth, depth)
        return max_depth

    @staticmethod
    def _build_lhs_tokens(
        numbers: list[int], operators: list[str], intervals: list[tuple[int, int]]
    ) -> list[str]:
        starts = [0] * len(numbers)
        ends = [0] * len(numbers)
        for left, right in intervals:
            starts[left] += 1
            ends[right] += 1

        tokens: list[str] = []
        for idx, number in enumerate(numbers):
            for _ in range(starts[idx]):
                tokens.append("(")
            tokens.append(str(number))
            for _ in range(ends[idx]):
                tokens.append(")")
            if idx < len(operators):
                tokens.append(operators[idx])
        return tokens

    @staticmethod
    def _tokens_to_text(tokens: list[str]) -> str:
        return " ".join(tokens)

    @classmethod
    def _infer_difficulty(cls, params: dict) -> Optional[int]:
        keys = (
            "num_slots",
            "operator_set",
            "number_range",
            "parentheses_mode",
            "paren_pairs",
            "max_paren_depth",
            "division_mode",
        )
        for diff, cfg in cls.DIFFICULTY_MAP.items():
            if all(params.get(key) == cfg.get(key) for key in keys):
                return diff
        return None
