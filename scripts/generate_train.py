from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from operator_blanks_equation import OperatorBlanksEquationEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate train dataset for OperatorBlanksEquation."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("train_operator_blanks.jsonl"),
        help="Output JSONL file path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for generation and shuffle.",
    )
    parser.add_argument(
        "--rows-per-difficulty",
        type=int,
        default=500,
        help="How many samples to generate for each difficulty (1..10).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=300,
        help="max_attempts passed to env.generate.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rows_per_difficulty < 1:
        raise ValueError("--rows-per-difficulty must be >= 1")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1")

    output_path: Path = args.output
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    env = OperatorBlanksEquationEnv(seed=args.seed)
    rows: list[dict] = []
    per_difficulty_counts: dict[int, int] = {}

    for difficulty in range(1, 11):
        data_list = env.generate(
            num_of_questions=args.rows_per_difficulty,
            difficulty=difficulty,
            max_attempts=args.max_attempts,
        )
        per_difficulty_counts[difficulty] = len(data_list)
        for data in data_list:
            rows.append({"prompt": data.question, "data": data.to_json()})

    random.Random(args.seed).shuffle(rows)

    with output_path.open("w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved: {output_path}")
    print(f"Total rows: {len(rows)}")
    for difficulty in range(1, 11):
        print(f"difficulty={difficulty:02d} rows={per_difficulty_counts[difficulty]}")


if __name__ == "__main__":
    main()
