from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from operator_blanks_equation import OperatorBlanksEquationEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fixed test datasets by difficulty for OperatorBlanksEquation."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("test_datasets/operator_blanks_equation"),
        help="Directory for difficulty_01..10.jsonl and manifest.json",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed for deterministic generation.",
    )
    parser.add_argument(
        "--samples-per-difficulty",
        type=int,
        default=200,
        help="Number of rows for each difficulty (1..10).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=400,
        help="max_attempts passed to env.generate.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing difficulty files/manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_difficulty < 1:
        raise ValueError("--samples-per-difficulty must be >= 1")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be >= 1")

    root_dir: Path = args.output_dir
    root_dir.mkdir(parents=True, exist_ok=True)

    target_files = [root_dir / f"difficulty_{difficulty:02d}.jsonl" for difficulty in range(1, 11)]
    target_files.append(root_dir / "manifest.json")
    if not args.overwrite:
        existing = [path for path in target_files if path.exists()]
        if existing:
            joined = "\n".join(str(path) for path in existing)
            raise FileExistsError(
                "Some output files already exist. Use --overwrite to replace them:\n" + joined
            )

    env = OperatorBlanksEquationEnv(seed=args.seed)
    manifest: dict = {
        "game": "OperatorBlanksEquation",
        "seed": args.seed,
        "samples_per_difficulty": args.samples_per_difficulty,
        "difficulties": {},
    }

    for difficulty in range(1, 11):
        file_name = f"difficulty_{difficulty:02d}.jsonl"
        file_path = root_dir / file_name

        data_list = env.generate(
            num_of_questions=args.samples_per_difficulty,
            difficulty=difficulty,
            max_attempts=args.max_attempts,
        )
        with file_path.open("w", encoding="utf-8") as file_obj:
            for data in data_list:
                row = {"prompt": data.question, "data": data.to_json()}
                file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")

        all_gold_verify_ok = all(
            env.verify(data, f"<answer>\n{data.answer}\n</answer>") for data in data_list
        )
        manifest["difficulties"][str(difficulty)] = {
            "file": file_name,
            "rows": len(data_list),
            "all_gold_verify_ok": all_gold_verify_ok,
        }
        print(
            f"difficulty={difficulty:02d} rows={len(data_list)} "
            f"verify_gold_ok={all_gold_verify_ok}"
        )

    manifest_path = root_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved: {manifest_path}")


if __name__ == "__main__":
    main()
