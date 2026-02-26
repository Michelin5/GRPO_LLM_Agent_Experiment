from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class EvalConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    test_root: str = "test_datasets/operator_blanks_equation"
    output_path: str = "baseline_metrics_transformers.json"
    max_samples_per_difficulty: int | None = None
    batch_size: int = 4
    max_new_tokens: int = 128
    device: str = "auto"
    no_progress: bool = False


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser(
        description="Baseline evaluation with transformers on fixed OperatorBlanks test datasets."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=EvalConfig.model,
        help="HF model id or local model directory path",
    )
    parser.add_argument(
        "--test-root",
        type=str,
        default=EvalConfig.test_root,
        help="Directory with difficulty_01.jsonl ... difficulty_10.jsonl",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=EvalConfig.output_path,
        help="Where to save JSON metrics",
    )
    parser.add_argument(
        "--max-samples-per-difficulty",
        type=int,
        default=EvalConfig.max_samples_per_difficulty,
        help="Optional cap for quick smoke tests",
    )
    parser.add_argument("--batch-size", type=int, default=EvalConfig.batch_size)
    parser.add_argument("--max-new-tokens", type=int, default=EvalConfig.max_new_tokens)
    parser.add_argument(
        "--device",
        type=str,
        default=EvalConfig.device,
        choices=["auto", "cuda", "mps", "cpu"],
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    args = parser.parse_args()
    return EvalConfig(
        model=args.model,
        test_root=args.test_root,
        output_path=args.output_path,
        max_samples_per_difficulty=args.max_samples_per_difficulty,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        no_progress=args.no_progress,
    )
