from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from base.data import Data
from operator_blanks_equation import OperatorBlanksEquationEnv
from operator_blanks_equation.test_dataset import OperatorBlanksTestDataset

from .config import EvalConfig

SYSTEM_PROMPT = """Respond in the following format:
<think>
...
</think>
<answer>
...
</answer>
"""


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def build_prompt(tokenizer: AutoTokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{SYSTEM_PROMPT}\n\n{user_prompt}"


def chunked(rows: list[dict], batch_size: int) -> Iterable[list[dict]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


@torch.inference_mode()
def generate_batch(
    *,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    generation_config: GenerationConfig,
) -> list[str]:
    if not prompts:
        return []

    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    input_len = encoded["input_ids"].shape[1]
    output_ids = model.generate(**encoded, generation_config=generation_config)

    generations: list[str] = []
    for idx in range(output_ids.shape[0]):
        gen_ids = output_ids[idx, input_len:]
        generations.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    return generations


def run_evaluation(cfg: EvalConfig) -> dict:
    print("[1/5] Resolving device...", flush=True)
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(device)
    print(f"Using device={device}, dtype={dtype}", flush=True)

    print("[2/5] Loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[3/5] Loading model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, torch_dtype=dtype, trust_remote_code=True
    )
    model.to(device)
    model.eval()

    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=cfg.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    print("[4/5] Evaluating fixed test datasets...", flush=True)
    env = OperatorBlanksEquationEnv(seed=123)
    by_difficulty: dict[str, dict] = {}
    total = 0
    correct_total = 0

    difficulty_iter = tqdm(
        range(1, 11),
        desc="Difficulties",
        disable=cfg.no_progress,
    )

    for difficulty in difficulty_iter:
        dataset = OperatorBlanksTestDataset.from_difficulty(
            difficulty=difficulty, root_dir=cfg.test_root
        )
        limit = cfg.max_samples_per_difficulty
        n = len(dataset) if limit is None else min(len(dataset), limit)
        rows = [dataset[idx] for idx in range(n)]

        correct = 0
        num_batches = (n + cfg.batch_size - 1) // cfg.batch_size if n else 0
        batch_iter = tqdm(
            chunked(rows, cfg.batch_size),
            total=num_batches,
            desc=f"difficulty {difficulty:02d}",
            leave=False,
            disable=cfg.no_progress,
        )
        for batch_rows in batch_iter:
            prompts = [build_prompt(tokenizer, row["prompt"]) for row in batch_rows]
            outputs = generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                generation_config=generation_config,
            )
            for row, generated_text in zip(batch_rows, outputs):
                data_obj = Data.from_json_dict(row["data"])
                if env.verify(data_obj, generated_text):
                    correct += 1

        accuracy = correct / n if n else 0.0
        by_difficulty[str(difficulty)] = {
            "total": n,
            "correct": correct,
            "accuracy": accuracy,
        }
        total += n
        correct_total += correct
        if cfg.no_progress:
            print(
                f"difficulty={difficulty:02d} total={n} "
                f"correct={correct} accuracy={accuracy:.4f}"
            )
        else:
            tqdm.write(
                f"difficulty={difficulty:02d} total={n} "
                f"correct={correct} accuracy={accuracy:.4f}"
            )

    metrics = {
        "model": cfg.model,
        "backend": "transformers",
        "device": device,
        "dtype": str(dtype),
        "max_new_tokens": cfg.max_new_tokens,
        "batch_size": cfg.batch_size,
        "test_root": cfg.test_root,
        "max_samples_per_difficulty": cfg.max_samples_per_difficulty,
        "by_difficulty": by_difficulty,
        "overall": {
            "total": total,
            "correct": correct_total,
            "accuracy": (correct_total / total) if total else 0.0,
        },
    }

    print("[5/5] Saving metrics...", flush=True)
    output_path = Path(cfg.output_path)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metrics to: {output_path}", flush=True)
    print(f"Overall accuracy: {metrics['overall']['accuracy']:.4f}", flush=True)
    return metrics
