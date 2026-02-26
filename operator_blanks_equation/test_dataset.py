from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


class OperatorBlanksTestDataset(Dataset):
    """
    Fixed test dataset for one difficulty level.
    Each item is a dict with keys: "prompt", "data".
    """

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.file_path}")
        with self.file_path.open("r", encoding="utf-8") as file_obj:
            self._rows: list[dict[str, Any]] = [
                json.loads(line) for line in file_obj if line.strip()
            ]

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._rows[idx]

    @classmethod
    def from_difficulty(
        cls,
        difficulty: int,
        root_dir: str | Path = "test_datasets/operator_blanks_equation",
    ) -> "OperatorBlanksTestDataset":
        if not isinstance(difficulty, int) or not (1 <= difficulty <= 10):
            raise ValueError("difficulty must be an integer in [1, 10]")
        file_name = f"difficulty_{difficulty:02d}.jsonl"
        return cls(Path(root_dir) / file_name)


def load_all_test_datasets(
    root_dir: str | Path = "test_datasets/operator_blanks_equation",
) -> dict[int, OperatorBlanksTestDataset]:
    return {
        difficulty: OperatorBlanksTestDataset.from_difficulty(
            difficulty=difficulty, root_dir=root_dir
        )
        for difficulty in range(1, 11)
    }
