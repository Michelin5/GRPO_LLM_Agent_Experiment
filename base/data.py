from __future__ import annotations

import json
from typing import Any


class Data:
    """
    Data class for game/corpus.
    """

    def __init__(
        self,
        question: str,
        answer: str,
        difficulty: int = 1,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.question = question
        self.answer = answer
        self.difficulty = difficulty
        self.metadata = metadata
        self.gpt_response = kwargs.get("gpt_response", "")

    def to_json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "difficulty": self.difficulty,
            "metadata": self.metadata,
            "gpt_response": self.gpt_response,
        }

    def to_json_str(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False)

    @classmethod
    def from_json_str(cls, json_str: str) -> "Data":
        json_data = json.loads(json_str)
        return cls(**json_data)

    @classmethod
    def from_json_dict(cls, json_dict: dict[str, Any]) -> "Data":
        instance = cls(**json_dict)
        if "gpt_response" in json_dict:
            instance.gpt_response = json_dict["gpt_response"]
        return instance

    @classmethod
    def from_jsonl_file(cls, file_path: str) -> list["Data"]:
        data_list: list[Data] = []
        with open(file_path, "r", encoding="utf-8") as file_obj:
            for line in file_obj:
                json_data = json.loads(line)
                instance = cls(**json_data)
                if "gpt_response" in json_data:
                    instance.gpt_response = json_data["gpt_response"]
                data_list.append(instance)
        return data_list
