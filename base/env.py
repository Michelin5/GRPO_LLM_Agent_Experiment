from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Type

from .data import Data
from .verifier import Verifier


class Env(ABC):
    """
    Base class for game.
    """

    def __init__(self, name: str, verifier: Type[Verifier]) -> None:
        self.name = name
        self.verifier = verifier()

    @abstractmethod
    def generate(
        self,
        num_of_questions: int = 100,
        max_attempts: int = 100,
        difficulty: Optional[int] = 1,
    ) -> list[Data]:
        """
        Generate game questions and answers.
        """
        raise NotImplementedError("Game.generate() is not implemented")

    def verify(self, data: Data, test_solution: str) -> bool:
        """
        Verify whether the test solution is consistent with the answer of the game data.
        """
        return self.verifier.verify(data, test_solution)

    @abstractmethod
    def extract_answer(self, test_solution: str) -> str:
        """
        Extract the answer from the test solution.
        """
        raise NotImplementedError("Game.extract_answer() is not implemented")
