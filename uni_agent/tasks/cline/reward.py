"""Score partial and full CI results for a repository-editing episode."""

from typing import Literal

from pydantic import BaseModel


class Check(BaseModel):
    status: Literal["pass", "fail", "timeout", "error", "skipped", "unresolved"]

    def score(self, weight: float) -> float:
        multiplier = {"pass": 1, "fail": -1, "timeout": -0.7, "error": -0.7}
        return weight * multiplier.get(self.status, 0)


class CIResult(BaseModel):
    partial: Check
    full: Check

    def reward(self) -> float:
        return max(-1.0, self.partial.score(1.0) + self.full.score(0.5))
