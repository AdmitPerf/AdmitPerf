"""What one request's outcome is worth."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Reward:
    """Per request. Served within the SLO beats refused early beats admitted-then-failed:
    a late failure spent GPU time and still disappointed the client."""

    good: float = 1.0
    bad: float = -1.0
    refused: float = -0.1

    def of(self, good: bool) -> float:
        return self.good if good else self.bad
