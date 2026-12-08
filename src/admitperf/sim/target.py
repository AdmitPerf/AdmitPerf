"""A soft target and a hard deadline for one latency."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    """A soft target and a hard deadline for one latency, in seconds.

    At or under `soft` earns full credit; past `hard` earns none and misses the hard SLO;
    in between, credit falls linearly. `soft == hard` makes it pass or fail.
    """

    soft: float
    hard: float

    def __post_init__(self) -> None:
        if not 0 < self.soft <= self.hard:
            raise ValueError(f"need 0 < soft <= hard, got soft={self.soft}, hard={self.hard}")

    def met(self, x: float) -> bool:
        return x <= self.hard

    def credit(self, x: float) -> float:
        if x <= self.soft:
            return 1.0
        if x > self.hard:
            return 0.0
        return (self.hard - x) / (self.hard - self.soft)
