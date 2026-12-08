"""A soft target and a hard deadline for one latency."""

from __future__ import annotations

from dataclasses import dataclass

#: Latencies are differences of simulator timestamps, so rounding can push one that is
#: exactly on a deadline just past it.
_EPS = 1e-9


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
        return x <= self.hard + _EPS

    def credit(self, x: float) -> float:
        if x <= self.soft + _EPS:
            return 1.0
        if x > self.hard + _EPS:
            return 0.0
        return max(0.0, (self.hard - x) / (self.hard - self.soft))
