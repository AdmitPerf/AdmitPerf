"""A numeric parameter a policy exposes to tuning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Knob:
    """Bounds on one policy parameter, declared on the class.

        class KvThreshold(Policy):
            knobs = {"threshold": Knob(0.0, 1.0)}

    A knob is what a tuner, a sweep or a learner may move, and nothing else is. The
    bounds are part of the policy's contract, not the tuner's: a learner that proposes
    a threshold of 1.4 is refused at install time, in the request path's own process,
    whoever wrote the learner.

    `locked` knobs keep the value they were constructed with. That is how a hard clause
    (a tier's reserved share, a compliance cap) sits beside tunable ones in one policy.
    `optional` allows None, for a limit that is off until someone sets it.
    """

    lo: float
    hi: float
    default: float | None = None
    integer: bool = False
    locked: bool = False
    optional: bool = False
    doc: str = ""

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(f"knob bounds are reversed: lo={self.lo} > hi={self.hi}")

    def check(self, name: str, value: float | None) -> float | None:
        """`value`, normalised, or ValueError naming the knob."""
        if value is None:
            if self.optional:
                return None
            raise ValueError(f"knob {name!r} is required and was given None")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"knob {name!r} must be a number, got {value!r}")
        if not self.lo <= value <= self.hi:
            raise ValueError(f"knob {name!r}={value} is outside [{self.lo}, {self.hi}]")
        if self.integer:
            if value != int(value):
                raise ValueError(f"knob {name!r} must be an integer, got {value}")
            return int(value)
        return float(value)
