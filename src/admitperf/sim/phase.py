"""One stretch of a drifting workload."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from admitperf.sim.arrival import TIERS


@dataclass(frozen=True)
class Phase:
    """`duration_s` of Poisson arrivals at `rate`, lengths uniform in the ranges, tiers
    drawn from `tiers` (name to weight), and `replicas` serving from the phase's start.
    A `rate` of 0 is a quiet stretch with no arrivals.

    A drifting workload is a list of these. What differs between two phases is the
    drift; everything else is held fixed, so the change is the only cause.

    With `turns` above one, each arrival starts a session of that many turns (drawn
    uniformly). Each turn adds a new message drawn from `prompt` to the session's
    context so far, which is every earlier prompt and output, so its prompt shares the
    whole context as cached prefix. A turn arrives an exponential think time, of mean
    `think_s`, after the one before finishes. `rate` then counts sessions.

    A phase with `at_s` runs alongside the others from that time, on top of them,
    instead of after the one before; it does not change the replica count.
    """

    duration_s: float
    rate: float
    prompt: tuple[int, int] = (1024, 8192)
    output: tuple[int, int] = (128, 1024)
    tiers: Mapping[str, float] = field(default_factory=lambda: {"standard": 1.0})
    replicas: int = 1
    turns: tuple[int, int] = (1, 1)
    think_s: float = 0.0
    at_s: float | None = None

    def __post_init__(self) -> None:
        if self.duration_s <= 0 or self.rate < 0:
            raise ValueError("a phase needs a positive duration and a rate of at least 0")
        unknown = set(self.tiers) - set(TIERS)
        if unknown:
            raise ValueError(f"unknown tiers {sorted(unknown)}; use {sorted(TIERS)}")
        if self.replicas < 1:
            raise ValueError(f"replicas must be at least 1, got {self.replicas}")
        if not 1 <= self.turns[0] <= self.turns[1]:
            raise ValueError(f"turns must be a range starting at 1 or more, got {self.turns}")
        if self.think_s < 0 or (self.at_s is not None and self.at_s < 0):
            raise ValueError("think_s and at_s must be at least 0")
