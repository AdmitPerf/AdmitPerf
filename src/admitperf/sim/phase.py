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
    """

    duration_s: float
    rate: float
    prompt: tuple[int, int] = (1024, 8192)
    output: tuple[int, int] = (128, 1024)
    tiers: Mapping[str, float] = field(default_factory=lambda: {"standard": 1.0})
    replicas: int = 1

    def __post_init__(self) -> None:
        if self.duration_s <= 0 or self.rate < 0:
            raise ValueError("a phase needs a positive duration and a rate of at least 0")
        unknown = set(self.tiers) - set(TIERS)
        if unknown:
            raise ValueError(f"unknown tiers {sorted(unknown)}; use {sorted(TIERS)}")
        if self.replicas < 1:
            raise ValueError(f"replicas must be at least 1, got {self.replicas}")
