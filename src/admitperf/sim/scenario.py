"""Workloads that change mid-run, to compare policies that adapt with ones that do not."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence

from admitperf.sim.arrival import Arrival
from admitperf.sim.phase import Phase

Schedule = list[tuple[float, int]]

_MIX = {"critical": 0.1, "standard": 0.6, "batch": 0.3}
_CRITICAL_HEAVY = {"critical": 0.5, "standard": 0.3, "batch": 0.2}


def phased(phases: Sequence[Phase], *, seed: int = 0) -> tuple[list[Arrival], Schedule]:
    """Arrivals for each phase in turn, and the replica schedule to pass to `simulate`.

    Seeded, so every policy in a comparison faces exactly the same requests.
    """
    rng = random.Random(seed)
    out: list[Arrival] = []
    schedule: Schedule = []
    start = 0.0
    for p in phases:
        names, weights = zip(*p.tiers.items(), strict=True)
        if not schedule or schedule[-1][1] != p.replicas:
            schedule.append((start, p.replicas))
        t, end = start, start + p.duration_s
        while p.rate > 0 and (t := t + rng.expovariate(p.rate)) < end:
            tier = rng.choices(names, weights)[0]
            out.append(
                Arrival(f"r{len(out)}", t, rng.randint(*p.prompt), rng.randint(*p.output), tier)
            )
        start = end
    return out, schedule


def curve_phases(
    rates: Sequence[float],
    *,
    bin_s: float = 60.0,
    mean_rate: float = 4.0,
    speedup: float = 1.0,
    prompt: tuple[int, int] = (1024, 8192),
    output: tuple[int, int] = (128, 1024),
    tiers: Mapping[str, float] = _MIX,
) -> list[Phase]:
    """One phase per bin of a measured load shape (`trace.rate_curve`), such as a day
    of the Azure per-minute rate, rescaled to average `mean_rate` requests per second.

    `speedup` shortens each bin: 1440 one-minute bins at `speedup=60` replay a day in
    24 minutes. Only the shape comes from the trace; lengths and tiers are drawn as in
    any phase, so the load over time is the one thing that varies.
    """
    mean = sum(rates) / len(rates) if rates else 0.0
    if mean <= 0:
        raise ValueError("the curve needs at least one bin with arrivals")
    if mean_rate <= 0 or speedup <= 0:
        raise ValueError("mean_rate and speedup must be positive")
    return [Phase(bin_s / speedup, r * mean_rate / mean, prompt, output, tiers) for r in rates]


def _steady(rate: float, d: float) -> list[Phase]:
    return [Phase(2 * d, rate, tiers=_MIX)]


def _tier_mix(rate: float, d: float) -> list[Phase]:
    return [Phase(d, rate, tiers=_MIX), Phase(d, rate, tiers=_CRITICAL_HEAVY)]


def _length_shift(rate: float, d: float) -> list[Phase]:
    # Reasoning traffic arrives: outputs about four times longer at a quarter of the
    # rate, so offered tokens stay comparable and length is what changed.
    return [Phase(d, rate, tiers=_MIX), Phase(d, rate / 4, output=(512, 4096), tiers=_MIX)]


def _burst(rate: float, d: float) -> list[Phase]:
    return [
        Phase(d * 0.75, rate, tiers=_MIX),
        Phase(d * 0.5, rate * 3, tiers=_MIX),
        Phase(d * 0.75, rate, tiers=_MIX),
    ]


def _replica_loss(rate: float, d: float) -> list[Phase]:
    return [Phase(d, rate, tiers=_MIX, replicas=2), Phase(d, rate, tiers=_MIX, replicas=1)]


def _replica_add(rate: float, d: float) -> list[Phase]:
    return [Phase(d, rate, tiers=_MIX, replicas=1), Phase(d, rate, tiers=_MIX, replicas=2)]


#: Name to phases(rate, phase_s). One drift each, at `phase_s` (the burst sits around
#: it), so before and after can be scored apart; `steady` is the control.
SCENARIOS: dict[str, Callable[[float, float], list[Phase]]] = {
    "steady": _steady,
    "tier_mix": _tier_mix,
    "length_shift": _length_shift,
    "burst": _burst,
    "replica_loss": _replica_loss,
    "replica_add": _replica_add,
}


def scenario(
    name: str, *, rate: float = 4.0, phase_s: float = 300.0, seed: int = 0
) -> tuple[list[Arrival], Schedule]:
    """A named drifting workload: its arrivals and replica schedule.

        arrivals, replicas = scenario("replica_loss", seed=1)
        simulate(arrivals, policy, replicas=replicas)

    `rate` is requests per second before the drift.
    """
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; one of {sorted(SCENARIOS)}")
    return phased(SCENARIOS[name](rate, phase_s), seed=seed)
