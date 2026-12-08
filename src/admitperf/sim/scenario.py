"""Workloads that change mid-run, to compare policies that adapt with ones that do not."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence

from admitperf.sim.arrival import Arrival
from admitperf.sim.phase import Phase

Schedule = list[tuple[float, int]]

_MIX = {"critical": 0.1, "standard": 0.6, "batch": 0.3}
_CRITICAL_HEAVY = {"critical": 0.5, "standard": 0.3, "batch": 0.2}


def phased(
    phases: Sequence[Phase], *, seed: int = 0, block_tokens: int = 16
) -> tuple[list[Arrival], Schedule]:
    """Arrivals for each phase in turn, and the replica schedule to pass to `simulate`.

    Seeded, so every policy in a comparison faces exactly the same requests. Session
    turns carry prefix `blocks` of `block_tokens`; pass the same value to `simulate`.
    """
    rng = random.Random(seed)
    out: list[Arrival] = []
    schedule: Schedule = []
    sessions = 0
    start = 0.0
    for p in phases:
        names, weights = zip(*p.tiers.items(), strict=True)
        begin = start if p.at_s is None else p.at_s
        if p.at_s is None and (not schedule or schedule[-1][1] != p.replicas):
            schedule.append((start, p.replicas))
        t, end = begin, begin + p.duration_s
        while p.rate > 0 and (t := t + rng.expovariate(p.rate)) < end:
            tier = rng.choices(names, weights)[0]
            if p.turns[1] == 1:
                out.append(
                    Arrival(f"r{len(out)}", t, rng.randint(*p.prompt), rng.randint(*p.output), tier)
                )
                continue
            sid, base = f"s{sessions}", sessions << 32
            sessions += 1
            context = 0
            for k in range(rng.randint(*p.turns)):
                prompt = context + rng.randint(*p.prompt)
                output = rng.randint(*p.output)
                think = rng.expovariate(1 / p.think_s) if k and p.think_s else 0.0
                blocks = tuple(range(base, base + prompt // block_tokens))
                out.append(Arrival(f"r{len(out)}", t, prompt, output, tier, sid, think, blocks))
                context = prompt + output
        if p.at_s is None:
            start = end
    out.sort(key=lambda a: a.t)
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


def _multi_turn(rate: float, d: float) -> list[Phase]:
    # Chat sessions of 2-8 turns, a few seconds apart. `rate` counts sessions, and
    # each turn's prompt carries the conversation so far.
    return [
        Phase(
            2 * d, rate, prompt=(128, 1024), output=(64, 512), tiers=_MIX, turns=(2, 8), think_s=5.0
        )
    ]


def _agent_surge(rate: float, d: float) -> list[Phase]:
    # From phase_s, coding-agent sessions arrive on top of the one-shot traffic: 5-30
    # quick steps, each adding a tool result to a growing context and producing a short
    # output. Synthetic; `read_copilot` gives the measured shape.
    agents = Phase(
        d,
        rate / 4,
        prompt=(500, 4000),
        output=(32, 256),
        tiers={"standard": 1.0},
        turns=(5, 30),
        think_s=1.0,
        at_s=d,
    )
    return [Phase(2 * d, rate, tiers=_MIX), agents]


#: Name to phases(rate, phase_s). One drift each, at `phase_s` (the burst sits around
#: it), so before and after can be scored apart; `steady` is the control.
SCENARIOS: dict[str, Callable[[float, float], list[Phase]]] = {
    "steady": _steady,
    "tier_mix": _tier_mix,
    "length_shift": _length_shift,
    "burst": _burst,
    "replica_loss": _replica_loss,
    "replica_add": _replica_add,
    "multi_turn": _multi_turn,
    "agent_surge": _agent_surge,
}


def scenario(
    name: str, *, rate: float = 4.0, phase_s: float = 300.0, seed: int = 0, block_tokens: int = 16
) -> tuple[list[Arrival], Schedule]:
    """A named drifting workload: its arrivals and replica schedule.

        arrivals, replicas = scenario("replica_loss", seed=1)
        simulate(arrivals, policy, replicas=replicas)

    `rate` is requests per second before the drift.
    """
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; one of {sorted(SCENARIOS)}")
    return phased(SCENARIOS[name](rate, phase_s), seed=seed, block_tokens=block_tokens)
