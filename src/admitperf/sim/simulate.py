"""A trace, a door, an engine."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

from admitperf import __version__
from admitperf.core.policy import Policy
from admitperf.core.verdict import Verdict
from admitperf.sim.arrival import Arrival
from admitperf.sim.cost import Cost
from admitperf.sim.engine import Engine
from admitperf.sim.request import SimRequest
from admitperf.sim.result import SimResult

RUN_SCHEMA = "admitperf.run/1"


def simulate(
    arrivals: Iterable[Arrival],
    policy: Policy,
    *,
    cost: Cost | None = None,
    rule: str = "vllm",
    abandon_s: float = 30.0,
    hold_limit_s: float = 5.0,
    horizon_s: float | None = None,
    run_id: str = "sim",
    arm: str | None = None,
    trace: str = "synthetic",
    seed: int | None = None,
    max_batched_tokens: int = 8192,
) -> SimResult:
    """Replay `arrivals` through `policy` into a simulated engine.

    Each arrival is decided at its arrival time on the engine's metrics as of the last
    completed step, which is what a gateway scraping a real engine sees. Admitted
    requests join the engine queue. A defer comes back after `retry_after_ms` and is
    decided again under the same id; one whose retry would land past `abandon_s` is
    abandoned. A request still unfinished at `horizon_s` is censored.

    The policy's decision log is written as usual, but its `at` is wall-clock time,
    not simulated time.
    """
    cost = cost or Cost()
    engine = Engine(cost, rule, max_batched_tokens=max_batched_tokens)
    reqs = [SimRequest(a) for a in sorted(arrivals, key=lambda a: a.t)]
    door: list[tuple[float, int, SimRequest]] = [(r.arrival.t, i, r) for i, r in enumerate(reqs)]
    heapq.heapify(door)
    seq = len(reqs)
    horizon = math.inf if horizon_s is None else horizon_s

    while door or not engine.idle:
        if engine.idle:
            engine.now = max(engine.now, door[0][0])
        if engine.now >= horizon:
            break
        while door and door[0][0] <= engine.now:
            t, _, r = heapq.heappop(door)
            if not engine.fits(r):
                r.status = "error"
                continue
            d = policy(engine.metrics(), request_id=r.request_id)
            if d.admitted:
                r.t_send = t
                engine.submit(r)
            elif d.verdict is Verdict.DEFER and d.retry_after_ms:
                again = t + d.retry_after_ms / 1000
                if again - r.arrival.t >= abandon_s:
                    r.status = "abandoned"
                else:
                    heapq.heappush(door, (again, seq, r))
                    seq += 1
            else:
                r.status = "rejected"
        if not engine.idle:
            engine.step()

    for r in reqs:
        if r.status == "ok" and r.t_done is None:
            r.status = "censored"

    header = {
        "schema": RUN_SCHEMA,
        "run_id": run_id,
        "arm": arm or policy.name,
        "engine": f"admitperf-sim/{rule}",
        "engine_version": __version__,
        "model": None,
        "gpu": None,
        "cost": cost.source,
        "kv_cap_tokens": cost.kv_tokens,
        "load_x": None,
        "seed": seed,
        "trace": trace,
        "prefix_cache": False,
        "hold_limit_s": hold_limit_s,
        "length_band": None,
    }
    return SimResult(header, reqs, abandon_s)
