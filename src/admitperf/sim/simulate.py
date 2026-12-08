"""A trace, a door, an engine."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

from admitperf import __version__
from admitperf.core.policy import Policy
from admitperf.core.verdict import Verdict
from admitperf.sim.arrival import Arrival
from admitperf.sim.cluster import Cluster
from admitperf.sim.cost import Cost
from admitperf.sim.engine import Engine
from admitperf.sim.request import SimRequest
from admitperf.sim.result import SimResult
from admitperf.sim.slo import SLO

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
    replicas: Sequence[tuple[float, int]] = ((0.0, 1),),
    slos: Mapping[str, SLO] | None = None,
    predict: Callable[[Engine | Cluster, SimRequest], Mapping[str, float]] | None = None,
    prefix_cache: bool = False,
    block_tokens: int = 16,
    router: str | None = None,
    abandon_in_engine: bool = False,
) -> SimResult:
    """Replay `arrivals` through `policy` into a simulated engine.

    Each arrival is decided at its arrival time on the engine's metrics as of the last
    completed step, which is what a gateway scraping a real engine sees. Admitted
    requests join the engine queue. A defer comes back after `retry_after_ms` and is
    decided again under the same id; one whose retry would land past `abandon_s` is
    abandoned. A request still unfinished at `horizon_s` is censored. With
    `abandon_in_engine`, a client also gives up on an admitted request with no first
    token `abandon_s` after it arrived, and the engine aborts it, as in the replay runs;
    off by default, so a run without it is unchanged.

    `replicas` is a schedule of `(t, n)`: from time t the engine pools n replicas. A
    drop is replica loss, a rise a replica coming up (it serves from t; model cold
    start by putting t where it would be ready).

    A session's later turns arrive `think_s` after the turn before finishes, so their
    `t_arr` is set during the run. When a turn is refused, abandoned or cannot fit, the
    rest of its session never arrives and is recorded as `session_ended`.
    `prefix_cache` turns on the engine's prefix cache over `Arrival.blocks`.

    With no `router` the replicas are pooled into one engine (`Engine`). With one, each
    replica is its own engine and the router places every admitted request (`Cluster`).

    `slos` gives each request its tier's hard TTFT and TPOT deadlines as request signals
    (`slo_ttft_s`, `slo_tpot_s`), as a gateway would read them from headers. `predict`
    adds what a latency predictor would say about the candidate (`sim.predict.lookahead`).

    Each finished request is reported back through `policy.outcome` with its `ttft_ms`,
    so a policy that learns from outcomes learns during the run. The policy's decision
    log is written as usual, but its `at` is wall-clock time, not simulated time.
    """
    cost = cost or Cost()
    schedule = sorted(replicas)
    if not schedule or schedule[0][0] > 0.0:
        schedule.insert(0, (0.0, 1))
    engine: Engine | Cluster
    if router is None:
        engine = Engine(
            cost,
            rule,
            max_batched_tokens=max_batched_tokens,
            replicas=schedule[0][1],
            prefix_cache=prefix_cache,
            block_tokens=block_tokens,
            abandon_s=abandon_s if abandon_in_engine else None,
        )
    else:
        engine = Cluster(
            cost,
            rule,
            router=router,
            max_batched_tokens=max_batched_tokens,
            replicas=schedule[0][1],
            prefix_cache=prefix_cache,
            block_tokens=block_tokens,
            abandon_s=abandon_s if abandon_in_engine else None,
        )
    changes = schedule[1:]
    reqs = [SimRequest(a) for a in sorted(arrivals, key=lambda a: a.t)]
    last: dict[str, SimRequest] = {}
    nxt: dict[int, SimRequest] = {}
    for r in reqs:
        if (sid := r.arrival.session_id) is not None:
            if sid in last:
                nxt[id(last[sid])] = r
            last[sid] = r
    later = {id(r) for r in nxt.values()}
    door: list[tuple[float, int, SimRequest]] = [
        (r.arrival.t, i, r) for i, r in enumerate(reqs) if id(r) not in later
    ]
    heapq.heapify(door)
    seq = len(reqs)
    horizon = math.inf if horizon_s is None else horizon_s

    def end_session(r: SimRequest) -> None:
        while (f := nxt.get(id(r))) is not None:
            f.status = "session_ended"
            r = f

    while door or not engine.idle:
        if engine.idle:
            engine.now = max(engine.now, door[0][0])
        if engine.now >= horizon:
            break
        while changes and changes[0][0] <= engine.now:
            engine.replicas = changes.pop(0)[1]
        while door and door[0][0] <= engine.now:
            t, _, r = heapq.heappop(door)
            if not engine.fits(r):
                r.status = "error"
                end_session(r)
                continue
            m = engine.request_metrics(r)
            m["admitperf:elapsed_s"] = t - r.arrival.t
            if slos is not None and (slo := slos.get(r.arrival.tier)) is not None:
                if slo.ttft is not None:
                    m["admitperf:slo_ttft_s"] = slo.ttft.hard
                if slo.tpot is not None:
                    m["admitperf:slo_tpot_s"] = slo.tpot.hard
            if predict is not None:
                m.update(predict(engine, r))
            d = policy(m, request_id=r.request_id)
            if d.admitted:
                r.t_send = t
                engine.submit(r)
            elif d.verdict is Verdict.DEFER and d.retry_after_ms:
                again = t + d.retry_after_ms / 1000
                if again - r.arrival.t >= abandon_s:
                    r.status = "abandoned"
                    end_session(r)
                else:
                    heapq.heappush(door, (again, seq, r))
                    seq += 1
            else:
                r.status = "rejected"
                end_session(r)
        if not engine.idle:
            for r in engine.step():
                ttft_ms = None if r.t_first is None else (r.t_first - r.arrival.t) * 1000
                dropped = r.status == "abandoned"
                policy.outcome(r.request_id, ttft_ms=ttft_ms, status=r.status, dropped=dropped)
                if dropped:
                    end_session(r)
                    continue
                if (f := nxt.get(id(r))) is not None and r.t_done is not None:
                    f.arrival = replace(f.arrival, t=r.t_done + f.arrival.think_s)
                    heapq.heappush(door, (f.arrival.t, seq, f))
                    seq += 1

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
        "prefix_cache": prefix_cache,
        "block_tokens": block_tokens if prefix_cache else None,
        "hold_limit_s": hold_limit_s,
        "length_band": None,
        "replicas": [list(c) for c in schedule],
        "router": router,
    }
    return SimResult(header, reqs, abandon_s)
