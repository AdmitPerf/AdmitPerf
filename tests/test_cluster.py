"""Per-replica routing in the simulator, against hand-computed cases."""

from __future__ import annotations

import pytest

from admitperf.policies import NoAdmission
from admitperf.sim import Arrival, Cluster, Cost, poisson, simulate
from admitperf.sim.request import SimRequest

#: Step time 0.01 s plus 1 ms per prefill token.
FLAT = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1000.0, kv_tokens=10_000)

#: One long prompt and two short ones, all at t=0.
MIX = [
    Arrival("long", 0.0, 2000, 1),
    Arrival("a", 0.0, 100, 1),
    Arrival("b", 0.0, 100, 1),
]


def _ttft(router: str, arrivals: list[Arrival] = MIX, **kw: object) -> dict[str, float]:
    res = simulate(arrivals, NoAdmission(), cost=FLAT, replicas=((0.0, 2),), router=router, **kw)  # type: ignore[arg-type]
    return {r["request_id"]: r["t_first_token"] - r["t_arr"] for r in res.records()}


def test_round_robin_puts_a_short_request_behind_the_long_one() -> None:
    """long and b share replica 0: one step prefilling 2100 tokens, 0.01 + 2.1 s.
    a is alone on replica 1: 0.01 + 0.1 s."""
    t = _ttft("round_robin")
    assert t["long"] == pytest.approx(2.11) and t["b"] == pytest.approx(2.11)
    assert t["a"] == pytest.approx(0.11)


def test_least_loaded_puts_both_short_requests_on_the_idle_replica() -> None:
    """a and b share replica 1: one step prefilling 200 tokens, 0.01 + 0.2 s."""
    t = _ttft("least_loaded")
    assert t["long"] == pytest.approx(2.01)
    assert t["a"] == pytest.approx(0.21) and t["b"] == pytest.approx(0.21)


def test_the_prefix_router_sends_a_turn_back_to_the_replica_holding_its_prefix() -> None:
    """t1 runs on replica 0 and leaves blocks 1-3 cached there. When t2 arrives,
    replica 0 is busy with `x` and replica 1 is idle, so least_loaded picks replica 1
    and prefills all 500 tokens, while prefix picks replica 0 and prefills 200."""
    arrivals = [
        Arrival("t1", 0.0, 300, 2, session_id="s", blocks=(1, 2, 3)),
        Arrival("t2", 0.0, 500, 2, session_id="s", think_s=1.0, blocks=(1, 2, 3, 4, 5)),
        Arrival("x", 1.0, 100, 2000),
    ]
    kw = {"prefix_cache": True, "block_tokens": 100}
    res = {
        router: simulate(
            arrivals, NoAdmission(), cost=FLAT, replicas=((0.0, 2),), router=router, **kw
        )  # type: ignore[arg-type]
        for router in ("least_loaded", "prefix")
    }
    cached = {k: {r["request_id"]: r["cached_tokens"] for r in v.records()} for k, v in res.items()}
    assert cached["least_loaded"]["t2"] == 0
    assert cached["prefix"]["t2"] == 300


def test_losing_a_replica_routes_its_requests_to_the_rest() -> None:
    c = Cluster(FLAT, replicas=2, router="round_robin")
    reqs = [SimRequest(Arrival(f"r{i}", 0.0, 100, 50)) for i in range(4)]
    for r in reqs:
        r.t_send = 0.0
        c.submit(r)
    c.step()
    c.step()
    c.replicas = 1
    assert len(c.engines[0].waiting) + len(c.engines[0].running) == 4
    assert c.preemptions == 2
    while not c.idle:
        c.step()
    assert all(r.finished for r in reqs)


def test_one_routed_replica_matches_the_pooled_engine() -> None:
    arrivals = poisson(120, rate=2.0, prompt=(200, 2000), output=(20, 200), seed=4)
    pooled = simulate(arrivals, NoAdmission(), cost=FLAT).records()
    routed = simulate(arrivals, NoAdmission(), cost=FLAT, router="least_loaded").records()
    assert [r["t_done"] for r in routed] == pytest.approx([r["t_done"] for r in pooled])


def test_an_unknown_router_is_refused() -> None:
    with pytest.raises(ValueError, match="router"):
        Cluster(FLAT, router="random")
