"""Drifting workloads and replica changes in the simulator."""

from __future__ import annotations

import pytest

from admitperf.policies import KvThreshold
from admitperf.sim import SCENARIOS, Arrival, Cost, Phase, phased, poisson, scenario, simulate

TIGHT = Cost(kv_tokens=40_000)


def test_every_scenario_is_seeded_and_reproducible() -> None:
    for name in SCENARIOS:
        a, s = scenario(name, rate=2.0, phase_s=60.0, seed=3)
        b, t = scenario(name, rate=2.0, phase_s=60.0, seed=3)
        assert a == b and s == t and a, name


def test_the_drift_is_at_phase_s() -> None:
    arrivals, _ = scenario("length_shift", rate=4.0, phase_s=200.0, seed=0)
    before = [a.output_tokens for a in arrivals if a.t < 200]
    after = [a.output_tokens for a in arrivals if a.t >= 200]
    assert max(before) <= 1024 < max(after)
    assert all(a.t < 400 for a in arrivals)


def test_tier_mix_shifts_toward_critical() -> None:
    arrivals, _ = scenario("tier_mix", rate=8.0, phase_s=200.0, seed=0)

    def share(xs):
        return sum(a.tier == "critical" for a in xs) / len(xs)

    assert (
        share([a for a in arrivals if a.t < 200]) < 0.2 < share([a for a in arrivals if a.t >= 200])
    )


def test_replica_scenarios_carry_their_schedule() -> None:
    assert scenario("replica_loss", phase_s=50.0)[1] == [(0.0, 2), (50.0, 1)]
    assert scenario("replica_add", phase_s=50.0)[1] == [(0.0, 1), (50.0, 2)]
    assert scenario("steady", phase_s=50.0)[1] == [(0.0, 1)]


def test_phase_and_scenario_refuse_nonsense() -> None:
    with pytest.raises(ValueError, match="unknown tiers"):
        Phase(10.0, 1.0, tiers={"gold": 1.0})
    with pytest.raises(ValueError, match="unknown scenario"):
        scenario("nope")
    with pytest.raises(ValueError, match="tier must be"):
        Arrival("r", 0.0, 10, 10, "gold")


def test_two_replicas_serve_more_than_one() -> None:
    load = poisson(300, rate=6.0, seed=1)
    one = simulate(load, KvThreshold(threshold=1.0), cost=TIGHT).summary()
    two = simulate(load, KvThreshold(threshold=1.0), cost=TIGHT, replicas=[(0.0, 2)]).summary()
    assert two["goodput"] > one["goodput"]


def test_losing_a_replica_evicts_and_hurts_after_the_loss() -> None:
    arrivals, sched = phased([Phase(60.0, 5.0, replicas=2), Phase(60.0, 5.0, replicas=1)], seed=2)
    res = simulate(arrivals, KvThreshold(threshold=1.0), cost=TIGHT, replicas=sched)
    assert res.header["replicas"] == [[0.0, 2], [60.0, 1]]
    before, after = res.summary(until=60.0), res.summary(since=60.0)
    assert after["goodput"] < before["goodput"]


def test_summary_reports_goodput_per_tier() -> None:
    arrivals, sched = scenario("steady", rate=2.0, phase_s=30.0, seed=0)
    s = simulate(arrivals, KvThreshold(threshold=0.9), replicas=sched).summary()
    assert set(s["goodput_by_tier"]) <= {"critical", "standard", "batch"}
    assert all(0.0 <= v <= 1.0 for v in s["goodput_by_tier"].values())


def test_the_gateway_sees_tier_and_replicas() -> None:
    from admitperf.sim import Engine
    from admitperf.sim.request import SimRequest

    e = Engine(Cost(), replicas=3)
    m = e.request_metrics(SimRequest(Arrival("r", 0.0, 100, 10, "critical")))
    assert m["admitperf:tier_rank"] == 0.0 and m["admitperf:replicas"] == 3.0
    with pytest.raises(ValueError, match="at least 1"):
        e.replicas = 0


def test_a_running_prompt_mid_prefill_counts_as_committed() -> None:
    from admitperf.sim import Engine
    from admitperf.sim.request import SimRequest

    e = Engine(Cost(kv_tokens=1000))
    r = SimRequest(Arrival("a", 0.0, 600, 10, "standard"), computed=200)
    e.running.append(r)
    m = e.request_metrics(SimRequest(Arrival("b", 0.0, 100, 10, "standard")))
    assert m["admitperf:kv_committed"] == pytest.approx(0.6)
