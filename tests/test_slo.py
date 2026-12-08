"""Per-tier hard and soft SLO scoring."""

from __future__ import annotations

import pytest

from admitperf.policies import KvThreshold
from admitperf.sim import DEFAULT_SLOS, SLO, Arrival, Cost, SimResult, Target, scenario, simulate
from admitperf.sim.request import SimRequest

CRIT = SLO(ttft=Target(0.5, 1.0), tpot=Target(0.1, 0.2))


def _done(rid: str, tier: str, ttft: float, tpot: float, out: int = 11) -> SimRequest:
    a = Arrival(rid, 0.0, 100, out, tier)
    return SimRequest(
        a, t_send=0.0, t_first=ttft, t_done=ttft + tpot * (out - 1), generated=out, status="ok"
    )


def _result(reqs: list[SimRequest]) -> SimResult:
    header = {"run_id": "t", "arm": "t", "hold_limit_s": 5.0}
    return SimResult(header, reqs, abandon_s=30.0)


def test_credit_is_full_at_soft_none_past_hard_and_linear_between() -> None:
    t = Target(1.0, 3.0)
    assert [t.credit(x) for x in (0.5, 1.0, 2.0, 3.0, 3.1)] == [1.0, 1.0, 0.5, 0.0, 0.0]
    assert t.met(3.0) and not t.met(3.1)
    step = Target(2.0, 2.0)
    assert (step.credit(2.0), step.credit(2.01)) == (1.0, 0.0)


def test_a_latency_on_the_deadline_meets_it_whatever_the_arrival_time() -> None:
    t = Target(0.45, 0.9)
    for arrival in (0.1, 0.2, 0.7, 3.3, 100.1, 86_400.3):
        x = (arrival + 0.9) - arrival
        assert t.met(x) and t.credit(x) == pytest.approx(0.0, abs=1e-6), arrival
        y = (arrival + 0.45) - arrival
        assert t.credit(y) == 1.0, arrival


def test_a_target_refuses_nonsense() -> None:
    with pytest.raises(ValueError, match="soft <= hard"):
        Target(2.0, 1.0)
    with pytest.raises(ValueError, match="soft <= hard"):
        Target(0.0, 1.0)


def test_a_small_trace_scores_as_by_hand() -> None:
    reqs = [
        _done("fast", "critical", 0.2, 0.05),  # met, credit 1
        _done("late", "critical", 0.75, 0.05),  # met, ttft credit 0.5
        _done("slow_tokens", "critical", 0.2, 0.175),  # met, tpot credit 0.25
        _done("missed", "critical", 1.2, 0.05),  # admitted, missed: wasted
        SimRequest(Arrival("refused", 0.0, 100, 11, "critical"), status="rejected"),
    ]
    s = _result(reqs).summary(slos={"critical": CRIT})["slo_by_tier"]["critical"]
    assert s["requests"] == 5 and s["admitted"] == 4
    assert s["hard_goodput"] == pytest.approx(3 / 5)
    assert s["soft_goodput"] == pytest.approx((1 + 0.5 + 0.25) / 5)
    assert s["precision"] == pytest.approx(3 / 4)
    assert s["wasted_rate"] == pytest.approx(1 / 5)


def test_a_tier_with_nothing_admitted_has_no_precision() -> None:
    reqs = [SimRequest(Arrival("r", 0.0, 100, 11, "standard"), status="rejected")]
    s = _result(reqs).summary()["slo_by_tier"]["standard"]
    assert s["precision"] is None and s["hard_goodput"] == 0.0 and s["wasted_rate"] == 0.0


def test_end_to_end_deadline_is_pass_or_fail() -> None:
    slos = {"batch": SLO(e2e=Target(10.0, 10.0))}
    on_time = _done("a", "batch", 1.0, 0.9)  # done at 10.0
    late = _done("b", "batch", 1.0, 1.0)  # done at 11.0
    s = _result([on_time, late]).summary(slos=slos)["slo_by_tier"]["batch"]
    assert s["hard_goodput"] == 0.5 and s["soft_goodput"] == 0.5


def test_a_tier_without_an_slo_is_an_error() -> None:
    with pytest.raises(ValueError, match="no SLO for tier"):
        _result([_done("r", "batch", 0.1, 0.01)]).summary(slos={"critical": CRIT})


def test_a_simulated_run_scores_every_tier_and_soft_never_beats_hard() -> None:
    arrivals, replicas = scenario("tier_mix", rate=6.0, phase_s=60.0, seed=2)
    res = simulate(
        arrivals, KvThreshold(threshold=0.8), cost=Cost(kv_tokens=40_000), replicas=replicas
    )
    s = res.summary()
    assert set(s["slo_by_tier"]) == {a.tier for a in arrivals}
    assert set(s["slos"]) == set(DEFAULT_SLOS)
    for tier in s["slo_by_tier"].values():
        assert 0.0 <= tier["soft_goodput"] <= tier["hard_goodput"] <= 1.0


def test_a_censored_request_is_left_out_of_the_wasted_rate() -> None:
    reqs = [
        _done("missed", "critical", 1.2, 0.05),
        SimRequest(Arrival("open", 0.0, 100, 11, "critical"), t_send=0.0, status="censored"),
    ]
    s = _result(reqs).summary(slos={"critical": CRIT})["slo_by_tier"]["critical"]
    assert s["hard_goodput"] == 0.0 and s["wasted_rate"] == 1.0
