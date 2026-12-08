"""The AIMD concurrency limit."""

from __future__ import annotations

import pytest

from admitperf.policies import Aimd
from admitperf.sim import Cost, scenario, simulate


def _scrape(inflight: int) -> dict[str, float]:
    return {"vllm:num_requests_running": float(inflight), "vllm:num_requests_waiting": 0.0}


def _aimd(**kw: float) -> Aimd:
    knobs = dict(initial_limit=10, min_limit=2, max_limit=20, backoff_ratio=0.5, timeout_ms=500.0)
    knobs.update(kw)
    return Aimd(**knobs)


def test_it_refuses_at_the_limit_and_admits_below() -> None:
    p = _aimd()
    assert p(_scrape(10), request_id="a").reason == "concurrency_limit"
    assert p(_scrape(9), request_id="b").admitted


def test_a_fast_request_started_half_full_grows_the_limit_by_one() -> None:
    p = _aimd()
    p(_scrape(4), request_id="a")  # 5 in flight with it: half of 10
    p.outcome("a", ttft_ms=100.0)
    assert p.limit == 11


def test_a_fast_request_started_nearly_empty_leaves_the_limit() -> None:
    p = _aimd()
    p(_scrape(1), request_id="a")
    p.outcome("a", ttft_ms=100.0)
    assert p.limit == 10


def test_a_slow_or_dropped_request_backs_off_down_to_the_floor() -> None:
    p = _aimd()
    p(_scrape(0), request_id="a")
    p.outcome("a", ttft_ms=900.0)
    assert p.limit == 5
    for rid in "bcd":
        p(_scrape(0), request_id=rid)
        p.outcome(rid, dropped=True)
    assert p.limit == 2


def test_an_outcome_for_a_request_it_did_not_admit_changes_nothing() -> None:
    p = _aimd()
    p(_scrape(10), request_id="a")  # refused
    p.outcome("a", ttft_ms=900.0)
    p.outcome("never-seen", ttft_ms=900.0)
    assert p.limit == 10


def test_limits_out_of_order_are_an_error() -> None:
    with pytest.raises(ValueError, match="min_limit <= initial_limit"):
        _aimd(initial_limit=30)


def test_in_a_simulated_overload_the_limit_moves_and_the_policy_refuses() -> None:
    arrivals, replicas = scenario("burst", rate=6.0, phase_s=60.0, seed=1)
    p = Aimd(initial_limit=64, min_limit=4, max_limit=256, backoff_ratio=0.9, timeout_ms=1000.0)
    res = simulate(arrivals, p, cost=Cost(kv_tokens=40_000), replicas=replicas)
    s = res.summary()
    assert s["rejected_rate"] > 0
    assert p.limit < 64
