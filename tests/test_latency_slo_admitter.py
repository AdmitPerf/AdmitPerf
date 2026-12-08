"""The port of llm-d's latency-slo-admitter."""

from __future__ import annotations

from admitperf.policies import LatencySloAdmitter
from admitperf.sim import DEFAULT_SLOS, Arrival, Cost, Engine, lookahead, scenario, simulate
from admitperf.sim.request import SimRequest

#: Sheddable, with SLOs, a prediction that misses them, a busy and warm engine.
BUSY = {
    "admitperf:tier_rank": 2.0,
    "admitperf:slo_ttft_s": 1.0,
    "admitperf:slo_tpot_s": 0.05,
    "admitperf:elapsed_s": 0.0,
    "admitperf:predicted_ttft_s": 3.0,
    "admitperf:predicted_tpot_s": 0.02,
    "vllm:num_requests_running": 8.0,
    "vllm:num_requests_waiting": 4.0,
    "vllm:kv_cache_usage_perc": 0.6,
}


def _p(**kw: object) -> LatencySloAdmitter:
    return LatencySloAdmitter(sheddable_rank=2, cold_kv=0.02, buffer=1.0, **kw)


def _with(**changes: float) -> dict[str, float]:
    return {**BUSY, **{f"admitperf:{k}": v for k, v in changes.items()}}


def test_a_sheddable_request_no_engine_can_serve_in_time_is_refused() -> None:
    assert _p()(BUSY, request_id="r").reason == "deadline_infeasible"


def test_each_escape_admits() -> None:
    p = _p()
    assert p(_with(tier_rank=1.0), request_id="not-sheddable").admitted
    assert p(_with(predicted_ttft_s=0.5), request_id="valid").admitted
    idle = dict(BUSY, **{"vllm:num_requests_running": 0.0, "vllm:num_requests_waiting": 0.0})
    assert p(idle, request_id="idle").admitted
    cold = dict(BUSY, **{"vllm:kv_cache_usage_perc": 0.01})
    assert p(cold, request_id="cold").admitted


def test_no_slo_or_no_prediction_fails_open() -> None:
    p = _p()
    no_slo = {k: v for k, v in BUSY.items() if "slo" not in k}
    assert p(no_slo, request_id="a").admitted
    no_pred = {k: v for k, v in BUSY.items() if "predicted" not in k}
    assert p(no_pred, request_id="b").admitted


def test_time_already_waited_counts_against_ttft() -> None:
    m = _with(predicted_ttft_s=0.5, elapsed_s=0.6)
    assert _p()(m, request_id="r").reason == "deadline_infeasible"


def test_tpot_counts_only_when_streaming() -> None:
    m = _with(predicted_ttft_s=0.5, predicted_tpot_s=0.08)
    assert _p()(m, request_id="a").reason == "deadline_infeasible"
    assert _p(streaming=False)(m, request_id="b").admitted


def test_a_ttft_slo_with_no_room_is_invalid_even_when_only_tpot_is_set() -> None:
    """llm-d's `validatePrediction` computes TTFT headroom as `0 - elapsed - ttft` when
    no TTFT SLO is set, so a TPOT-only request never has a valid prediction."""
    m = _with(slo_ttft_s=0.0, predicted_tpot_s=0.01)
    assert _p()(m, request_id="r").reason == "deadline_infeasible"


def test_lookahead_predicts_more_wait_behind_a_queue() -> None:
    e = Engine(Cost(kv_tokens=40_000))
    r = SimRequest(Arrival("me", 0.0, 500, 20, "standard"))
    empty = lookahead(e, r)
    for i in range(20):
        e.submit(SimRequest(Arrival(f"q{i}", 0.0, 2000, 50, "standard")))
    queued = lookahead(e, r)
    assert queued["admitperf:predicted_ttft_s"] > empty["admitperf:predicted_ttft_s"] > 0
    assert e.waiting and r.t_first is None  # the engine and the request are untouched


def test_in_a_simulated_overload_it_sheds_only_sheddable_tiers() -> None:
    arrivals, replicas = scenario("tier_mix", rate=4.0, phase_s=10.0, seed=2)
    p = LatencySloAdmitter(sheddable_rank=1, cold_kv=0.02, buffer=1.0)
    res = simulate(
        arrivals,
        p,
        cost=Cost(kv_tokens=40_000),
        replicas=replicas,
        slos=DEFAULT_SLOS,
        predict=lookahead,
    )
    by_tier = res.summary()["slo_by_tier"]
    assert by_tier["standard"]["admitted"] < by_tier["standard"]["requests"]
    assert by_tier["critical"]["admitted"] == by_tier["critical"]["requests"]
