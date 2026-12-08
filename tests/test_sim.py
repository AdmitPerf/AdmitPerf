"""The CPU simulator: step timing, eviction rules, door outcomes, and scoring."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from admitperf.policies import KvThreshold, NoAdmission, QueueDepth
from admitperf.sim import Arrival, Cost, Engine, poisson, read_jsonl, simulate
from admitperf.sim.request import SimRequest

SIM = Path(__file__).resolve().parents[1] / "src" / "admitperf" / "sim"
FLAT = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1000.0, kv_tokens=10_000)
RECORD_KEYS = {
    "schema", "run_id", "arm", "oracle", "request_id", "t_arr", "t_send", "t_first_token",
    "t_done", "prompt_tokens", "output_tokens", "trace_output_tokens", "evictions", "pauses_s",
    "door_wait_s", "first_wait_s", "hold_s", "hold_incl_engine_queue_s", "max_gap_s", "status",
    "tier", "cached_tokens", "queried_tokens",
}  # fmt: skip


def _overload(n: int = 300) -> list[Arrival]:
    return poisson(n, rate=3.0, prompt=(2000, 6000), output=(300, 900), seed=7)


TIGHT = Cost(kv_tokens=60_000)


def test_one_request_alone_takes_prefill_then_one_step_per_token() -> None:
    r = simulate([Arrival("a", 0.0, 500, 10)], NoAdmission(), cost=FLAT).records()[0]
    assert r["t_first_token"] == pytest.approx(0.01 + 0.5)
    assert r["t_done"] == pytest.approx(0.51 + 9 * 0.01)
    assert r["status"] == "ok" and r["evictions"] == 0 and r["pauses_s"] == []


def test_a_long_prompt_is_prefilled_in_chunks() -> None:
    r = simulate(
        [Arrival("a", 0.0, 10_000, 1)],
        NoAdmission(),
        cost=Cost(c0=0.01, c1=0, c2=0, prefill_tps=1000.0, kv_tokens=20_000),
        max_batched_tokens=4096,
    ).records()[0]
    assert r["t_first_token"] == pytest.approx(3 * 0.01 + 10.0)


def _running(*specs: tuple[int, int]) -> Engine:
    e = Engine(FLAT, "vllm")
    for i, (prompt, generated) in enumerate(specs):
        r = SimRequest(Arrival(f"r{i}", 0.0, prompt, 1000))
        r.generated = generated
        e.running.append(r)
    return e


def test_vllm_evicts_the_newest_running_request() -> None:
    e = _running((100, 50), (100, 5), (100, 20))
    assert e.victim().request_id == "r2"


def test_sglang_evicts_the_fewest_decoded_then_the_longest_prompt() -> None:
    e = _running((100, 50), (100, 5), (100, 20))
    e.rule = "sglang"
    assert e.victim().request_id == "r1"
    e = _running((100, 5), (900, 5), (100, 20))
    e.rule = "sglang"
    assert e.victim().request_id == "r1"


def test_two_evictions_without_a_token_between_are_one_pause() -> None:
    r = SimRequest(Arrival("a", 0.0, 10, 10))
    r.emit(1.0)
    r.evict()
    r.evict()
    r.emit(3.0)
    assert r.evictions == 2
    assert r.pauses == [pytest.approx(2.0)]


def test_an_eviction_before_the_first_token_is_no_pause() -> None:
    r = SimRequest(Arrival("a", 0.0, 10, 10))
    r.evict()
    r.emit(3.0)
    assert r.evictions == 1 and r.pauses == []


def test_ample_kv_means_no_evictions() -> None:
    res = simulate(poisson(100, rate=0.3, seed=1), NoAdmission())
    assert all(r["status"] == "ok" and r["evictions"] == 0 for r in res.records())


def test_overload_evicts_and_the_pauses_are_in_the_hold() -> None:
    recs = simulate(_overload(), NoAdmission(), cost=TIGHT).records()
    evicted = [r for r in recs if r["pauses_s"]]
    assert evicted
    for r in recs:
        if r["status"] == "ok":
            assert r["hold_incl_engine_queue_s"] == pytest.approx(
                r["first_wait_s"] + sum(r["pauses_s"])
            )
            assert r["door_wait_s"] == 0.0


def test_a_kv_threshold_trades_rejections_for_fewer_evictions() -> None:
    base = simulate(_overload(), NoAdmission(), cost=TIGHT).summary()
    gated = simulate(_overload(), KvThreshold(threshold=0.7), cost=TIGHT).summary()
    assert base["rejected_rate"] == 0.0
    assert gated["rejected_rate"] > 0.0
    assert gated["evictions_per_request"] < base["evictions_per_request"]


def test_a_defer_past_the_limit_is_abandoned_and_scored_at_the_limit() -> None:
    res = simulate(_overload(), QueueDepth(max_waiting=0, retry_after_ms=2000), cost=TIGHT)
    abandoned = [r for r in res.records() if r["status"] == "abandoned"]
    assert abandoned
    assert all(r["hold_s"] == 30.0 and r["hold_incl_engine_queue_s"] == 30.0 for r in abandoned)
    assert any(r["door_wait_s"] > 0 for r in res.records() if r["status"] == "ok")


def test_unfinished_requests_at_the_horizon_are_censored() -> None:
    res = simulate(_overload(), NoAdmission(), cost=TIGHT, horizon_s=20.0)
    s = res.summary()
    assert s["censored"] > 0
    assert s["censored_rate"] == pytest.approx(s["censored"] / s["requests"])


def test_the_same_trace_gives_the_same_records() -> None:
    a = simulate(_overload(), NoAdmission(), cost=TIGHT, rule="sglang").records()
    b = simulate(_overload(), NoAdmission(), cost=TIGHT, rule="sglang").records()
    assert a == b


def test_records_carry_exactly_the_schema_fields() -> None:
    res = simulate(_overload(50), NoAdmission(), cost=TIGHT)
    assert all(set(r) == RECORD_KEYS for r in res.records())
    assert res.header["schema"] == "admitperf.run/1"
    assert res.header["kv_cap_tokens"] == 60_000


def test_a_request_bigger_than_the_cache_is_an_error_not_a_hang() -> None:
    res = simulate([Arrival("a", 0.0, 9_000, 2_000)], NoAdmission(), cost=FLAT)
    assert res.records()[0]["status"] == "error"


def test_cost_reads_fitted_constants(tmp_path: Path) -> None:
    p = tmp_path / "cost.json"
    c = {"C0": 0.01, "C1": 1e-5, "C2": 1e-8, "PF": 9000, "kv_tokens": 150000}
    p.write_text(json.dumps({"schema": "admitperf.cost/1", "constants": c}))
    cost = Cost.from_json(p)
    assert cost.kv_tokens == 150_000 and cost.prefill_tps == 9000.0
    p.write_text(json.dumps({"schema": "other", "constants": c}))
    with pytest.raises(ValueError):
        Cost.from_json(p)


def test_traces_read_from_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    p.write_text('{"t_arr": 1.5, "prompt_tokens": 10, "output_tokens": 3}\n\n')
    assert read_jsonl(p) == [Arrival("r0", 1.5, 10, 3)]


def test_the_simulator_imports_only_the_standard_library() -> None:
    stdlib = set(sys.stdlib_module_names)
    for py in SIM.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else []
            )
            for m in mods:
                assert m.split(".")[0] in stdlib | {"admitperf", "__future__"}, f"{py}: {m}"
