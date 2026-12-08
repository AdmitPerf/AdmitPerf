"""The Mooncake and Copilot loaders, on fixtures, and the session scenarios."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from admitperf.policies import NoAdmission
from admitperf.sim import (
    MOONCAKE_BLOCK_TOKENS,
    Cost,
    read_copilot,
    read_mooncake,
    scenario,
    simulate,
)

#: Prefill fast enough that each fixture's first request finishes before the next.
FAST = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=10_000.0, kv_tokens=100_000)


def test_mooncake_keeps_its_hashes_as_prefix_blocks(tmp_path: Path) -> None:
    rows = [
        {"timestamp": 27482, "input_length": 6955, "output_length": 52, "hash_ids": [46, 47, 48]},
        {"timestamp": 30535, "input_length": 6472, "output_length": 26, "hash_ids": [46, 47, 9]},
        {"timestamp": 31000, "input_length": 100, "output_length": 0, "hash_ids": [1]},
    ]
    f = tmp_path / "conversation_trace.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    a = read_mooncake(f)
    assert [x.t for x in a] == pytest.approx([0.0, 3.053])
    assert a[1].blocks == (46, 47, 9) and a[1].prompt_tokens == 6472
    res = simulate(
        a, NoAdmission(), cost=FAST, prefix_cache=True, block_tokens=MOONCAKE_BLOCK_TOKENS
    )
    assert res.records()[1]["cached_tokens"] == 2 * 512


def _call(end: str, ms: float, prompt: int, completion: int, cached: int, ok: bool = True) -> dict:
    return {
        "timestamp": end,
        "duration_ms": ms,
        "result": "Success" if ok else "Error",
        "tokens": {"prompt": prompt, "completion": completion, "cached": cached},
    }


def _shard(tmp_path: Path) -> Path:
    sessions = [
        {
            "session_id": "a",
            "turns": [
                {
                    "llm_calls": [
                        _call("2026-06-03T10:00:02.500000000Z", 2500, 1000, 50, 0),
                        _call("2026-06-03T10:00:05.000000000Z", 1000, 1200, 40, 960),
                        _call("2026-06-03T10:00:06.000000000Z", 100, 1300, 40, 1200, ok=False),
                    ]
                }
            ],
        },
        {
            "session_id": "b",
            "turns": [{"llm_calls": [_call("2026-06-03T10:00:01Z", 500, 64, 8, 0)]}],
        },
    ]
    d = tmp_path / "date=2026-06-03"
    d.mkdir()
    with gzip.open(d / "shard-0000.jsonl.gz", "wt") as f:
        f.write("\n".join(json.dumps(s) for s in sessions))
    return d


def test_copilot_turns_follow_their_call_times_and_share_their_session_prefix(
    tmp_path: Path,
) -> None:
    """Session a: call 0 runs 10:00:00.0-02.5, call 1 runs 04.0-05.0 (1.5 s think).
    The failed call is dropped. Call 1's 75 blocks of 16 start with call 0's 62."""
    a = {x.request_id: x for x in read_copilot(_shard(tmp_path))}
    assert sorted(a) == ["a:0", "a:1", "b:0"]
    assert a["a:0"].t == 0.0 and a["b:0"].t == pytest.approx(0.5)
    assert a["a:1"].session_id == "a" and a["a:1"].think_s == pytest.approx(1.5)
    assert len(a["a:0"].blocks) == 62 and a["a:1"].blocks[:62] == a["a:0"].blocks
    assert len(a["a:1"].blocks) == 75 and not set(a["a:1"].blocks) & set(a["b:0"].blocks)
    assert len(read_copilot(tmp_path / "date=2026-06-03", sessions=1)) == 2
    late = read_copilot(tmp_path / "date=2026-06-03", since=0.25)
    assert [(x.request_id, x.t) for x in late] == [("b:0", pytest.approx(0.25))]


def test_a_copilot_session_reuses_its_prefix_in_the_simulator(tmp_path: Path) -> None:
    """Call 0's 1000-token prompt leaves 62 full blocks of 16 cached: 992 tokens."""
    res = simulate(read_copilot(_shard(tmp_path)), NoAdmission(), cost=FAST, prefix_cache=True)
    r = {x["request_id"]: x for x in res.records()}
    assert r["a:1"]["cached_tokens"] == 992
    assert r["a:1"]["t_arr"] == pytest.approx(r["a:0"]["t_done"] + 1.5)


def test_multi_turn_sessions_grow_their_context_and_hit_the_cache() -> None:
    arrivals, _ = scenario("multi_turn", rate=0.5, phase_s=30.0, seed=1)
    turns: dict[str, list] = {}
    for a in arrivals:
        assert a.session_id is not None
        turns.setdefault(a.session_id, []).append(a)
    assert all(2 <= len(t) <= 8 for t in turns.values())
    for t in turns.values():
        for prev, cur in zip(t, t[1:], strict=False):
            assert cur.prompt_tokens > prev.prompt_tokens + prev.output_tokens
            assert cur.blocks[: len(prev.blocks)] == prev.blocks
    res = simulate(arrivals, NoAdmission(), cost=Cost(), prefix_cache=True)
    assert res.summary()["prefix_hit_rate"] > 0.5


def test_the_agent_surge_starts_at_the_phase_boundary() -> None:
    arrivals, replicas = scenario("agent_surge", rate=2.0, phase_s=60.0, seed=3)
    agents = [a for a in arrivals if a.session_id is not None]
    assert agents and min(a.t for a in agents) >= 60.0
    assert any(a.session_id is None and a.t < 60.0 for a in arrivals)
    assert replicas == [(0.0, 1)]


def test_the_hit_rate_counts_each_readmission_once() -> None:
    """An evicted request looks up its prefix again when it is readmitted, so the rate
    divides cached tokens by tokens looked up, as vLLM's counters do, not by prompts."""
    arrivals, _ = scenario("multi_turn", rate=2.0, phase_s=60.0, seed=2)
    res = simulate(arrivals, NoAdmission(), cost=Cost(kv_tokens=20_000), prefix_cache=True)
    s = res.summary()
    assert s["evictions_per_request"] > 0
    assert 0 < s["prefix_hit_rate"] <= 1
