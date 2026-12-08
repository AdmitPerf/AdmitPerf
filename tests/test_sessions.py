"""Sessions and the prefix cache in the simulator, against hand-computed cases."""

from __future__ import annotations

import random

import pytest

from admitperf.policies import NoAdmission
from admitperf.sim import Arrival, Cost, Engine, simulate
from admitperf.sim.request import SimRequest

#: Step time 0.01 s plus 1 ms per prefill token, so prefills are easy to add up.
FLAT = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1000.0, kv_tokens=10_000)


def _two_turns(*, think_s: float = 1.0) -> list[Arrival]:
    return [
        Arrival("t1", 0.0, 300, 2, session_id="s", blocks=(1, 2, 3)),
        Arrival("t2", 0.0, 500, 2, session_id="s", think_s=think_s, blocks=(1, 2, 3, 4, 5)),
    ]


def _run(arrivals: list[Arrival], **kw: object) -> dict[str, dict]:
    res = simulate(arrivals, NoAdmission(), cost=kw.pop("cost", FLAT), block_tokens=100, **kw)  # type: ignore[arg-type]
    return {r["request_id"]: r for r in res.records()}


def test_a_later_turn_arrives_after_the_one_before_and_reuses_its_prefix() -> None:
    """t1: prefill 300 (0.31 s), decode (0.01 s): done at 0.32, leaving blocks 1-3
    cached. t2 arrives 1 s later at 1.32, finds 300 tokens cached, prefills the other
    200 (0.21 s) and decodes (0.01 s)."""
    r = _run(_two_turns(), prefix_cache=True)
    assert r["t1"]["t_done"] == pytest.approx(0.32)
    assert r["t2"]["t_arr"] == pytest.approx(1.32)
    assert r["t2"]["cached_tokens"] == 300
    assert r["t2"]["t_first_token"] - r["t2"]["t_arr"] == pytest.approx(0.21)
    assert r["t2"]["t_done"] == pytest.approx(1.54)


def test_without_the_cache_the_later_turn_prefills_everything() -> None:
    r = _run(_two_turns(), prefix_cache=False)
    assert r["t2"]["cached_tokens"] == 0
    assert r["t2"]["t_first_token"] - r["t2"]["t_arr"] == pytest.approx(0.51)


def test_a_fully_cached_prompt_still_computes_its_last_token() -> None:
    """vLLM recomputes the last prompt token, so 300 cached of a 300-token prompt is
    two blocks: the third would leave nothing to compute."""
    arrivals = [
        Arrival("a", 0.0, 300, 2, blocks=(1, 2, 3)),
        Arrival("b", 5.0, 300, 2, blocks=(1, 2, 3)),
    ]
    r = _run(arrivals, prefix_cache=True)
    assert r["b"]["cached_tokens"] == 200


def test_cached_blocks_are_freed_when_the_batch_needs_the_memory_last_block_first() -> None:
    """With 600 tokens of KV, `big`'s 500-token prefill leaves room for one 100-token
    block. Of t1's blocks 1-3, the last ones go first, so t2 still reuses block 1."""
    arrivals = [*_two_turns(), Arrival("big", 0.5, 500, 2, blocks=(9, 8, 7, 6, 5))]
    small = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1000.0, kv_tokens=600)
    r = _run(arrivals, prefix_cache=True, cost=small)
    assert r["t2"]["cached_tokens"] == 100


def test_a_refused_turn_ends_its_session() -> None:
    arrivals = [
        Arrival("t1", 0.0, 20_000, 2, session_id="s"),  # longer than the whole cache
        Arrival("t2", 0.0, 100, 2, session_id="s"),
        Arrival("t3", 0.0, 100, 2, session_id="s"),
        Arrival("other", 0.0, 100, 2, session_id="o"),
    ]
    r = _run(arrivals)
    assert [r[k]["status"] for k in ("t1", "t2", "t3", "other")] == [
        "error",
        "session_ended",
        "session_ended",
        "ok",
    ]


def test_the_cache_never_holds_more_than_the_free_memory() -> None:
    rng = random.Random(3)
    e = Engine(Cost(kv_tokens=4_000), prefix_cache=True, block_tokens=100)
    for i in range(60):
        n = rng.randint(1, 12)
        shared = rng.randint(0, n)
        blocks = tuple(range(shared)) + tuple(1000 * i + j for j in range(n - shared))
        e.submit(SimRequest(Arrival(f"r{i}", 0.0, n * 100, rng.randint(1, 50), blocks=blocks)))
    hits_seen = False
    while not e.idle:
        e.step()
        assert e.cached_blocks * e.block_tokens <= max(0, e.cap - e.used)
        assert e.cached_blocks == sum(1 for refs in e._cache.values() if refs == 0)
        hits_seen = hits_seen or e.prefix_hits > 0
    assert hits_seen
    m = e.metrics()
    assert 0 < m["vllm:prefix_cache_hits_total"] < m["vllm:prefix_cache_queries_total"]
