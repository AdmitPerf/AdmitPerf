"""The vLLM rule follows vLLM V1 `Scheduler.schedule()` (v0.32.0) on when a queued
request may enter the batch."""

from __future__ import annotations

from admitperf.sim import Arrival, Cost
from admitperf.sim.engine import Engine
from admitperf.sim.request import SimRequest

COST = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1e6, kv_tokens=1000)


def _engine(*arrivals: Arrival) -> tuple[Engine, list[SimRequest]]:
    e = Engine(COST, "vllm", max_batched_tokens=512)
    rs = [SimRequest(a) for a in arrivals]
    for r in rs:
        e.submit(r)
    return e, rs


def test_a_queued_chunk_that_does_not_fit_waits_instead_of_shrinking() -> None:
    e, (a, b) = _engine(Arrival("a", 0, 500, 400), Arrival("b", 0, 600, 10))
    e.step()  # a's whole prompt, 500 of 1000 tokens
    e.step()  # b's 512-token chunk needs more than the 499 left
    assert a in e.running and b not in e.running and b.computed == 0


def test_no_queued_request_enters_in_a_step_that_preempted() -> None:
    e, (a, b, c) = _engine(
        Arrival("a", 0, 500, 400), Arrival("b", 0, 499, 400), Arrival("c", 0, 10, 10)
    )
    e.step()
    e.step()  # a and b fill the cache
    assert e.used == 1000
    e.step()  # a's decode preempts b, so c may not enter though b's KV is free
    assert b in e.waiting and c in e.waiting and e.running == [a]
    e.step()  # b's 500-token rebuild does not fit, and c queues behind it (FCFS)
    assert list(e.waiting) == [b, c] and e.running == [a]
