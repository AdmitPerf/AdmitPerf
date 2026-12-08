"""Clients giving up inside the engine, as in the replay runs."""

from __future__ import annotations

from admitperf.policies import NoAdmission
from admitperf.sim import Arrival, Cost, simulate

#: Step time 0.01 s plus 1 ms per prefill token, so prefills are easy to add up.
FLAT = Cost(c0=0.01, c1=0.0, c2=0.0, prefill_tps=1000.0, kv_tokens=10_000)


def _arrivals() -> list[Arrival]:
    """a's 8000-token prefill is one step of 8.01 s, which ends with its first token.
    b arrives at 0.1, waits through that step, and has no first token at 8.01, 7.91 s
    after it arrived; c is b's next turn."""
    return [
        Arrival("a", 0.0, 8000, 1900),
        Arrival("b", 0.1, 2000, 10, session_id="s"),
        Arrival("c", 0.1, 2100, 10, session_id="s", think_s=1.0),
    ]


def _status(**kw: object) -> dict[str, str]:
    res = simulate(_arrivals(), NoAdmission(), cost=FLAT, abandon_s=5.0, **kw)  # type: ignore[arg-type]
    return {r["request_id"]: r["status"] for r in res.records()}


def test_a_request_with_no_first_token_is_abandoned_and_ends_its_session() -> None:
    assert _status(abandon_in_engine=True) == {"a": "ok", "b": "abandoned", "c": "session_ended"}


def test_without_it_the_engine_serves_every_admitted_request() -> None:
    assert _status() == {"a": "ok", "b": "ok", "c": "ok"}
