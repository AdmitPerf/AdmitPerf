"""One request's life inside the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from admitperf.sim.arrival import Arrival

REQUEST_SCHEMA = "admitperf.request/1"


@dataclass
class SimRequest:
    """Token accounting plus everything the `admitperf.request/1` record needs.

    `computed` is the tokens resident in the KV cache. A request can emit its next token
    once `pending` reaches zero: the whole prompt on the first token, one token after
    that, and prompt plus everything generated after an eviction, because the eviction
    threw the cache away and it is rebuilt by recomputing.
    """

    arrival: Arrival
    t_send: float | None = None
    t_first: float | None = None
    t_last: float | None = None
    t_done: float | None = None
    generated: int = 0
    computed: int = 0
    evictions: int = 0
    pauses: list[float] = field(default_factory=list)
    max_gap: float = 0.0
    status: str = "ok"
    cached: int = 0
    queried: int = 0
    _paused_since: float | None = None
    _pinned: tuple[int, ...] = ()

    @property
    def request_id(self) -> str:
        return self.arrival.request_id

    @property
    def prompt(self) -> int:
        return self.arrival.prompt_tokens

    @property
    def output(self) -> int:
        return self.arrival.output_tokens

    @property
    def pending(self) -> int:
        return self.prompt + self.generated - self.computed

    @property
    def decoding(self) -> bool:
        return self.generated > 0 and self.pending == 1

    @property
    def finished(self) -> bool:
        return self.generated >= self.output

    def emit(self, t: float) -> None:
        """A token reaches the client."""
        self.generated += 1
        if self.t_first is None:
            self.t_first = t
        elif self.t_last is not None:
            self.max_gap = max(self.max_gap, t - self.t_last)
        if self._paused_since is not None:
            self.pauses.append(t - self._paused_since)
            self._paused_since = None
        self.t_last = t

    def evict(self) -> None:
        """The KV cache is dropped. Before the first token the client sees only a longer
        wait, so no pause. After it, the pause runs from the last token the client saw
        to the next one, so two evictions with no token between them are one pause."""
        self.evictions += 1
        self.computed = 0
        if self.t_first is not None and self._paused_since is None:
            self._paused_since = self.t_last

    def record(self, run_id: str, arm: str, abandon_s: float) -> dict[str, Any]:
        a = self.arrival
        door_wait = 0.0 if self.t_send is None else self.t_send - a.t
        first_wait = None if self.t_first is None else self.t_first - a.t
        paused = sum(self.pauses)
        hold: float
        hold_q: float | None
        if self.status == "rejected":
            hold = hold_q = 0.0
        elif self.status == "abandoned":
            hold = hold_q = abandon_s
        else:
            hold = door_wait + paused
            hold_q = None if first_wait is None else first_wait + paused
        return {
            "schema": REQUEST_SCHEMA,
            "run_id": run_id,
            "arm": arm,
            "oracle": False,
            "request_id": a.request_id,
            "t_arr": a.t,
            "t_send": self.t_send,
            "t_first_token": self.t_first,
            "t_done": self.t_done,
            "prompt_tokens": a.prompt_tokens,
            "output_tokens": self.generated,
            "trace_output_tokens": a.output_tokens,
            "tier": a.tier,
            "evictions": self.evictions,
            "cached_tokens": self.cached,
            "queried_tokens": self.queried,
            "pauses_s": list(self.pauses),
            "door_wait_s": door_wait,
            "first_wait_s": first_wait,
            "hold_s": hold,
            "hold_incl_engine_queue_s": hold_q,
            "max_gap_s": self.max_gap,
            "status": self.status,
        }
