"""A concurrency limit that grows on success and shrinks on a slow or dropped request."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from admitperf.core.decision import Decision
from admitperf.core.knob import Knob
from admitperf.core.policy import Policy
from admitperf.core.signals import QUEUE_DEPTH, RUNNING


class Aimd(Policy):
    """Refuse when the requests in flight reach a limit the policy learns from outcomes.

    The mechanism is `AIMDLimit` from Netflix concurrency-limits (Apache-2.0, commit
    78a74b98), applied at the door of an LLM engine. On every outcome of a request it
    admitted, the limit is cut to `limit * backoff_ratio` if the request was dropped or
    took longer than `timeout_ms`, and grows by one if the request started with at
    least half the limit in flight. It is clamped to `[min_limit, max_limit]`.

    It measures nothing without outcomes: the limit stays at `initial_limit` and the
    policy is a fixed concurrency cap. A host has to call `outcome(request_id,
    ttft_ms=...)`, and may pass `dropped=True`.

    Deviations from AIMDLimit:

    - In flight is the engine's running plus waiting requests, read from the scrape,
      where AIMDLimit counts the requests it let through itself. The scrape lags a step.
    - The latency it times is TTFT, not the whole request: an LLM request's total time
      grows with its output length, which says nothing about overload.
    - The limit is a float, so a backoff below 1 shrinks it even near `min_limit`;
      AIMDLimit truncates it to an integer after each backoff.
    - The library's defaults (limit 20, timeout 5 s) are not shipped: every knob is set
      by the caller, per the fidelity rule.
    """

    name = "aimd"
    signal_quantity = "queue_depth"
    slo_awareness = "deadline"
    signal_structure = "scalar"
    knobs = {
        "initial_limit": Knob(1, 100_000, integer=True, doc="requests in flight to start"),
        "min_limit": Knob(1, 100_000, integer=True, doc="the limit never drops below"),
        "max_limit": Knob(1, 100_000, integer=True, doc="the limit never rises above"),
        "backoff_ratio": Knob(0.5, 0.999, doc="multiplies the limit on a slow request"),
        "timeout_ms": Knob(1.0, 3_600_000.0, doc="TTFT above which a request is slow"),
    }

    initial_limit: int
    min_limit: int
    max_limit: int
    backoff_ratio: float
    timeout_ms: float

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not self.min_limit <= self.initial_limit <= self.max_limit:
            raise ValueError("need min_limit <= initial_limit <= max_limit")
        self.limit = float(self.initial_limit)
        self._inflight = 0.0
        self._started: dict[str, float] = {}

    def decide(self, metrics: Mapping[str, float]) -> Decision:
        running, waiting = RUNNING.read(metrics), QUEUE_DEPTH.read(metrics)
        if running is None or waiting is None:
            self._inflight = 0.0
            return self.admit()
        self._inflight = running + waiting
        if self._inflight >= self.limit:
            return self.reject("concurrency_limit")
        return self.admit()

    def __call__(self, metrics: Mapping[str, float], *, request_id: str | None = None) -> Decision:
        d = super().__call__(metrics, request_id=request_id)
        if d.admitted and request_id is not None:
            self._started[request_id] = self._inflight + 1
        return d

    def outcome(self, request_id: str, **facts: Any) -> None:
        super().outcome(request_id, **facts)
        inflight = self._started.pop(request_id, None)
        ttft_ms = facts.get("ttft_ms")
        dropped = bool(facts.get("dropped"))
        if inflight is None or (ttft_ms is None and not dropped):
            return
        limit = self.limit
        if dropped or (ttft_ms is not None and ttft_ms > self.timeout_ms):
            limit *= self.backoff_ratio
        elif inflight * 2 >= limit:
            limit += 1
        self.limit = min(float(self.max_limit), max(float(self.min_limit), limit))
