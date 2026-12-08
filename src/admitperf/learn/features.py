"""The state a learned admission policy reads, as signals."""

from __future__ import annotations

from collections.abc import Mapping

from admitperf.core.signals import KV_COMMITTED, KV_PRESSURE, PROMPT_SHARE, QUEUE_DEPTH, RUNNING

#: Order is the model's input order. `kv_committed` and `prompt_share` are required: without
#: them the model cannot see how much a request adds, and the policy admits.
FEATURES = (KV_COMMITTED, PROMPT_SHARE, KV_PRESSURE, QUEUE_DEPTH, RUNNING)
REQUIRED = frozenset({"kv_committed", "prompt_share"})


def from_signals(signals: Mapping[str, float | None]) -> list[float] | None:
    """The input vector from already-read signal values (a decision record's `signals`)."""
    out = []
    for s in FEATURES:
        v = signals.get(s.name)
        if v is None:
            if s.name in REQUIRED:
                return None
            v = 0.0
        out.append(float(v))
    return out


def vector(metrics: Mapping[str, float]) -> list[float] | None:
    """The input vector from raw metrics, or None when a required signal is absent."""
    return from_signals({s.name: s.read(metrics) for s in FEATURES})
