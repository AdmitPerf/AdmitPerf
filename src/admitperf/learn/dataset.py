"""One row per request, from a decision log."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from admitperf.core.log import Log
from admitperf.learn.features import from_signals


@dataclass(frozen=True)
class Row:
    """What the logging policy saw and did for one request, and what came of it.

    `x` is the state at the decision that let the request in, or at its last refusal if
    it never got in. `propensity` is the probability the logging policy admitted it in
    that state: 1.0 for a plain admit, 1 - enforce for a probed refusal, and for a
    refusal that held, the probability it would have been admitted (0.0 when nothing was
    probed). `good` is None when the request has no outcome — every refusal, and any
    admission whose result was never recorded.
    """

    request_id: str
    x: list[float]
    verdict: str
    admitted: bool
    propensity: float
    good: bool | None
    policy: str
    run: str | None


def _admitted(rec: Mapping[str, Any]) -> bool:
    if "admitted" in rec:
        return bool(rec["admitted"])
    return rec["verdict"] == "admit" or not rec.get("enforced", True)


def _propensity(rec: Mapping[str, Any]) -> float:
    if "p_admit" in rec:  # logged by the policy itself, over its own draw and the split
        return float(rec["p_admit"])
    if rec["verdict"] == "admit":
        return 1.0
    return 1.0 - float(rec.get("enforce", 1.0))


def rows_from_records(
    records: Iterable[Mapping[str, Any]], outcomes: Mapping[str, bool] | None = None
) -> list[Row]:
    """`outcomes` overrides any `ok` the log's own outcome records carry — a simulator, or
    a harness scoring against the SLO, knows better than the gateway did at the time."""
    decided: dict[str, Mapping[str, Any]] = {}
    oks: dict[str, bool] = {}
    for rec in records:
        rid = rec.get("request_id")
        if rid is None:
            continue
        if "outcome" in rec:
            if "ok" in rec["outcome"]:
                oks[rid] = bool(rec["outcome"]["ok"])
            continue
        if "verdict" not in rec:
            continue
        prev = decided.get(rid)
        if prev is not None and _admitted(prev):
            continue  # the decision that let it in is the one that matters
        decided[rid] = rec
    oks.update(outcomes or {})
    out = []
    for rid, rec in decided.items():
        x = from_signals(rec.get("signals") or {})
        if x is None:
            continue
        admitted = _admitted(rec)
        out.append(
            Row(
                rid,
                x,
                rec["verdict"],
                admitted,
                _propensity(rec),
                oks.get(rid) if admitted else None,
                rec.get("policy", ""),
                rec.get("run"),
            )
        )
    return out


def rows_from_log(path: str | Path, outcomes: Mapping[str, bool] | None = None) -> list[Row]:
    return rows_from_records(Log.read(path), outcomes)
