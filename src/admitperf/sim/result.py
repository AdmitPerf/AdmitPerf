"""What a simulated run produced, scored."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from admitperf.sim.request import SimRequest
from admitperf.sim.slo import DEFAULT_SLOS, SLO


def _pct(values: list[float], q: float) -> float | None:
    """Nearest rank. None for no values, never 0: an empty cell has no p90."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


@dataclass
class SimResult:
    """The `admitperf.run/1` header and one `SimRequest` per arrival.

    Scored by the shared rules: hold is wait to first token plus post-eviction pauses
    (the engine-queue-inclusive variant, the headline). Rejected and censored requests
    are left out of hold percentiles; abandoned ones count at `abandon_s`. None of the
    three ever counts toward goodput.
    """

    header: dict[str, Any]
    requests: list[SimRequest]
    abandon_s: float

    def records(self) -> list[dict[str, Any]]:
        arm = self.header["arm"]
        return [r.record(self.header["run_id"], arm, self.abandon_s) for r in self.requests]

    def summary(
        self,
        *,
        since: float = 0.0,
        until: float = math.inf,
        slos: Mapping[str, SLO] = DEFAULT_SLOS,
    ) -> dict[str, Any]:
        """Scores for requests arriving in [since, until): score a drift's before and
        after apart, or the whole run by default. `slo_by_tier` scores each tier against
        its hard and soft SLO in `slos`."""
        recs = [r for r in self.records() if since <= r["t_arr"] < until]
        n = len(recs)
        by = {s: [r for r in recs if r["status"] == s] for s in ("ok", "rejected", "abandoned")}
        censored = sum(1 for r in recs if r["status"] == "censored")
        holds = [
            r["hold_incl_engine_queue_s"]
            for r in by["ok"] + by["abandoned"]
            if r["hold_incl_engine_queue_s"] is not None
        ]
        door = [r["hold_s"] for r in by["ok"] + by["abandoned"]]
        limit = self.header["hold_limit_s"]
        good = sum(1 for r in by["ok"] if r["hold_incl_engine_queue_s"] <= limit)
        tpot = [
            (r["t_done"] - r["t_first_token"]) / (r["output_tokens"] - 1)
            for r in by["ok"]
            if r["output_tokens"] > 1
        ]
        return {
            "arm": self.header["arm"],
            "requests": n,
            "rejected_rate": len(by["rejected"]) / n if n else None,
            "abandoned_rate": len(by["abandoned"]) / n if n else None,
            "session_ended_rate": (
                sum(1 for r in recs if r["status"] == "session_ended") / n if n else None
            ),
            "prefix_hit_rate": (
                sum(r["cached_tokens"] for r in by["ok"]) / queried
                if (queried := sum(r["queried_tokens"] for r in by["ok"]))
                else None
            ),
            "censored": censored,
            "censored_rate": censored / n if n else None,
            "hold_p50_s": _pct(holds, 0.50),
            "hold_p90_s": _pct(holds, 0.90),
            "hold_p99_s": _pct(holds, 0.99),
            "door_hold_p90_s": _pct(door, 0.90),
            "evictions_per_request": (
                sum(r["evictions"] for r in by["ok"]) / len(by["ok"]) if by["ok"] else None
            ),
            "goodput": good / n if n else None,
            "goodput_by_tier": {
                tier: sum(
                    1
                    for r in by["ok"]
                    if r["tier"] == tier and r["hold_incl_engine_queue_s"] <= limit
                )
                / count
                for tier in sorted({r["tier"] for r in recs})
                if (count := sum(1 for r in recs if r["tier"] == tier))
            },
            "mean_tpot_s": sum(tpot) / len(tpot) if tpot else None,
            "slo_by_tier": _slo_by_tier(recs, slos),
            "slos": {tier: slo.as_dict() for tier, slo in sorted(slos.items())},
        }


def _slo_by_tier(recs: list[dict[str, Any]], slos: Mapping[str, SLO]) -> dict[str, Any]:
    """Per tier: hard and soft goodput over every arrival, and, over the requests let in
    and finished or abandoned, the share that met the hard SLO (precision) and the share
    of arrivals let in that missed it (wasted). Censored requests have no outcome yet, so
    they count only in the goodput denominator."""
    out: dict[str, Any] = {}
    for tier in sorted({r["tier"] for r in recs}):
        if tier not in slos:
            raise ValueError(f"no SLO for tier {tier!r}; slos has {sorted(slos)}")
        mine = [r for r in recs if r["tier"] == tier]
        scored = [(r, *slos[tier].score(r)) for r in mine]
        admitted = [
            (r, met)
            for r, met, _ in scored
            if r["t_send"] is not None and r["status"] != "censored"
        ]
        met_admitted = sum(1 for _, met in admitted if met)
        n = len(mine)
        decided = n - sum(1 for r in mine if r["status"] == "censored")
        out[tier] = {
            "requests": n,
            "admitted": len(admitted),
            "hard_goodput": sum(1 for _, met, _ in scored if met) / n,
            "soft_goodput": sum(credit for _, _, credit in scored) / n,
            "precision": met_admitted / len(admitted) if admitted else None,
            "wasted_rate": (len(admitted) - met_admitted) / decided if decided else None,
        }
    return out
