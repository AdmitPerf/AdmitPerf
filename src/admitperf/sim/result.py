"""What a simulated run produced, scored."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from admitperf.sim.request import SimRequest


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

    def summary(self, *, since: float = 0.0, until: float = math.inf) -> dict[str, Any]:
        """Scores for requests arriving in [since, until): score a drift's before and
        after apart, or the whole run by default."""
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
        }
