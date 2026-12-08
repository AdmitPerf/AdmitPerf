"""Per-tier service-level objectives, each with a soft target and a hard deadline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from admitperf.sim.target import Target


@dataclass(frozen=True)
class SLO:
    """What one tier is promised: time to first token, mean time per output token after
    it, and end-to-end time. A dimension left as None is not checked."""

    ttft: Target | None = None
    tpot: Target | None = None
    e2e: Target | None = None

    def score(self, record: Mapping[str, Any]) -> tuple[bool, float]:
        """(hard SLO met, soft credit) for one `admitperf.request/1` record. Anything but
        a finished request misses: a refusal, abandonment or censoring earns nothing."""
        if record["status"] != "ok":
            return False, 0.0
        t_arr, t_first, t_done = record["t_arr"], record["t_first_token"], record["t_done"]
        seen: list[tuple[Target, float]] = []
        if self.ttft is not None:
            seen.append((self.ttft, t_first - t_arr))
        if self.tpot is not None and record["output_tokens"] > 1:
            seen.append((self.tpot, (t_done - t_first) / (record["output_tokens"] - 1)))
        if self.e2e is not None:
            seen.append((self.e2e, t_done - t_arr))
        met = all(t.met(x) for t, x in seen)
        return met, min((t.credit(x) for t, x in seen), default=1.0)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


#: The P1 design's values (AdmitPerf/self-improving-admission, docs/design.md section 9).
#: Soft targets are MLPerf Inference's Llama 3.1 8B latency limits (loadgen/mlperf.conf at
#: mlcommons/inference b0662794): `critical` uses the interactive scenario (TTFT 500 ms,
#: TPOT 30 ms) with twice that as the deadline; `standard` uses the server scenario
#: (TTFT 2 s, TPOT 100 ms), with the client's 30 s give-up as the TTFT deadline and twice
#: the TPOT target as its deadline. `batch` has only a completion deadline.
DEFAULT_SLOS: dict[str, SLO] = {
    "critical": SLO(ttft=Target(0.5, 1.0), tpot=Target(0.03, 0.06)),
    "standard": SLO(ttft=Target(2.0, 30.0), tpot=Target(0.1, 0.2)),
    "batch": SLO(e2e=Target(600.0, 600.0)),
}
