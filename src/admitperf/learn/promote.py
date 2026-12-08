"""Whether a candidate replaces the incumbent."""

from __future__ import annotations

from dataclasses import dataclass, field

from admitperf.learn.ope import Estimate


@dataclass(frozen=True)
class Promotion:
    promote: bool
    reasons: list[str] = field(default_factory=list)


def promote(
    incumbent: Estimate,
    candidate: Estimate,
    *,
    margin: float = 0.0,
    max_unsupported: float = 0.05,
    min_admit: float = 0.05,
    max_admit: float = 0.999,
) -> Promotion:
    """Promote only if the candidate's LOWER bound beats the incumbent's point estimate,
    and only if that bound rests on data: past `max_unsupported` the estimate is mostly
    the model's own extrapolation, which is exactly where a self-trained loop is wrong.
    A candidate admitting almost nothing or almost everything is refused as degenerate."""
    why = []
    if candidate.unsupported > max_unsupported:
        why.append(f"unsupported {candidate.unsupported:.1%} > {max_unsupported:.1%}")
    if candidate.admit_rate < min_admit:
        why.append(f"admits {candidate.admit_rate:.1%}: reject-all")
    if candidate.admit_rate > max_admit:
        why.append(f"admits {candidate.admit_rate:.1%}: admit-all")
    if candidate.lcb <= incumbent.dr + margin:
        why.append(f"lcb {candidate.lcb:.3f} <= incumbent {incumbent.dr:.3f} + {margin}")
    return Promotion(not why, why)
