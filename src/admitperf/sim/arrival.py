"""One request in a trace."""

from __future__ import annotations

from dataclasses import dataclass

#: Tier names to the rank a gateway sees (`admitperf:tier_rank`): lower is more important.
TIERS = {"critical": 0, "standard": 1, "batch": 2}


@dataclass(frozen=True)
class Arrival:
    """When a request reaches the door, and how long it is.

    `output_tokens` is what the trace says the request generates. The simulator always
    generates exactly that many, the way a real run does with EOS banned. `tier` is
    the request's service class, one of `TIERS`.
    """

    request_id: str
    t: float
    prompt_tokens: int
    output_tokens: int
    tier: str = "standard"

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {sorted(TIERS)}, got {self.tier!r}")
