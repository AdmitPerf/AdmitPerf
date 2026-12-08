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

    A request with a `session_id` is one turn of a conversation or agent session, in
    trace order. Only the first turn arrives at `t`; each later one arrives `think_s`
    after the turn before it finishes, and not at all if that turn was refused.

    `blocks` are hashes of the prompt's consecutive blocks of the engine's
    `block_tokens`, as in the Mooncake trace: two requests share a cached prefix for as
    many leading blocks as their hashes agree. Blocks past the prompt name the output's,
    so a later turn can reuse what an earlier one generated.
    """

    request_id: str
    t: float
    prompt_tokens: int
    output_tokens: int
    tier: str = "standard"
    session_id: str | None = None
    think_s: float = 0.0
    blocks: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {sorted(TIERS)}, got {self.tier!r}")
