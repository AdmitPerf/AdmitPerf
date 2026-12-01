"""One request in a trace."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Arrival:
    """When a request reaches the door, and how long it is.

    `output_tokens` is what the trace says the request generates. The simulator always
    generates exactly that many, the way a real run does with EOS banned.
    """

    request_id: str
    t: float
    prompt_tokens: int
    output_tokens: int
