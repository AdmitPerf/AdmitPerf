"""One policy's answer."""

from __future__ import annotations

from admitperf.core.reasons import ADMITTED, REASONS
from admitperf.core.verdict import Verdict


class Decision:
    """A verdict, a reason from the vocabulary, and the response it implies."""

    __slots__ = ("p_admit", "reason", "retry_after_ms", "verdict")

    def __init__(
        self,
        verdict: Verdict,
        reason: str | None = None,
        retry_after_ms: int | None = None,
        p_admit: float | None = None,
    ) -> None:
        """`p_admit` makes a refusal stochastic: the request is admitted with that
        probability instead. `Policy.__call__` draws it, deterministically in the
        request id, and logs it, so a learned or TDM policy's own action probability is
        the propensity off-policy evaluation needs."""
        if verdict is Verdict.ADMIT:
            if reason is not None:
                raise ValueError("an admitted request has no refusal reason")
        elif reason not in REASONS:
            raise ValueError(
                f"reason {reason!r} is not in the vocabulary. A report groups by it, "
                f"so it cannot be free text. Use one of: {', '.join(sorted(REASONS))}"
            )
        if p_admit is not None:
            if verdict is Verdict.ADMIT:
                raise ValueError("p_admit is for a refusal; an admit is already certain")
            if not 0.0 <= p_admit <= 1.0:
                raise ValueError(f"p_admit must be in [0, 1], got {p_admit}")
        self.verdict = verdict
        self.p_admit = p_admit
        self.reason = reason
        self.retry_after_ms = retry_after_ms

    @property
    def admitted(self) -> bool:
        """The question a gateway is actually asking.

        Not `verdict is REJECT`: a gateway with no queue cannot honour a defer and
        should not need to import an enum to discover that.
        """
        return self.verdict is Verdict.ADMIT

    @property
    def status(self) -> int:
        """Derived, never stored, so it cannot drift from the reason."""
        if self.reason is None:  # only an admit has no reason; __init__ enforces it
            return ADMITTED
        return REASONS[self.reason]

    def __repr__(self) -> str:
        return f"Decision({self.verdict.value}, {self.reason!r}, status={self.status})"
