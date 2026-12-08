"""A learned SLO-risk model behind a threshold."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from admitperf.core.artifact import Artifact
from admitperf.core.decision import Decision
from admitperf.core.knob import Knob
from admitperf.core.policy import Policy
from admitperf.learn.features import vector
from admitperf.learn.model import RiskModel


class LearnedRisk(Policy):
    """Refuse when the predicted chance an admitted request misses its SLO passes `max_risk`.

        The model (`admitperf.learn.RiskModel`) reads `kv_committed`, `prompt_share`,
        `kv_pressure`, `queue_depth` and `running`. Without `kv_committed` or `prompt_share` it
        measures nothing and admits. It is a dot product, so it adds microseconds.

        `retry_after_ms` set: refusals are defers (the request waits at the door and is asked
        again); unset: they are rejects. Run with `enforce` below 1.0 and that share of
        refusals is admitted anyway and logged as such — the probes the next model is trained
        on. The log carries the model's hash (`artifact.model`), not its weights; the model
    file is the artefact, and `install` swaps a retrained one in with its knobs.

        `max_committed` is a hard limit beside the model: refuse whenever `kv_committed +
        prompt_share` would pass it, whatever the risk says. A self-improving loop sets it at
        the edge of the states it has outcomes for, so a model is never trusted far outside
        its data — the model ranks inside the limit, the limit moves only as probes extend it.

        Deviations: none to record — this is not a port of a published policy.
    """

    name = "learned_risk"
    signal_quantity = "kv_committed"
    slo_awareness = "latency"
    signal_structure = "learned"
    knobs = {
        "max_risk": Knob(0.0, 1.0, default=0.5, doc="predicted miss chance above which to refuse"),
        "retry_after_ms": Knob(0, 600_000, integer=True, optional=True, doc="defer window"),
        "max_committed": Knob(0.0, 100.0, optional=True, doc="hard limit on committed KV share"),
    }

    max_risk: float
    retry_after_ms: int | None
    max_committed: float | None

    def __init__(
        self,
        *,
        model: RiskModel | str | Path,
        max_risk: float = 0.5,
        retry_after_ms: int | None = None,
        max_committed: float | None = None,
        **kwargs: Any,
    ) -> None:
        loaded = model if isinstance(model, RiskModel) else RiskModel.load(model)
        super().__init__(
            max_risk=max_risk,
            retry_after_ms=retry_after_ms or None,
            max_committed=max_committed,
            **kwargs,
        )
        self._artifact = Artifact(self._artifact.knobs, source="static", model=loaded)

    @property
    def model(self) -> RiskModel:
        return cast(RiskModel, self.artifact.model)

    def decide(self, metrics: Mapping[str, float]) -> Decision:
        x = vector(metrics)
        if x is None:
            return self.admit()
        over = self.max_committed is not None and x[0] + x[1] > self.max_committed
        if not over and self.artifact.model.risk(x) <= self.max_risk:
            return self.admit()
        if self.retry_after_ms:
            return self.defer("deadline_infeasible", retry_after_ms=self.retry_after_ms)
        return self.reject("deadline_infeasible")
