"""What a control plane hands the request path."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, eq=False)
class Artifact:
    """Knob values, and optionally a model, installed into a policy in one swap.

    Every approach compared in AdmitPerf - a static policy, a feedback controller, a
    retrained predictor, a bandit or RL tuner, a typed decision model - learns somewhere
    else and ends here. The request path runs the same `decide(metrics)` call whichever
    produced the artifact, so two approaches differ only in what they installed.

    `version` is a content hash of the knobs and the model's `sha`, and every decision
    record carries it, so any decision can be traced to the learner state behind it.
    `source` says which learner produced it ("static", "aimd", "bandit", "tdm", ...);
    `trained_on` names the data, for the audit trail.
    """

    knobs: Mapping[str, float | None]
    source: str = "static"
    model: Any = None
    trained_on: str | None = None
    version: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "knobs", MappingProxyType(dict(self.knobs)))
        blob = json.dumps(
            {"knobs": dict(sorted(self.knobs.items())), "model": self.model_sha},
            sort_keys=True,
        ).encode()
        object.__setattr__(self, "version", hashlib.sha256(blob).hexdigest()[:12])

    @property
    def model_sha(self) -> str | None:
        return getattr(self.model, "sha", None) if self.model is not None else None

    def record(self) -> dict[str, Any]:
        """The part of the artifact a decision record carries."""
        return {
            "version": self.version,
            "source": self.source,
            "model": self.model_sha,
            "trained_on": self.trained_on,
        }
