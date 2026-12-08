"""Learning an admission policy from its own decision log, safely.

    rows = rows_from_log("decisions.jsonl")          # one row per request, with propensity
    model = RiskModel.fit(rows)                       # P(SLO miss | admitted, state)
    est = evaluate(rows, model, max_risk=0.4)         # off-policy value of a candidate
    verdict = promote(incumbent_est, est)             # promote only with support

The log already holds the state behind every decision. A refusal leaves no outcome, so
a policy trained on its own admissions knows nothing about the states it refused: the
`unsupported` share of an estimate says how much of a candidate's value rests on states
the log never admitted in. Probing — running the incumbent with `enforce` below 1.0 —
admits a known share of would-be refusals and turns that blind spot into data with a
logged propensity.

Standard library only, like `core`: the model is a dot product on the request path.
"""

from __future__ import annotations

from admitperf.learn.dataset import Row, rows_from_log
from admitperf.learn.features import FEATURES, vector
from admitperf.learn.model import RiskModel
from admitperf.learn.ope import Estimate, evaluate
from admitperf.learn.promote import Promotion, promote
from admitperf.learn.reward import Reward

__all__ = [
    "FEATURES",
    "Estimate",
    "Promotion",
    "Reward",
    "RiskModel",
    "Row",
    "evaluate",
    "promote",
    "rows_from_log",
    "vector",
]
