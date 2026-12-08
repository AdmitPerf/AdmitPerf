"""What another policy would have scored on this log — and how much of that is a guess."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from admitperf.learn.dataset import Row
from admitperf.learn.model import RiskModel
from admitperf.learn.reward import Reward

_Term = tuple[float, float, float, bool, bool]


def _mean(i: int, xs: Sequence[_Term]) -> float:
    return sum(float(x[i]) for x in xs) / len(xs)


@dataclass(frozen=True)
class Estimate:
    """`dr` is the headline: the model's prediction, corrected by the logged outcomes
    wherever the logging policy could have admitted. `unsupported` is the share of
    requests the candidate admits where the log's propensity was zero, or where the log
    admitted but recorded no outcome — there the estimate is the model alone. `lcb` is a bootstrap lower bound on `dr`."""

    ips: float
    dm: float
    dr: float
    lcb: float
    admit_rate: float
    unsupported: float
    n: int


def _terms(
    rows: Sequence[Row],
    model: RiskModel,
    max_risk: float,
    judge: RiskModel,
    reward: Reward,
    max_committed: float | None,
) -> list[_Term]:
    out = []
    for r in rows:
        over = max_committed is not None and r.x[0] + r.x[1] > max_committed
        admits = not over and model.risk(r.x) <= max_risk
        if not admits:
            v = reward.refused
            out.append((v, v, v, False, False))
            continue
        q = judge.risk(r.x)
        dm = (1 - q) * reward.good + q * reward.bad
        unsupported = r.propensity <= 0.0 or (r.admitted and r.good is None)
        if r.admitted and r.good is not None and r.propensity > 0:
            obs = reward.of(r.good)
            ips = obs / r.propensity
            dr = dm + (obs - dm) / r.propensity
        else:
            ips, dr = 0.0, dm
        out.append((ips, dm, dr, True, unsupported))
    return out


def evaluate(
    rows: Sequence[Row],
    candidate: RiskModel,
    *,
    max_risk: float,
    max_committed: float | None = None,
    judge: RiskModel | None = None,
    reward: Reward | None = None,
    boot: int = 200,
    alpha: float = 0.1,
    seed: int = 0,
) -> Estimate:
    """Value per request of `LearnedRisk(candidate, max_risk, max_committed)` over the log.

    `judge` is the outcome model used for the direct-method term; by default the
    candidate's own. Per-request: admitting one request changes the state the next one
    sees, and this estimator does not model that — which is a measured limitation, not
    an assumed one (see the experiments' E0b).
    """
    reward = reward or Reward()
    t = _terms(rows, candidate, max_risk, judge or candidate, reward, max_committed)
    n = len(t)
    if not n:
        raise ValueError("no rows")
    rng = random.Random(seed)
    boots = sorted(_mean(2, [t[rng.randrange(n)] for _ in range(n)]) for _ in range(boot))
    admitted = sum(1 for x in t if x[3])
    return Estimate(
        ips=_mean(0, t),
        dm=_mean(1, t),
        dr=_mean(2, t),
        lcb=boots[int(alpha * (boot - 1))] if boots else _mean(2, t),
        admit_rate=admitted / n,
        unsupported=sum(1 for x in t if x[4]) / n,
        n=n,
    )
