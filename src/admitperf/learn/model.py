"""A risk model small enough to run on every request."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from admitperf.learn.features import FEATURES

if TYPE_CHECKING:
    from admitperf.learn.dataset import Row

MODEL_SCHEMA = "admitperf.risk_model/1"


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting; the systems here are 6x6."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            m[c][c] = 1e-12
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


@dataclass
class RiskModel:
    """Logistic regression for P(an admitted request misses its SLO | state).

    Standardised inputs, L2 penalty, fitted by Newton's method. Linear on purpose: it is a
    dot product on the request path, and its extrapolation outside the training range is
    the thing the experiments measure, so it should be simple to state. `support` keeps
    each feature's training range; `in_support` says whether a state was ever seen.
    """

    weights: list[float]
    bias: float
    mean: list[float]
    scale: list[float]
    support: list[tuple[float, float]]
    n_train: int = 0
    trained_on: dict[str, Any] = field(default_factory=dict)
    features: tuple[str, ...] = tuple(s.name for s in FEATURES)

    def risk(self, x: Sequence[float]) -> float:
        z = self.bias
        for w, v, mu, sd in zip(self.weights, x, self.mean, self.scale, strict=True):
            z += w * (v - mu) / sd
        return _sigmoid(z)

    def in_support(self, x: Sequence[float], *, slack: float = 0.0) -> bool:
        return all(
            lo - slack <= v <= hi + slack for v, (lo, hi) in zip(x, self.support, strict=True)
        )

    @classmethod
    def fit(
        cls,
        rows: Sequence[Row],
        *,
        l2: float = 1.0,
        weighted: bool = False,
        iters: int = 25,
        trained_on: dict[str, Any] | None = None,
    ) -> RiskModel:
        """Fit on admitted rows that have an outcome. `weighted` multiplies each row by its
        inverse propensity, so probes stand for the refusals they sample."""
        data = [r for r in rows if r.admitted and r.good is not None]
        if not data:
            raise ValueError("no admitted rows with an outcome to fit on")
        d = len(data[0].x)
        n = len(data)
        mean = [sum(r.x[j] for r in data) / n for j in range(d)]
        scale = [math.sqrt(sum((r.x[j] - mean[j]) ** 2 for r in data) / n) or 1.0 for j in range(d)]
        xs = [[(r.x[j] - mean[j]) / scale[j] for j in range(d)] + [1.0] for r in data]
        ys = [0.0 if r.good else 1.0 for r in data]
        ws = [(1.0 / r.propensity) if weighted else 1.0 for r in data]
        tot = sum(ws)
        ws = [w * n / tot for w in ws]
        beta = [0.0] * (d + 1)
        for _ in range(iters):
            grad = [0.0] * (d + 1)
            hess = [[0.0] * (d + 1) for _ in range(d + 1)]
            for xi, yi, wi in zip(xs, ys, ws, strict=True):
                p = _sigmoid(sum(b * v for b, v in zip(beta, xi, strict=True)))
                g, h = wi * (p - yi), wi * max(p * (1 - p), 1e-9)
                for j in range(d + 1):
                    grad[j] += g * xi[j]
                    for k in range(j, d + 1):
                        hess[j][k] += h * xi[j] * xi[k]
            for j in range(d):  # no penalty on the bias
                grad[j] += l2 * beta[j]
                hess[j][j] += l2
            for j in range(d + 1):
                for k in range(j):
                    hess[j][k] = hess[k][j]
            step = _solve(hess, grad)
            beta = [b - s for b, s in zip(beta, step, strict=True)]
            if max(abs(s) for s in step) < 1e-8:
                break
        support = [(min(r.x[j] for r in data), max(r.x[j] for r in data)) for j in range(d)]
        return cls(beta[:d], beta[d], mean, scale, support, n, dict(trained_on or {}))

    # --- persistence: the policy logs the hash, so a decision names its model ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MODEL_SCHEMA,
            "features": list(self.features),
            "weights": self.weights,
            "bias": self.bias,
            "mean": self.mean,
            "scale": self.scale,
            "support": [list(s) for s in self.support],
            "n_train": self.n_train,
            "trained_on": self.trained_on,
        }

    @property
    def sha(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return p

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RiskModel:
        if d.get("schema") != MODEL_SCHEMA:
            raise ValueError(f"not a {MODEL_SCHEMA} model: {d.get('schema')!r}")
        expected = [s.name for s in FEATURES]
        if d["features"] != expected:
            raise ValueError(f"model features {d['features']} != {expected}")
        return cls(
            d["weights"],
            d["bias"],
            d["mean"],
            d["scale"],
            [tuple(s) for s in d["support"]],
            d.get("n_train", 0),
            d.get("trained_on", {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> RiskModel:
        return cls.from_dict(json.loads(Path(path).read_text()))
