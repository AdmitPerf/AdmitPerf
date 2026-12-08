"""The learned policy, its dataset, the off-policy estimate, and the promotion gate."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from admitperf.core.log import Log
from admitperf.learn import Reward, RiskModel, Row, evaluate, promote, rows_from_log, vector
from admitperf.policies import LearnedRisk, NoAdmission
from admitperf.sim import Cost, poisson, simulate


def _m(committed: float, prompt: float = 0.01) -> dict[str, float]:
    return {
        "admitperf:kv_committed": committed,
        "admitperf:prompt_share": prompt,
        "vllm:kv_cache_usage_perc": min(1.0, committed),
        "vllm:num_requests_waiting": 0.0,
        "vllm:num_requests_running": 4.0,
    }


def _truth(x: list[float]) -> float:
    """P(miss) rises steeply past 0.85 committed."""
    return 0.02 if x[0] + x[1] < 0.85 else 0.9


def _logged(n: int, *, cap: float, probe: float, seed: int = 0) -> list[Row]:
    """A cautious logger: admits below `cap`, probes `probe` of the rest."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        x = vector(_m(rng.uniform(0.0, 1.3)))
        assert x is not None
        would = x[0] + x[1] <= cap
        admitted = would or rng.random() < probe
        prop = 1.0 if would else probe
        good = (rng.random() >= _truth(x)) if admitted else None
        rows.append(
            Row(f"r{i}", x, "admit" if would else "reject", admitted, prop, good, "log", None)
        )
    return rows


def _model_with(cut: float) -> RiskModel:
    """A hand-set model: risk crosses 0.5 at kv_committed = cut."""
    d = len(vector(_m(0.5)) or [])
    return RiskModel([40.0] + [0.0] * (d - 1), -40.0 * cut, [0.0] * d, [1.0] * d, [(0.0, 2.0)] * d)


def test_it_refuses_under_pressure_and_admits_below() -> None:
    p = LearnedRisk(model=_model_with(0.8), max_risk=0.5)
    assert p.decide(_m(0.5)).admitted
    assert not p.decide(_m(0.95)).admitted


def test_the_hard_limit_overrides_a_confident_model() -> None:
    p = LearnedRisk(model=_model_with(5.0), max_risk=0.5, max_committed=0.7)
    assert p.decide(_m(0.6)).admitted
    assert not p.decide(_m(0.75)).admitted
    est = evaluate(_logged(500, cap=1.3, probe=0.0), _model_with(5.0), max_risk=0.5, boot=5)
    capped = evaluate(
        _logged(500, cap=1.3, probe=0.0), _model_with(5.0), max_risk=0.5, max_committed=0.7, boot=5
    )
    assert capped.admit_rate < est.admit_rate


def test_a_missing_request_signal_admits() -> None:
    m = _m(0.95)
    del m["admitperf:prompt_share"]
    assert LearnedRisk(model=_model_with(0.8)).decide(m).admitted


def test_defer_when_retry_is_set() -> None:
    d = LearnedRisk(model=_model_with(0.8), retry_after_ms=200).decide(_m(0.95))
    assert d.verdict.value == "defer" and d.retry_after_ms == 200


def test_the_log_names_the_model_not_its_weights(tmp_path: Path) -> None:
    model = _model_with(0.8)
    path = model.save(tmp_path / "m.json")
    with LearnedRisk(model=str(path), log=tmp_path / "d.jsonl") as p:
        p(_m(0.5), request_id="a")
    rec = Log.read(tmp_path / "d.jsonl")[0]
    assert rec["artifact"]["model"] == model.sha == RiskModel.load(path).sha
    assert rec["signals"]["kv_committed"] == pytest.approx(0.5)
    assert rec["enforce"] == 1.0


def test_fit_learns_the_cliff_where_it_has_data() -> None:
    rows = _logged(3000, cap=1.3, probe=0.0)  # admits everything: full support
    m = RiskModel.fit(rows)
    assert m.risk(vector(_m(0.3)) or []) < 0.2
    assert m.risk(vector(_m(1.1)) or []) > 0.7


def test_a_cautious_log_is_blind_past_its_cap_and_probes_fix_it() -> None:
    blind = RiskModel.fit(_logged(3000, cap=0.7, probe=0.0))
    probed = RiskModel.fit(_logged(3000, cap=0.7, probe=0.05), weighted=True)
    hi = vector(_m(1.1)) or []
    assert blind.risk(hi) < 0.3  # it never saw the cliff
    assert probed.risk(hi) > 0.6
    assert not blind.in_support(hi)


def test_ips_is_unbiased_with_probes_and_flags_no_support_without() -> None:
    reward = Reward()
    cand = _model_with(0.85)
    truth_rows = _logged(20000, cap=1.3, probe=0.0, seed=3)
    truth = evaluate(truth_rows, cand, max_risk=0.5, boot=10).ips
    probed = evaluate(_logged(20000, cap=0.7, probe=0.2, seed=3), cand, max_risk=0.5, boot=10)
    assert probed.ips == pytest.approx(truth, abs=0.03)
    assert probed.unsupported == 0.0
    blind = evaluate(_logged(20000, cap=0.7, probe=0.0, seed=3), cand, max_risk=0.5, boot=10)
    assert blind.unsupported > 0.05
    assert reward.refused < 0 < reward.good


def test_promotion_refuses_unsupported_and_degenerate() -> None:
    inc = evaluate(_logged(2000, cap=0.7, probe=0.0), _model_with(0.7), max_risk=0.5, boot=20)
    blind = evaluate(_logged(2000, cap=0.7, probe=0.0), _model_with(1.2), max_risk=0.5, boot=20)
    assert not promote(inc, blind).promote
    assert any("unsupported" in r for r in promote(inc, blind).reasons)
    none = evaluate(_logged(2000, cap=0.7, probe=0.0), _model_with(-1.0), max_risk=0.5, boot=20)
    assert any("reject-all" in r for r in promote(inc, none).reasons)


def test_rows_from_a_simulated_log_carry_probes_and_outcomes(tmp_path: Path) -> None:
    log = tmp_path / "d.jsonl"
    arr = poisson(300, rate=3.0, prompt=(2000, 6000), output=(300, 900), seed=7)
    pol = LearnedRisk(model=_model_with(0.6), max_risk=0.5, enforce=0.8, log=log)
    res = simulate(arr, pol, cost=Cost(kv_tokens=60_000))
    pol.close()
    good = {
        r["request_id"]: r["status"] == "ok" and r["hold_incl_engine_queue_s"] <= 5.0
        for r in res.records()
    }
    rows = rows_from_log(log, good)
    assert len(rows) == 300
    probes = [r for r in rows if r.verdict != "admit" and r.admitted]
    assert probes and all(r.propensity == pytest.approx(0.2) for r in probes)
    assert all(r.good is None for r in rows if not r.admitted)
    assert json.loads(log.read_text().splitlines()[0])["signals"]["prompt_share"] > 0


def test_no_admission_log_also_feeds_the_dataset(tmp_path: Path) -> None:
    log = tmp_path / "d.jsonl"
    pol = NoAdmission(log=log)
    simulate(poisson(50, rate=1.0, seed=1), pol)
    pol.close()
    rows = rows_from_log(log)
    assert len(rows) == 50 and all(r.admitted and r.propensity == 1.0 for r in rows)


def test_an_admission_without_an_outcome_is_unsupported() -> None:
    x = vector(_m(0.1)) or []
    rows = [Row(f"r{i}", x, "admit", True, 1.0, None, "p", None) for i in range(10)]
    est = evaluate(rows, _model_with(1.2), max_risk=0.5, boot=10)
    assert est.admit_rate == 1.0 and est.unsupported == 1.0
