"""Knobs and artifacts — what a control plane may change, and how it reaches the request path."""

from __future__ import annotations

import subprocess
import sys

import pytest

from admitperf import Artifact, Knob, Policy
from admitperf.core.log import Log
from admitperf.core.signals import KV_PRESSURE
from admitperf.learn.dataset import rows_from_records
from admitperf.policies import KvThreshold, QueueDepth

BUSY = {"vllm:kv_cache_usage_perc": 0.95, "vllm:num_requests_waiting": 40.0}
IDLE = {"vllm:kv_cache_usage_perc": 0.10, "vllm:num_requests_waiting": 0.0}


class Tiered(Policy):
    name = "tiered"
    knobs = {
        "threshold": Knob(0.0, 1.0),
        "reserved": Knob(0.0, 0.5, default=0.2, locked=True),
        "retry_after_ms": Knob(0, 10_000, default=0, integer=True),
    }

    def decide(self, metrics):
        if KV_PRESSURE.read(metrics) >= self.threshold - self.reserved:
            return self.reject("kv_pressure")
        return self.admit()


class Coin(Policy):
    name = "coin"

    def decide(self, metrics):
        return self.maybe(self.p, "kv_pressure")


# --------------------------------------------------------------------------
# Declaring
# --------------------------------------------------------------------------


def test_knobs_read_as_plain_attributes_and_are_logged_as_params(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with Tiered(threshold=0.9, log=path) as p:
        assert (p.threshold, p.reserved, p.retry_after_ms) == (0.9, 0.2, 0)
        p(IDLE, request_id="r")
    rec = Log.read(path)[0]
    assert rec["params"] == {"threshold": 0.9, "reserved": 0.2, "retry_after_ms": 0}
    assert rec["artifact"]["version"] == p.artifact.version
    assert rec["artifact"]["source"] == "static"


def test_a_knob_out_of_bounds_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match=r"'threshold'=1.5 is outside"):
        Tiered(threshold=1.5)
    with pytest.raises(ValueError, match="needs knobs"):
        Tiered()


def test_an_integer_knob_takes_an_integral_float_and_refuses_a_fraction() -> None:
    """Hosts configured from the environment pass numbers as floats."""
    assert Tiered(threshold=0.9, retry_after_ms=200.0).retry_after_ms == 200
    with pytest.raises(ValueError, match="must be an integer"):
        Tiered(threshold=0.9, retry_after_ms=200.5)


def test_reversed_bounds_are_a_declaration_error() -> None:
    with pytest.raises(ValueError, match="reversed"):
        Knob(1.0, 0.0)


def test_shipped_policies_declare_their_knobs() -> None:
    assert set(KvThreshold.knobs) == {"threshold"}
    assert QueueDepth(max_waiting=8).retry_after_ms == 0


# --------------------------------------------------------------------------
# Installing
# --------------------------------------------------------------------------


def test_install_swaps_knobs_and_changes_behaviour() -> None:
    p = KvThreshold(threshold=0.99)
    assert p(BUSY, request_id="r").admitted
    installed = p.install(Artifact({"threshold": 0.9}, source="bandit"))
    assert not p(BUSY, request_id="r").admitted
    assert installed is p.artifact and installed.source == "bandit"


def test_the_version_is_a_content_hash() -> None:
    a = Artifact({"threshold": 0.9, "x": 1.0}, source="a")
    b = Artifact({"x": 1.0, "threshold": 0.9}, source="b")
    assert a.version == b.version
    assert a.version != Artifact({"threshold": 0.8, "x": 1.0}).version


def test_a_bad_artifact_is_refused_and_the_old_one_keeps_running() -> None:
    p = Tiered(threshold=0.9)
    before = p.artifact
    for bad, match in [
        ({"threshold": 1.2}, "outside"),
        ({"nope": 1.0}, "undeclared"),
        ({"reserved": 0.0}, "locked"),
    ]:
        with pytest.raises(ValueError, match=match):
            p.install(Artifact(bad))
        assert p.artifact is before


def test_a_deployment_can_lock_a_knob_the_class_leaves_open() -> None:
    p = Tiered(threshold=0.9, lock=("threshold",))
    with pytest.raises(ValueError, match="locked"):
        p.install(Artifact({"threshold": 0.8}))
    p.install(Artifact({"threshold": 0.9, "retry_after_ms": 50}))  # unchanged is fine
    with pytest.raises(ValueError, match="undeclared"):
        Tiered(threshold=0.9, lock=("nope",))


def test_omitted_knobs_keep_their_value() -> None:
    p = Tiered(threshold=0.9, retry_after_ms=100)
    p.install(Artifact({"threshold": 0.8}))
    assert (p.threshold, p.retry_after_ms) == (0.8, 100)


# --------------------------------------------------------------------------
# Logged probability
# --------------------------------------------------------------------------


def test_a_deterministic_policy_logs_p_admit_from_the_enforce_split(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with KvThreshold(threshold=0.9, log=path, enforce=0.8) as p:
        p(BUSY, request_id="a")
        p(IDLE, request_id="b")
    refused, admitted = Log.read(path)
    assert refused["p_admit"] == pytest.approx(0.2)
    assert admitted["p_admit"] == 1.0 and admitted["admitted"] is True


def test_maybe_admits_at_its_probability_and_logs_it(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with Coin(p=0.3, log=path) as p:
        admitted = sum(p(BUSY, request_id=f"r{i}").admitted for i in range(2000))
    assert 450 < admitted < 750
    recs = Log.read(path)
    assert all(r["p_admit"] == pytest.approx(0.3) for r in recs)
    assert sum(r["admitted"] for r in recs) == admitted


def test_maybe_and_enforce_combine_into_one_propensity(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with Coin(p=0.5, log=path, enforce=0.5) as p:
        p(BUSY, request_id="r")
    assert Log.read(path)[0]["p_admit"] == pytest.approx(0.75)


def test_maybe_at_certainty_is_an_admit() -> None:
    assert all(Coin(p=1.0)(BUSY, request_id=f"r{i}").admitted for i in range(20))
    assert not any(Coin(p=0.0)(BUSY, request_id=f"r{i}").admitted for i in range(20))


def test_the_draw_is_deterministic_in_the_request_id() -> None:
    p = Coin(p=0.5)
    first = [p(BUSY, request_id=f"r{i}").admitted for i in range(100)]
    assert first == [p(BUSY, request_id=f"r{i}").admitted for i in range(100)]


def test_without_a_request_id_the_logged_probability_is_the_certain_outcome(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with Coin(p=0.3, log=path, enforce=0.5) as p:
        d = p(BUSY)
    rec = Log.read(path)[0]
    assert rec["p_admit"] == (1.0 if d.admitted else 0.0)


def test_p_admit_on_an_admit_or_out_of_range_is_refused() -> None:
    from admitperf.core.decision import Decision
    from admitperf.core.verdict import Verdict

    with pytest.raises(ValueError, match="already certain"):
        Decision(Verdict.ADMIT, p_admit=0.5)
    with pytest.raises(ValueError, match=r"p_admit must be in \[0, 1\]"):
        Decision(Verdict.REJECT, "kv_pressure", p_admit=1.5)


def test_the_dataset_reads_the_logged_propensity(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with Coin(p=0.4, log=path) as p:
        for i in range(20):
            p(
                {**BUSY, "admitperf:kv_committed": 0.9, "admitperf:prompt_share": 0.01},
                request_id=f"r{i}",
            )
    rows = rows_from_records(Log.read(path))
    assert rows and all(r.propensity == pytest.approx(0.4) for r in rows)


# --------------------------------------------------------------------------
# Boundary
# --------------------------------------------------------------------------


def test_knobs_and_artifacts_import_without_third_party_packages() -> None:
    code = (
        "import sys\n"
        "from admitperf.core import Artifact, Knob\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('click', 'numpy', 'yaml')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_an_enforce_share_finer_than_the_split_logs_what_was_enforced(tmp_path) -> None:
    path = tmp_path / "d.jsonl"
    with KvThreshold(threshold=0.9, log=path, enforce=0.9995) as p:
        for i in range(200):
            p(BUSY, request_id=f"r{i}")
    recs = Log.read(path)
    assert all(r["enforced"] for r in recs)
    assert all(r["p_admit"] == 0.0 and r["enforce"] == 1.0 for r in recs)
