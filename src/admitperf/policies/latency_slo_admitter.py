"""Refuse a sheddable request only when nothing predicts it can meet its SLO."""

from __future__ import annotations

from collections.abc import Mapping

from admitperf.core.decision import Decision
from admitperf.core.knob import Knob
from admitperf.core.policy import Policy
from admitperf.core.signals import (
    ELAPSED,
    KV_PRESSURE,
    PREDICTED_TPOT,
    PREDICTED_TTFT,
    QUEUE_DEPTH,
    RUNNING,
    SLO_TPOT,
    SLO_TTFT,
    TIER_RANK,
)


class LatencySloAdmitter(Policy):
    """llm-d's `latency-slo-admitter`, a fixed rule over predicted latency.

    Ported from llm-d-router commit 03ba2b3 (Apache-2.0):
    `pkg/epp/framework/plugins/requesthandling/admitter/latencyslo/plugin.go`, with the
    validity test from `dataproducer/predictedlatency/prediction.go` `validatePrediction`.
    The rule admits every request that is not sheddable or carries no SLO. A sheddable
    one is refused only when the prediction is invalid, the engine is not idle, and
    the engine is not cold. A prediction is valid when `slo_ttft - elapsed -
    predicted_ttft > 0` and, when `streaming`, `predicted_tpot < slo_tpot * buffer`.

    The learned part of llm-d is the predictor, not this rule. Here the prediction is
    an input signal (`predicted_ttft_s`, `predicted_tpot_s`), so the rule never learns.
    It measures nothing when no predictor supplies those signals: it then admits
    everything, as llm-d does without predictions.

    Deviations from llm-d:

    - One endpoint. AdmitPerf's metrics describe one engine or the whole cluster as a
      pool (`sim.Cluster` included), so "no endpoint is valid, idle or cold" becomes
      "the pool is not". With `sim.lookahead` on a `Cluster`, the prediction is for
      the replica the router would pick.
    - Sheddable means `tier_rank >= sheddable_rank`. llm-d sheds priority < 0.
    - Idle means no running and no waiting requests. llm-d counts the requests its
      router dispatched to the endpoint, which the engine's queue stands in for.
    - The pod's minimum TPOT SLO over its running requests is not modelled: the TPOT
      test uses the candidate's own SLO.
    - A refusal is `deadline_infeasible` (503). llm-d answers 429 `rejected-saturated`.
    - llm-d's constants are knobs without defaults, per the fidelity rule: it uses
      `cold_kv=0.02` and `buffer=1`.
    """

    name = "llmd_latency_slo"
    signal_quantity = "wait_estimate"
    slo_awareness = "deadline"
    signal_structure = "scalar"
    knobs = {
        "sheddable_rank": Knob(0, 100, integer=True, doc="tiers at or above this rank shed"),
        "cold_kv": Knob(0.0, 1.0, doc="KV use below which predictions are not trusted"),
        "buffer": Knob(0.01, 100.0, doc="multiplies the TPOT SLO before the test"),
    }

    sheddable_rank: int
    cold_kv: float
    buffer: float
    streaming: bool = True

    def decide(self, metrics: Mapping[str, float]) -> Decision:
        rank = TIER_RANK.read(metrics)
        if rank is None or rank < self.sheddable_rank:
            return self.admit()
        ttft_slo = SLO_TTFT.read(metrics) or 0.0
        tpot_slo = SLO_TPOT.read(metrics) or 0.0
        if not (ttft_slo > 0 or tpot_slo > 0):
            return self.admit()
        ttft = PREDICTED_TTFT.read(metrics)
        tpot = PREDICTED_TPOT.read(metrics)
        if ttft is None or (self.streaming and tpot is None):
            return self.admit()
        elapsed = ELAPSED.read(metrics) or 0.0
        valid = ttft_slo - elapsed - ttft > 0
        if self.streaming and tpot is not None:
            valid = valid and tpot < tpot_slo * self.buffer
        running, waiting = RUNNING.read(metrics), QUEUE_DEPTH.read(metrics)
        idle = running == 0 and waiting == 0
        kv = KV_PRESSURE.read(metrics)
        cold = kv is not None and kv < self.cold_kv
        if not valid and not idle and not cold:
            return self.reject("deadline_infeasible")
        return self.admit()
