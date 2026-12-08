"""The signals AdmitPerf ships.

Data, not a class. Each one is a promise that two deployments reporting the same
number mean the same thing, so adding one is a deliberate act — and a promise
nobody checks is worse than no entry.

A host whose metrics are named differently does not edit this file:

    from admitperf.core.signals import KV_PRESSURE
    KV_PRESSURE.add_source("acme.cache.used_frac")
"""

from __future__ import annotations

from collections.abc import Mapping

from admitperf.core.signal import Signal
from admitperf.core.window import SUFFIX


def _dcgm_gpu_util(m: Mapping[str, float]) -> float:
    """DCGM reports 0-100; this signal is a fraction. A host should not have to know
    that 94.0 means 0.94 here, and every host getting it wrong differently is how a
    shared name stops meaning anything."""
    return m["DCGM_FI_DEV_GPU_UTIL"] / 100.0


#: The counters `PREFIX_HIT_RATE` needs windowed. Pass to `Window`.
PREFIX_COUNTERS = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")


def _vllm_prefix_hit_rate_window(m: Mapping[str, float]) -> float:
    """The rate over the last window, when the metrics went through a `Window`.
    Tried first: a cumulative rate moves less the longer the engine runs."""
    hits, queries = PREFIX_COUNTERS
    return m[hits + SUFFIX] / m[queries + SUFFIX]


def _vllm_prefix_hit_rate(m: Mapping[str, float]) -> float:
    """Two counters, not a gauge. Cumulative since start: the fallback when the
    metrics were not windowed."""
    hits, queries = PREFIX_COUNTERS
    return m[hits] / m[queries]


def vllm_scrape(*, kv_usage: float, waiting: int, running: int) -> dict[str, float]:
    """What a vLLM `/metrics` scrape reports for an engine in this state.

    For the simulator: a policy run there reads the same names, through the same
    sources, as it would on a real engine, so nothing about it changes between the two.
    """
    return {
        "vllm:kv_cache_usage_perc": kv_usage,
        "vllm:num_requests_waiting": float(waiting),
        "vllm:num_requests_running": float(running),
    }


def _replay_kv_committed(m: Mapping[str, float]) -> float:
    """The admission-control replay proxy's estimate: KV in use plus prompts sent but not
    yet prefilled, over the pinned capacity."""
    return m["acr:used_est"] / m["acr:C"]


def _replay_prompt_share(m: Mapping[str, float]) -> float:
    return m["acr:cand_prompt"] / m["acr:C"]


KV_PRESSURE = Signal(
    "kv_pressure",
    # vLLM renamed gpu_cache_usage_perc -> kv_cache_usage_perc. Listing both makes a
    # version difference a non-event instead of a portability failure.
    ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
    lo=0.0,
    hi=1.0,
    help="Share of the KV cache in use. The signal most policies watch, and the one "
    "that silently stays flat on a small model or short requests.",
)

QUEUE_DEPTH = Signal(
    "queue_depth",
    ["vllm:num_requests_waiting"],
    lo=0.0,
    help="Requests accepted by the engine but not yet running.",
)

RUNNING = Signal(
    "running",
    ["vllm:num_requests_running"],
    lo=0.0,
    help="Requests executing now. Against a known concurrency cap this distinguishes "
    "a full batch from a backed-up queue.",
)

GPU_UTIL = Signal(
    "gpu_util",
    [_dcgm_gpu_util],
    lo=0.0,
    hi=1.0,
    help="GPU busy fraction. No surveyed admission policy reads hardware telemetry; "
    "it tells compute-bound from memory-bound, which decides whether a KV-pressure "
    "policy is the right instrument at all.",
)

PREFIX_HIT_RATE = Signal(
    "prefix_hit_rate",
    [_vllm_prefix_hit_rate_window, _vllm_prefix_hit_rate],
    lo=0.0,
    hi=1.0,
    help="Share of prompt tokens served from cache. Pairs with kv_pressure: high use "
    "with high reuse is healthy, high use with low reuse is congestion.",
)

KV_COMMITTED = Signal(
    "kv_committed",
    ["admitperf:kv_committed", _replay_kv_committed],
    lo=0.0,
    help="KV in use plus the prompts already sent but not yet prefilled, as a share of "
    "capacity. kv_pressure lags admission by a prefill; this does not, so it can pass 1.0 "
    "when the gateway has committed more than fits.",
)

PROMPT_SHARE = Signal(
    "prompt_share",
    ["admitperf:prompt_share", _replay_prompt_share],
    lo=0.0,
    help="The candidate request's prompt as a share of KV capacity. A request signal, not "
    "an engine one: the host supplies it per decision.",
)

TIER_RANK = Signal(
    "tier_rank",
    ["admitperf:tier_rank"],
    lo=0.0,
    help="The candidate request's tier, as a rank: 0 is the most important. A request "
    "signal the host supplies per decision.",
)

ELAPSED = Signal(
    "elapsed_s",
    ["admitperf:elapsed_s"],
    lo=0.0,
    help="Seconds since the candidate request first arrived, so a deferred request's "
    "wait counts against its TTFT. A request signal.",
)

SLO_TTFT = Signal(
    "slo_ttft_s",
    ["admitperf:slo_ttft_s"],
    lo=0.0,
    help="The candidate request's TTFT objective in seconds; 0 or absent means none. "
    "A request signal, as llm-d reads it from a header.",
)

SLO_TPOT = Signal(
    "slo_tpot_s",
    ["admitperf:slo_tpot_s"],
    lo=0.0,
    help="The candidate request's TPOT objective in seconds; 0 or absent means none.",
)

PREDICTED_TTFT = Signal(
    "predicted_ttft_s",
    ["admitperf:predicted_ttft_s"],
    lo=0.0,
    help="A predictor's TTFT for the candidate if sent now, in seconds from now. Produced "
    "by a model outside the policy (llm-d's online-trained one, or the simulator's "
    "lookahead), so its errors are the predictor's, not the policy's.",
)

PREDICTED_TPOT = Signal(
    "predicted_tpot_s",
    ["admitperf:predicted_tpot_s"],
    lo=0.0,
    help="A predictor's TPOT for the candidate if sent now, in seconds.",
)

#: Every shipped signal. The log records all of them per decision, not only the ones
#: a policy read — which is what lets a report say "your signal never moved but queue
#: depth hit 61", and what makes replaying another policy over the same log possible.
ALL: tuple[Signal, ...] = (
    KV_PRESSURE,
    QUEUE_DEPTH,
    RUNNING,
    GPU_UTIL,
    PREFIX_HIT_RATE,
    KV_COMMITTED,
    PROMPT_SHARE,
    TIER_RANK,
    ELAPSED,
    SLO_TTFT,
    SLO_TPOT,
    PREDICTED_TTFT,
    PREDICTED_TPOT,
)
