"""A CPU simulator of one LLM engine behind an AdmitPerf door.

    from admitperf.policies import KvThreshold
    from admitperf.sim import poisson, simulate

    result = simulate(poisson(500, rate=4.0), KvThreshold(threshold=0.9), rule="vllm")
    result.summary()

The engine runs continuous batching with chunked prefill over a fixed KV budget. When
the budget runs out it evicts a running request and recomputes it later, choosing the
victim by vLLM's rule (newest first) or SGLang's (fewest decoded tokens first). Step
times come from a `Cost`. Every request ends as an `admitperf.request/1` record, scored
the way the shared schema says.

`scenario` builds workloads that drift mid-run (tier mix, output length, a burst,
replica loss or addition) to compare a policy that adapts with one that does not.

`summary()` also scores each tier against a hard and a soft SLO (`DEFAULT_SLOS`).

`read_azure` and `read_burstgpt` load the public Azure 2024 and BurstGPT traces (never
committed here). `rate_curve` takes a trace's load shape, and `curve_phases` replays it,
such as a day of the Azure per-minute rate.

Standard library only, like `core`: a simulator anyone can run is the point.
"""

from __future__ import annotations

from admitperf.sim.arrival import Arrival
from admitperf.sim.cluster import Cluster
from admitperf.sim.cost import Cost
from admitperf.sim.engine import Engine
from admitperf.sim.phase import Phase
from admitperf.sim.predict import lookahead
from admitperf.sim.result import SimResult
from admitperf.sim.scenario import SCENARIOS, curve_phases, phased, scenario
from admitperf.sim.simulate import simulate
from admitperf.sim.slo import DEFAULT_SLOS, SLO
from admitperf.sim.target import Target
from admitperf.sim.trace import (
    MOONCAKE_BLOCK_TOKENS,
    poisson,
    rate_curve,
    read_azure,
    read_burstgpt,
    read_copilot,
    read_jsonl,
    read_mooncake,
)

__all__ = [
    "DEFAULT_SLOS",
    "MOONCAKE_BLOCK_TOKENS",
    "SCENARIOS",
    "SLO",
    "Arrival",
    "Cost",
    "Engine",
    "Phase",
    "SimResult",
    "Target",
    "Cluster",
    "curve_phases",
    "lookahead",
    "phased",
    "poisson",
    "rate_curve",
    "read_azure",
    "read_burstgpt",
    "read_copilot",
    "read_jsonl",
    "read_mooncake",
    "scenario",
    "simulate",
]
