"""A latency predictor for the simulator: run the engine forward without new arrivals."""

from __future__ import annotations

import copy

from admitperf.sim.cluster import Cluster
from admitperf.sim.engine import Engine
from admitperf.sim.request import SimRequest

#: Tokens after the first that the TPOT prediction averages over.
TPOT_TOKENS = 16


def lookahead(
    engine: Engine | Cluster, r: SimRequest, *, max_steps: int = 20_000
) -> dict[str, float]:
    """The TTFT and TPOT `r` would see if sent now and nothing else arrived.

    A copy of the engine (or cluster, where the router places `r`), with `r` queued,
    is stepped until `r` has its first token and
    up to `TPOT_TOKENS` more. It knows the engine's exact state, so it is better than a
    learned predictor on the current load and blind to the load still to come. Returns
    nothing when `r` gets no token within `max_steps`, which the caller reads as no
    prediction.
    """
    e = copy.deepcopy(engine)
    me = SimRequest(r.arrival)
    e.submit(me)
    start = e.now
    for _ in range(max_steps):
        if e.idle:
            break
        e.step()
        if me.t_first is not None and (me.finished or me.generated > TPOT_TOKENS):
            break
    if me.t_first is None:
        return {}
    ttft = me.t_first - start
    last = me.t_last if me.t_last is not None else me.t_first
    tpot = (last - me.t_first) / (me.generated - 1) if me.generated > 1 else 0.0
    return {"admitperf:predicted_ttft_s": ttft, "admitperf:predicted_tpot_s": tpot}
