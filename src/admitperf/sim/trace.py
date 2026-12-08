"""Where arrivals come from."""

from __future__ import annotations

import csv
import json
import math
import random
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path

from admitperf.sim.arrival import Arrival

_STANDARD: Mapping[str, float] = {"standard": 1.0}


def poisson(
    n: int,
    rate: float,
    *,
    prompt: tuple[int, int] = (1024, 8192),
    output: tuple[int, int] = (128, 1024),
    seed: int = 0,
) -> list[Arrival]:
    """`n` arrivals at `rate` per second, lengths uniform in the given ranges.

    Seeded, so the same call gives the same trace in every process and every policy in
    a comparison faces exactly the same requests.
    """
    rng = random.Random(seed)
    t = 0.0
    out = []
    for i in range(n):
        t += rng.expovariate(rate)
        out.append(Arrival(f"r{i}", t, rng.randint(*prompt), rng.randint(*output)))
    return out


def read_jsonl(path: str | Path) -> list[Arrival]:
    """One request per line: `t_arr` (or `t`), `prompt_tokens`, `output_tokens`, and an
    optional `request_id`. Extra fields are ignored."""
    out = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(
            Arrival(
                str(d.get("request_id", f"r{i}")),
                float(d["t_arr"] if "t_arr" in d else d["t"]),
                int(d["prompt_tokens"]),
                int(d["output_tokens"]),
            )
        )
    return out


def read_azure(
    path: str | Path,
    *,
    since: float = 0.0,
    until: float = math.inf,
    tiers: Mapping[str, float] = _STANDARD,
    seed: int = 0,
) -> list[Arrival]:
    """The Azure LLM inference trace 2024 (CSV: `TIMESTAMP`, `ContextTokens`,
    `GeneratedTokens`), with times in seconds from the trace's first row.

    Download it from github.com/Azure/AzurePublicDataset (CC BY 4.0; cite DynamoLLM,
    HPCA 2025); it is never committed here. `since`/`until` keep a window of the trace,
    in seconds from its start, and the kept times restart at `since`. The trace has no
    tiers, so each request draws one from `tiers` (name to weight), seeded.
    """
    with Path(path).open(newline="") as f:
        rows = [
            (
                datetime.fromisoformat(d["TIMESTAMP"]).timestamp(),
                int(d["ContextTokens"]),
                int(d["GeneratedTokens"]),
            )
            for d in csv.DictReader(f)
        ]
    return _arrivals(rows, min((r[0] for r in rows), default=0.0), since, until, tiers, seed)


def read_burstgpt(
    path: str | Path,
    *,
    model: str | None = None,
    since: float = 0.0,
    until: float = math.inf,
    tiers: Mapping[str, float] = _STANDARD,
    seed: int = 0,
) -> list[Arrival]:
    """A BurstGPT trace (CSV: `Timestamp` in seconds, `Model`, `Request tokens`,
    `Response tokens`, ...), with times in seconds from the trace's first row, so a
    `model` filter keeps the trace's clock.

    Download it from github.com/HPMLL/BurstGPT (CC BY 4.0); it is never committed here.
    `model` keeps one model's requests (`ChatGPT` or `GPT-4`). Window and tiers work as
    in `read_azure`.
    """
    with Path(path).open(newline="") as f:
        rows = [
            (float(d["Timestamp"]), int(d["Request tokens"]), int(d["Response tokens"]), d["Model"])
            for d in csv.DictReader(f)
        ]
    t0 = min((r[0] for r in rows), default=0.0)
    kept = [r[:3] for r in rows if model is None or r[3] == model]
    return _arrivals(kept, t0, since, until, tiers, seed)


def rate_curve(arrivals: Iterable[Arrival], *, bin_s: float = 60.0) -> list[float]:
    """Arrivals per second in each `bin_s` bin, from time 0 to the last arrival: the
    load shape of a trace, such as the Azure per-minute rate, to replay with
    `scenario.curve_phases`."""
    ts = [a.t for a in arrivals]
    if not ts:
        return []
    counts = [0] * (int(max(ts) // bin_s) + 1)
    for t in ts:
        counts[int(t // bin_s)] += 1
    return [c / bin_s for c in counts]


def _arrivals(
    rows: list[tuple[float, int, int]],
    t0: float,
    since: float,
    until: float,
    tiers: Mapping[str, float],
    seed: int,
) -> list[Arrival]:
    # A request that generated no tokens failed upstream (BurstGPT says so for its
    # zero-response rows), so it says nothing about serving cost and is dropped.
    rows = sorted(r for r in rows if r[2] > 0)
    if not rows:
        return []
    rng = random.Random(seed)
    names, weights = zip(*tiers.items(), strict=True)
    out: list[Arrival] = []
    for t, prompt, output in rows:
        if since <= t - t0 < until:
            tier = rng.choices(names, weights)[0]
            out.append(Arrival(f"r{len(out)}", t - t0 - since, prompt, output, tier))
    return out
