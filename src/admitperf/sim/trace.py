"""Where arrivals come from."""

from __future__ import annotations

import json
import random
from pathlib import Path

from admitperf.sim.arrival import Arrival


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
