"""Where arrivals come from."""

from __future__ import annotations

import csv
import gzip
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


#: Tokens per Mooncake `hash_ids` block; pass as `simulate(block_tokens=...)`.
MOONCAKE_BLOCK_TOKENS = 512


def read_mooncake(
    path: str | Path,
    *,
    since: float = 0.0,
    until: float = math.inf,
    tiers: Mapping[str, float] = _STANDARD,
    seed: int = 0,
) -> list[Arrival]:
    """A Mooncake FAST'25 trace (JSONL: `timestamp` in ms, `input_length`,
    `output_length`, `hash_ids`), with `hash_ids` as each request's prefix `blocks` of
    `MOONCAKE_BLOCK_TOKENS`.

    Download it from github.com/kvcache-ai/Mooncake, `FAST25-release/traces/` (the
    repository's Apache-2.0 licence; the traces state no separate terms; cite Qin et al.,
    FAST 2025); it is never committed here. The trace has no session ids, so turns of
    one conversation arrive at their recorded times and share a prefix only through
    their hashes. Window and tiers work as in `read_azure`.
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            rows.append(
                (
                    float(d["timestamp"]) / 1000,
                    int(d["input_length"]),
                    int(d["output_length"]),
                    tuple(int(h) for h in d["hash_ids"]),
                )
            )
    t0 = min((r[0] for r in rows), default=0.0)
    rng = random.Random(seed)
    names, weights = zip(*tiers.items(), strict=True)
    out: list[Arrival] = []
    for t, prompt, output, blocks in sorted(rows, key=lambda r: r[0]):
        if output > 0 and since <= t - t0 < until:
            tier = rng.choices(names, weights)[0]
            out.append(Arrival(f"r{len(out)}", t - t0 - since, prompt, output, tier, blocks=blocks))
    return out


def read_copilot(
    path: str | Path,
    *,
    sessions: int | None = None,
    since: float = 0.0,
    until: float = math.inf,
    tier: str = "standard",
    block_tokens: int = 16,
) -> list[Arrival]:
    """GitHub Copilot coding-agent sessions (`shard-*.jsonl.gz`, one session per line),
    one turn per successful LLM call, from a shard or a directory of them.

    Download a day from the AzurePublicDataset release `ghcp-coding-agent-2026` (CC BY
    4.0; cite Liu et al., arXiv 2608.00101); it is never committed here. `sessions`
    keeps the first that many, in file order: a day is 1.77M calls.

    Times are in seconds from the first call's start. A date partition can hold a
    session whose calls fall on another day (1 of 200 sampled was dated two days
    earlier), so `since` and `until`, in seconds from that start, keep the sessions
    whose first call starts in the window, timed from `since`. A call's `timestamp` is read as
    when it finished and `duration_ms` back from it as when it started: as finish
    times, 0.04% of consecutive calls in a sampled shard overlap, against 31% as start
    times. A call arrives `think_s` after the one before finishes, the gap in the trace,
    0 where calls overlapped, since the simulator runs a session's calls in order.

    The trace has no hashes, so every call's prefix `blocks` are its session's blocks
    by position: each prompt is taken to extend the session's context so far, and the
    engine decides what is still cached. Over the week, 540.95B of the 631.4B prompt
    tokens were cached in production (the dataset card), so most calls do extend it;
    where an agent rewrote its context this overstates reuse.
    """
    p = Path(path)
    shards = sorted(p.glob("shard-*.jsonl*")) if p.is_dir() else [p]
    raw: list[tuple[str, list[tuple[float, float, int, int]]]] = []
    for shard in shards:
        opener = gzip.open if shard.suffix == ".gz" else open
        with opener(shard, "rt") as f:
            for line in f:
                if sessions is not None and len(raw) >= sessions:
                    break
                s = json.loads(line)
                calls = []
                for turn in s.get("turns") or []:
                    for c in turn.get("llm_calls") or []:
                        tok = c.get("tokens") or {}
                        prompt, output = tok.get("prompt"), tok.get("completion")
                        if c.get("result") != "Success" or not isinstance(prompt, int):
                            continue
                        if not isinstance(output, int) or prompt <= 0 or output <= 0:
                            continue
                        end = _utc(c["timestamp"])
                        start = end - float(c.get("duration_ms") or 0.0) / 1000
                        calls.append((start, end, prompt, output))
                if calls:
                    raw.append((str(s["session_id"]), sorted(calls)))
        if sessions is not None and len(raw) >= sessions:
            break
    t0 = min((calls[0][0] for _, calls in raw), default=0.0) + since
    out: list[Arrival] = []
    for n, (sid, calls) in enumerate(raw):
        if not 0 <= calls[0][0] - t0 < until - since:
            continue
        base = n << 32
        prev_end: float | None = None
        for k, (start, end, prompt, output) in enumerate(calls):
            think = 0.0 if prev_end is None else max(0.0, start - prev_end)
            blocks = tuple(range(base, base + prompt // block_tokens))
            out.append(Arrival(f"{sid}:{k}", start - t0, prompt, output, tier, sid, think, blocks))
            prev_end = end
    out.sort(key=lambda a: a.t)
    return out


def _utc(stamp: str) -> float:
    """An RFC 3339 UTC time with up to nanoseconds, as POSIX seconds."""
    whole, _, frac = stamp.rstrip("Z").partition(".")
    base = datetime.fromisoformat(whole + "+00:00").timestamp()
    return base + (float("0." + frac) if frac else 0.0)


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
