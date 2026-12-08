"""Trace loaders read the public CSV layouts, and a measured load shape replays."""

from __future__ import annotations

from pathlib import Path

import pytest

from admitperf.sim import (
    Arrival,
    Phase,
    curve_phases,
    phased,
    rate_curve,
    read_azure,
    read_burstgpt,
)

# Made-up rows in each trace's published column layout; no real trace data.
AZURE = """TIMESTAMP,ContextTokens,GeneratedTokens
2024-05-12 00:00:01.500000+00:00,800,20
2024-05-12 00:00:00.250000+00:00,1452,3
2024-05-12 00:00:03.000000+00:00,600,0
2024-05-12 00:01:10.250000+00:00,2007,403
"""

BURSTGPT = """Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type
5,ChatGPT,472,18,490,Conversation log
45,GPT-4,1087,230,1317,Conversation log
50,ChatGPT,37,0,37,API log
118,ChatGPT,417,276,693,API log
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_azure_times_start_at_the_first_request_and_failures_are_dropped(
    tmp_path: Path,
) -> None:
    arr = read_azure(_write(tmp_path, "azure.csv", AZURE))
    assert [(a.t, a.prompt_tokens, a.output_tokens) for a in arr] == [
        (0.0, 1452, 3),
        (1.25, 800, 20),
        (70.0, 2007, 403),
    ]
    assert [a.request_id for a in arr] == ["r0", "r1", "r2"]
    assert {a.tier for a in arr} == {"standard"}


def test_a_window_keeps_its_requests_and_restarts_the_clock(tmp_path: Path) -> None:
    arr = read_azure(_write(tmp_path, "azure.csv", AZURE), since=1.0, until=60.0)
    assert [(a.request_id, a.t, a.prompt_tokens) for a in arr] == [("r0", 0.25, 800)]


def test_burstgpt_reads_seconds_and_filters_by_model(tmp_path: Path) -> None:
    p = _write(tmp_path, "burst.csv", BURSTGPT)
    assert [(a.t, a.prompt_tokens, a.output_tokens) for a in read_burstgpt(p)] == [
        (0.0, 472, 18),
        (40.0, 1087, 230),
        (113.0, 417, 276),
    ]
    assert [a.t for a in read_burstgpt(p, model="ChatGPT")] == [0.0, 113.0]


def test_a_model_filter_keeps_the_trace_clock_for_windows(tmp_path: Path) -> None:
    p = _write(tmp_path, "burst.csv", BURSTGPT)
    assert [a.t for a in read_burstgpt(p, model="GPT-4")] == [40.0]
    assert read_burstgpt(p, model="GPT-4", until=30.0) == []


def test_tiers_are_drawn_by_weight_and_seeded(tmp_path: Path) -> None:
    p = _write(tmp_path, "burst.csv", BURSTGPT)
    mix = {"critical": 0.5, "batch": 0.5}
    a = read_burstgpt(p, tiers=mix, seed=3)
    assert a == read_burstgpt(p, tiers=mix, seed=3)
    assert {x.tier for x in a} <= {"critical", "batch"}


def test_rate_curve_counts_arrivals_per_bin() -> None:
    arr = [Arrival(f"r{i}", t, 10, 10) for i, t in enumerate([0.0, 30.0, 59.9, 125.0])]
    assert rate_curve(arr, bin_s=60.0) == [3 / 60, 0.0, 1 / 60]
    assert rate_curve([]) == []


def test_curve_phases_keep_the_shape_at_the_requested_mean_rate() -> None:
    phases = curve_phases([1.0, 3.0, 0.0], bin_s=60.0, mean_rate=2.0, speedup=10.0)
    assert [p.rate for p in phases] == [1.5, 4.5, 0.0]
    assert [p.duration_s for p in phases] == [6.0, 6.0, 6.0]
    with pytest.raises(ValueError, match="at least one bin"):
        curve_phases([0.0, 0.0])


def test_a_quiet_phase_has_no_arrivals() -> None:
    arr, _ = phased([Phase(10.0, 5.0), Phase(10.0, 0.0), Phase(10.0, 5.0)], seed=1)
    assert arr and not [a for a in arr if 10.0 <= a.t < 20.0]
    assert any(a.t >= 20.0 for a in arr)
    with pytest.raises(ValueError, match="rate"):
        Phase(10.0, -1.0)
