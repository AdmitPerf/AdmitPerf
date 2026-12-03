"""The CLI. Three verbs, and none of them is in a request path.

    admitperf demo                                  try it, no GPU needed
    admitperf watch http://host:8000/metrics --for 1h -o trace.jsonl
    admitperf report trace.jsonl
    admitperf compare baseline.jsonl with-policy.jsonl
    admitperf sim -p no_admission -p kv_threshold:threshold=0.8
    admitperf dashboard

`admitperf.core` never fetches anything, because a network round trip has no place
on an admission decision. These commands run out of band, so `watch` scraping a
metrics endpoint for you is a convenience rather than a contradiction.

Nothing here provisions, serves, or generates load. That is your infra's job — every
command below reads or writes an AdmitPerf LOG, and nothing else. A load generator
lived here briefly and was wrong: offering traffic has nothing to do with admission
policies, and its presence implied AdmitPerf was a test harness rather than a library
you call from your own gateway. It is now infra/scripts/load.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click

from admitperf import __version__


def _seconds(text: str) -> float:
    """`90`, `30s`, `15m`, `2h` — because `--for 3600` is how you mean an hour and
    type a mistake."""
    units = {"s": 1, "m": 60, "h": 3600}
    if text and text[-1] in units:
        return float(text[:-1]) * units[text[-1]]
    return float(text)


@click.group()
@click.version_option(__version__)
def main() -> None:
    """Standardized admission control for LLM inference."""


@main.command()
@click.argument("url")
@click.option("--for", "duration", default="60s", show_default=True, help="90s · 15m · 2h")
@click.option("--every", default=1.0, show_default=True, help="seconds between scrapes")
@click.option("-o", "--out", default="trace.jsonl", show_default=True)
def watch(url: str, duration: str, every: float, out: str) -> None:
    """Record what your cluster is doing. No code in your request path.

    \b
      admitperf watch http://localhost:8000/metrics --for 1h -o trace.jsonl

    Answers the question no surveyed paper answers — could a policy have fired
    here, and which signal actually moved — before you change any code.
    """
    from admitperf.watch import Watch

    seconds = _seconds(duration)
    click.echo(f"watching {url} every {every:g}s for {seconds:g}s -> {out}")
    w = Watch(url, out, interval=every).run(seconds)
    click.echo(f"{w.samples} samples, {w.failures} failed scrape(s)")
    if w.samples == 0:
        raise SystemExit(f"nothing was recorded. Is {url} reachable and serving Prometheus text?")
    click.echo(f"\n  admitperf report {out}")


@main.command()
@click.argument("log", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--check",
    is_flag=True,
    help="exit non-zero unless the log can support a claim about the policy",
)
def report(log: str, check: bool) -> None:
    """The finding from a log.

    \b
      admitperf report trace.jsonl
      admitperf report decisions.jsonl --check     # for CI
    """
    from admitperf.report import Report

    r = Report.from_log(log)
    click.echo(r.text())
    if check and r.verdict() != "LIVE":
        raise SystemExit(f"verdict is {r.verdict()}: this log cannot support a claim")


@main.command("experiments")
def list_experiments() -> None:
    """Every experiment found under this directory, and its runs."""
    from admitperf.discover import experiments

    found = experiments()
    if not found:
        click.echo("no logs here. `admitperf demo --repeats 5` makes some.")
        return
    for name, exp in sorted(found.items()):
        click.echo(f"\n{name}   ({exp.runs} run(s))")
        if exp.notes:
            click.echo(f"  {exp.notes}")
        for runs in exp.policies.values():
            click.echo(f"    {runs.label}")
        if exp.baseline is None:
            click.echo("    !! no baseline, so nothing can be compared against")


@main.command()
@click.option("--repeats", default=1, show_default=True, help="runs per policy")
@click.option(
    "-o",
    "--out",
    default="experiments",
    show_default=True,
    help="logs land in <out>/<experiment>/<policy>/r<n>.jsonl",
)
def demo(repeats: int, out: str) -> None:
    """Try the whole thing in one command. No GPU, no cluster, no config.

    \b
      admitperf demo
      admitperf demo --repeats 5

    Drives identical traffic through a simulated engine three times — admitting
    everything, with a KV-pressure threshold, and with a queue bound derived from the
    SLO — then compares the reports.

    A demo, not an experiment runner: it takes no engine URL and no workload, because
    AdmitPerf does not generate load. Against a real cluster your own load generator
    drives traffic and `admitperf watch` records it.
    """
    from admitperf.demo import main as run_demo

    run_demo(repeats=repeats, out=out, echo=click.echo)


@main.command()
@click.argument("baseline", type=click.Path(exists=True), required=False)
@click.argument("policy", type=click.Path(exists=True), required=False)
@click.option(
    "--experiment",
    "-e",
    help="compare every policy in a named experiment against its baseline",
)
@click.option(
    "--check",
    is_flag=True,
    help="exit non-zero unless the comparison is trustworthy: the policy fired, both "
    "runs faced the same load, and outcomes were recorded",
)
def compare(baseline: str | None, policy: str | None, experiment: str | None, check: bool) -> None:
    """What did the policy buy?

    \b
      admitperf compare --experiment demo-overload-2.5x   # every run vs its baseline
      admitperf compare baseline.jsonl with-policy.jsonl  # or two paths directly

    The question the package exists to answer. Four checks come before any number,
    because a comparison between a policy that never fired and a baseline is two
    measurements of the same configuration.
    """
    from admitperf.comparison import Comparison
    from admitperf.discover import find
    from admitperf.report import Report

    if experiment:
        try:
            exp = find(experiment)
        except KeyError as exc:
            # A traceback for "you are in the wrong directory" is unreadable, and the
            # most common cause is exactly that: logs live under the directory they were
            # written in, and experiments are grouped by DECLARED name, not by path.
            raise SystemExit(exc.args[0]) from None
        if exp.baseline is None:
            raise SystemExit(
                f"experiment {experiment!r} has no baseline, so there is nothing to "
                "compare against. Run a policy with `baseline = True` — NoAdmission is one."
            )
        if not exp.candidates:
            raise SystemExit(f"experiment {experiment!r} has only a baseline")
        if exp.notes:
            click.echo(f"{experiment} — {exp.notes}\n")
        failed = False
        base = [Report.from_log(p) for p in exp.baseline.logs]
        for candidate in exp.candidates:
            click.echo(f"\n### {exp.baseline.label}  vs  {candidate.label}")
            c = Comparison(base, [Report.from_log(p) for p in candidate.logs])
            click.echo(c.text())
            failed = failed or not (c.fired() and c.comparable_load() and c.measurable())
        if check and failed:
            raise SystemExit("at least one pair cannot support a claim")
        return

    if not (baseline and policy):
        raise SystemExit("give two logs, or --experiment NAME. `admitperf dashboard` lists them.")
    c = Comparison.from_logs(baseline, policy)
    click.echo(c.text())
    if check and not (c.fired() and c.comparable_load() and c.measurable()):
        raise SystemExit("this pair cannot support a claim — see CAN YOU TRUST THIS above")


def _free_port(start: int, tries: int = 20) -> int:
    """The first free port at or above `start`.

    Bound on all interfaces and WITHOUT SO_REUSEADDR, because that is what Streamlit
    does. A probe against 127.0.0.1 with SO_REUSEADDR set reports a port as free while
    Streamlit then fails to bind it — which is exactly how "Port 8501 is not available"
    became a dead end instead of a retry.
    """
    import socket

    for offset in range(tries):
        candidate = start + offset
        with socket.socket() as s:
            try:
                s.bind(("", candidate))
            except OSError:
                continue
            return candidate
    raise SystemExit(f"no free port between {start} and {start + tries}")


@main.command()
@click.option("--port", default=8501, show_default=True, help="or the next one free")
def dashboard(port: int) -> None:
    """Open the dashboard: logs, findings, and what a policy bought.

    \b
      admitperf demo --repeats 5      # make some logs first
      admitperf dashboard

    It discovers logs under the current directory, so run it where your logs are.
    """
    import subprocess

    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise SystemExit("the dashboard is an extra: pip install 'admitperf[dashboard]'") from None

    chosen = _free_port(port)
    if chosen != port:
        # A stale Streamlit from another checkout holding the default port should not
        # stop you looking at a report.
        click.echo(f"port {port} is busy, using {chosen}")
    click.echo(f"  http://localhost:{chosen}\n")
    app = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--server.port",
            str(chosen),
            "--server.headless",
            "true",
        ],
        check=False,
    )


def _policy(spec: str) -> Any:
    """`kv_threshold:threshold=0.8,retry_after_ms=500` -> a configured policy."""
    from admitperf import policies as shipped

    name, _, args = spec.partition(":")
    by_name = {getattr(shipped, c).name: getattr(shipped, c) for c in shipped.__all__}
    if name not in by_name:
        raise SystemExit(f"no policy {name!r}. `admitperf policies` lists them: {sorted(by_name)}")
    params: dict[str, float] = {}
    for pair in filter(None, args.split(",")):
        key, eq, value = pair.partition("=")
        if not eq:
            raise SystemExit(f"{spec!r}: parameters are key=value, got {pair!r}")
        try:
            params[key.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"{spec!r}: {key} must be a number, got {value!r}") from None
    return by_name[name](**params)


@main.command()
@click.option(
    "-p",
    "--policy",
    "specs",
    multiple=True,
    default=("no_admission", "kv_threshold:threshold=0.8"),
    show_default=True,
    help="NAME or NAME:key=value,... ; repeat to compare",
)
@click.option("--rule", type=click.Choice(["vllm", "sglang"]), default="vllm", show_default=True)
@click.option("--requests", "n", default=400, show_default=True, help="Poisson arrivals")
@click.option("--rate", default=1.0, show_default=True, help="arrivals per second")
@click.option("--seed", default=0, show_default=True)
@click.option("--trace", type=click.Path(exists=True, dir_okay=False), help="JSONL trace")
@click.option("--cost", type=click.Path(exists=True, dir_okay=False), help="admitperf.cost/1")
@click.option("--horizon", default="10m", show_default=True, help="censor what is unfinished")
@click.option("-o", "--out", help="write <out>/<arm>.jsonl: run header, then one record each")
def sim(
    specs: tuple[str, ...],
    rule: str,
    n: int,
    rate: float,
    seed: int,
    trace: str | None,
    cost: str | None,
    horizon: str,
    out: str | None,
) -> None:
    """Compare policies on a simulated engine. CPU only, free, deterministic.

    \b
      admitperf sim
      admitperf sim -p no_admission -p queue_depth:max_waiting=4 --rule sglang
      admitperf sim --trace trace.jsonl --cost fitted.json -o runs/

    Every policy faces the same arrivals. Without --cost the step times are an interim
    fit, not a calibration: good for ranking, not for quoting.
    """
    from admitperf.sim import Cost, poisson, read_jsonl, simulate

    arrivals = read_jsonl(trace) if trace else poisson(n, rate, seed=seed)
    fitted = Cost.from_json(cost) if cost else Cost()
    label = Path(trace).name if trace else f"poisson(n={n}, rate={rate:g}, seed={seed})"
    click.echo(f"{len(arrivals)} arrivals, {label}, rule={rule}, cost: {fitted.source}\n")
    cols = ("rejected", "abandoned", "censored", "hold p90 s", "evict/req", "goodput@5s")
    width = max(len(x) for x in ("arm", *specs)) + 2
    click.echo(f"{'arm':<{width}}" + "".join(f"{c:>12}" for c in cols))
    idle = []
    for spec in specs:
        policy = _policy(spec)
        res = simulate(
            arrivals,
            policy,
            cost=fitted,
            rule=rule,
            horizon_s=_seconds(horizon),
            arm=spec,
            trace=label,
            seed=None if trace else seed,
        )
        s = res.summary()
        cells = (
            s["rejected_rate"],
            s["abandoned_rate"],
            s["censored"],
            s["hold_p90_s"],
            s["evictions_per_request"],
            s["goodput"],
        )
        row = "".join(f"{'-' if v is None else f'{v:.3g}':>12}" for v in cells)
        click.echo(f"{spec:<{width}}{row}")
        if not policy.baseline and not (s["rejected_rate"] or s["abandoned_rate"]):
            idle.append(spec)
        if out:
            res.write(Path(out) / f"{spec.replace(':', '_').replace(',', '_')}.jsonl")
    for spec in idle:
        click.echo(
            f"\n!! {spec} never refused a request: either its threshold was never crossed "
            "or its signal is not available here (the simulator has no prefix cache)"
        )
    if out:
        click.echo(f"\nrecords in {out}/")


@main.command()
def policies() -> None:
    """The policies that ship with AdmitPerf."""
    from admitperf import policies as shipped

    for name in shipped.__all__:
        cls = getattr(shipped, name)
        doc = (cls.__doc__ or "").strip().splitlines()[0]
        click.echo(f"{cls.name:<16} {doc}")


@main.command()
def signals() -> None:
    """Every signal, and the metrics it reads.

    Run this first: it tells you what AdmitPerf can already read from your stack,
    and what to export (or map) for the rest.
    """
    from admitperf.core.signals import ALL

    for s in ALL:
        srcs = ", ".join(x if isinstance(x, str) else f"{x.__name__}()" for x in s.sources)
        rng = f"[{s.lo:g}, {s.hi:g}]" if s.hi is not None else f">= {s.lo:g}"
        click.echo(f"{s.name:<18} {rng:<12} {srcs}")
        click.echo(f"{'':<18} {s.help}")
        click.echo()
