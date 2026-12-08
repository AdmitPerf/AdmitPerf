"""Replicas with their own queues and caches, and a router choosing one per request."""

from __future__ import annotations

from admitperf.core.signals import PREFIX_COUNTERS, vllm_scrape
from admitperf.sim.arrival import TIERS
from admitperf.sim.cost import Cost
from admitperf.sim.engine import Engine
from admitperf.sim.request import SimRequest

ROUTERS = ("round_robin", "least_loaded", "prefix")


class Cluster:
    """N `Engine`s, each with its own clock, queue, batch and prefix cache.

    An admitted request goes to the one replica the router picks and stays there:
      round_robin   in turn
      least_loaded  fewest committed KV tokens (resident plus pending), then fewest
                    requests; like llm-d's KV-utilization and queue scorers combined,
                    without their weights
      prefix        most leading blocks already cached, then least_loaded; like
                    llm-d's prefix-cache scorer

    The replica furthest behind steps next, so replicas run concurrently. A gateway
    sees the cluster as one pool: the scrape sums the replicas, and KV use is the
    share of the total budget. Each replica is seen as of its last completed step.

    Losing a replica evicts everything on it and routes it again, from the queue's
    head, to the replicas left. A new replica starts at the cluster's current time.
    """

    def __init__(
        self,
        cost: Cost,
        rule: str = "vllm",
        *,
        router: str = "least_loaded",
        max_batched_tokens: int = 8192,
        max_running: int = 256,
        replicas: int = 1,
        prefix_cache: bool = False,
        block_tokens: int = 16,
        abandon_s: float | None = None,
    ) -> None:
        if router not in ROUTERS:
            raise ValueError(f"router must be one of {ROUTERS}, got {router!r}")
        self.cost = cost
        self.rule = rule
        self.router = router
        self.prefix_cache = prefix_cache
        self.block_tokens = block_tokens
        self.abandon_s = abandon_s
        self.max_batched_tokens = max_batched_tokens
        self.max_running = max_running
        self.engines: list[Engine] = []
        self._turn = 0
        self._lost_preemptions = 0
        self.replicas = replicas

    @property
    def replicas(self) -> int:
        return len(self.engines)

    @replicas.setter
    def replicas(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"replicas must be at least 1, got {n}")
        now = self.now if self.engines else 0.0
        while len(self.engines) < n:
            e = self._new_engine()
            e.now = now
            self.engines.append(e)
        lost = self.engines[n:]
        self.engines = self.engines[:n]
        for e in lost:
            self._lost_preemptions += e.preemptions
            for r in e.running:
                r.evict()
                self._lost_preemptions += 1
            for r in [*e.running, *e.waiting]:
                self.submit(r)

    def _new_engine(self) -> Engine:
        return Engine(
            self.cost,
            self.rule,
            max_batched_tokens=self.max_batched_tokens,
            max_running=self.max_running,
            prefix_cache=self.prefix_cache,
            block_tokens=self.block_tokens,
            abandon_s=self.abandon_s,
        )

    @property
    def now(self) -> float:
        busy = [e.now for e in self.engines if not e.idle]
        return min(busy) if busy else max(e.now for e in self.engines)

    @now.setter
    def now(self, t: float) -> None:
        for e in self.engines:
            if e.idle:
                e.now = max(e.now, t)

    @property
    def idle(self) -> bool:
        return all(e.idle for e in self.engines)

    @property
    def cap(self) -> int:
        return sum(e.cap for e in self.engines)

    @property
    def used(self) -> int:
        return sum(e.used for e in self.engines)

    @property
    def preemptions(self) -> int:
        return self._lost_preemptions + sum(e.preemptions for e in self.engines)

    def fits(self, r: SimRequest) -> bool:
        return self.engines[0].fits(r)

    def route(self, r: SimRequest) -> Engine:
        if self.router == "round_robin":
            e = self.engines[self._turn % len(self.engines)]
            self._turn += 1
            return e
        order = sorted(
            range(len(self.engines)),
            key=lambda i: (_committed(self.engines[i]), _requests(self.engines[i]), i),
        )
        if self.router == "prefix":
            best = max(self.engines[i].cached_prefix(r) for i in order)
            order = [i for i in order if self.engines[i].cached_prefix(r) == best]
        return self.engines[order[0]]

    def submit(self, r: SimRequest) -> None:
        e = self.route(r)
        if e.idle:
            e.now = max(e.now, r.t_send if r.t_send is not None else self.now)
        e.submit(r)

    def step(self) -> list[SimRequest]:
        """Step the busy replica furthest behind; return what it finished."""
        busy = [e for e in self.engines if not e.idle]
        if not busy:
            return []
        return min(busy, key=lambda e: e.now).step()

    def metrics(self) -> dict[str, float]:
        m = vllm_scrape(
            kv_usage=min(1.0, self.used / self.cap),
            waiting=sum(len(e.waiting) for e in self.engines),
            running=sum(len(e.running) for e in self.engines),
        )
        if self.prefix_cache:
            hits, queries = PREFIX_COUNTERS
            m[hits] = float(sum(e.prefix_hits for e in self.engines))
            m[queries] = float(sum(e.prefix_queries for e in self.engines))
        return m

    def request_metrics(self, r: SimRequest) -> dict[str, float]:
        """`Engine.request_metrics` for the cluster as one pool."""
        cap = self.cap
        m = self.metrics()
        m["admitperf:kv_committed"] = sum(_committed(e) for e in self.engines) / cap
        m["admitperf:prompt_share"] = r.prompt / cap
        m["admitperf:tier_rank"] = float(TIERS[r.arrival.tier])
        m["admitperf:replicas"] = float(len(self.engines))
        return m


def _committed(e: Engine) -> int:
    prefill = sum(r.pending for r in e.running if not r.decoding)
    return e.used + prefill + sum(q.pending for q in e.waiting)


def _requests(e: Engine) -> int:
    return len(e.running) + len(e.waiting)
