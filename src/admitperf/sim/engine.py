"""Continuous batching over a fixed KV budget."""

from __future__ import annotations

from collections import deque

from admitperf.core.signals import vllm_scrape
from admitperf.sim.cost import Cost
from admitperf.sim.request import SimRequest

RULES = ("vllm", "sglang")


class Engine:
    """One engine: an internal queue, a running batch, and a KV budget in tokens.

    Each step, every decoding request computes one token, then prefill chunks fill what
    is left of `max_batched_tokens`: running prefills first, then new requests from the
    queue in arrival order. When decoding needs more KV than is free, a running request
    is evicted, put back at the head of the queue, and later recomputed from scratch.

    `rule` picks the victim:
      vllm    the newest running request (vLLM V1 FCFS: `running.pop()`)
      sglang  the fewest decoded tokens, ties to the longest prompt
              (SGLang `_get_decode_retraction_order`)

    Not modelled: prefix caching, KV blocks (budget is in tokens), CPU offload, and the
    engine's own `watermark`, which is 0 by default in vLLM V1.
    """

    def __init__(
        self,
        cost: Cost,
        rule: str = "vllm",
        *,
        max_batched_tokens: int = 8192,
        max_running: int = 256,
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        self.cost = cost
        self.rule = rule
        self.max_batched_tokens = max_batched_tokens
        self.max_running = max_running
        self.now = 0.0
        self.waiting: deque[SimRequest] = deque()
        self.running: list[SimRequest] = []
        self.preemptions = 0

    @property
    def used(self) -> int:
        return sum(r.computed for r in self.running)

    @property
    def idle(self) -> bool:
        return not self.waiting and not self.running

    def fits(self, r: SimRequest) -> bool:
        """A request longer than the whole cache can never finish."""
        return r.prompt + r.output <= self.cost.kv_tokens

    def submit(self, r: SimRequest) -> None:
        self.waiting.append(r)

    def metrics(self) -> dict[str, float]:
        return vllm_scrape(
            kv_usage=min(1.0, self.used / self.cost.kv_tokens),
            waiting=len(self.waiting),
            running=len(self.running),
        )

    def victim(self) -> SimRequest:
        if self.rule == "vllm":
            return self.running[-1]
        return min(self.running, key=lambda r: (r.generated, -r.prompt))

    def _evict(self, r: SimRequest) -> None:
        self.running.remove(r)
        r.evict()
        self.waiting.appendleft(r)
        self.preemptions += 1

    def step(self) -> list[SimRequest]:
        """Run one step and return the requests it finished."""
        cap = self.cost.kv_tokens
        decode = [r for r in self.running if r.decoding]
        while decode and self.used + len(decode) > cap:
            self._evict(self.victim())
            decode = [r for r in self.running if r.decoding]

        budget = self.max_batched_tokens - len(decode)
        free = cap - self.used - len(decode)
        work = {id(r): (r, 1) for r in decode}
        prefill = 0
        for r in self.running:
            if id(r) in work:
                continue
            chunk = min(r.pending, budget, free)
            if chunk <= 0:
                break
            work[id(r)] = (r, chunk)
            budget, free, prefill = budget - chunk, free - chunk, prefill + chunk
        while self.waiting and budget > 0 and free > 0 and len(self.running) < self.max_running:
            r = self.waiting.popleft()
            chunk = min(r.pending, budget, free)
            self.running.append(r)
            work[id(r)] = (r, chunk)
            budget, free, prefill = budget - chunk, free - chunk, prefill + chunk

        if not work:
            # Partial prefills filled the cache and none can finish: free one.
            if self.running:
                self._evict(self.victim())
            return []

        context = sum(r.computed for r in decode)
        self.now += self.cost.step_s(len(decode), context, prefill)
        done = []
        for r, chunk in work.values():
            r.computed += chunk
            if r.pending == 0:
                r.emit(self.now)
                if r.finished:
                    r.t_done = self.now
                    done.append(r)
        for r in done:
            self.running.remove(r)
        return done
