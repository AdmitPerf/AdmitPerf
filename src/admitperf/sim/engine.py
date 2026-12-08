"""Continuous batching over a fixed KV budget."""

from __future__ import annotations

import math
from collections import OrderedDict, deque

from admitperf.core.signals import PREFIX_COUNTERS, vllm_scrape
from admitperf.sim.arrival import TIERS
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

    `replicas` pools identical copies of the engine: n times the KV budget, batch
    token budget and running slots, with each step's work split evenly across them,
    so a step takes as long as one replica's share. It is a fluid approximation of a
    load-balanced cluster, not per-replica routing. Setting it lower mid-run is losing
    a replica: whatever no longer fits is evicted and recomputed, as on a real one.

    `prefix_cache` follows vLLM's automatic prefix caching at the granularity of
    `block_tokens`. A request entering the batch skips the prefill of its longest run of
    leading `Arrival.blocks` already cached, less the last prompt token, which is always
    computed. A request that finishes or is evicted leaves its full blocks cached in
    memory nothing else is using, freed least recently used first and, within one
    request, last block first. Blocks a running request uses cannot be freed.

    With `abandon_s`, a client gives up on a request with no first token that long
    after it arrived, as the replay client does: the engine aborts it from the queue or
    the batch, frees its KV, and `step` returns it with status `abandoned`. A request
    that already streamed a token is never abandoned, however long an eviction stalls it.

    Not modelled: a block becoming reusable as soon as it is computed (here only when
    its request finishes or is evicted); two running requests sharing a block's memory
    (each counts its own copy); KV blocks in the budget (it is in tokens); CPU offload;
    and the engine's own `watermark`, which is 0 by default in vLLM V1.
    """

    def __init__(
        self,
        cost: Cost,
        rule: str = "vllm",
        *,
        max_batched_tokens: int = 8192,
        max_running: int = 256,
        replicas: int = 1,
        prefix_cache: bool = False,
        block_tokens: int = 16,
        abandon_s: float | None = None,
    ) -> None:
        if block_tokens < 1:
            raise ValueError(f"block_tokens must be at least 1, got {block_tokens}")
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
        self.replicas = replicas
        self.abandon_s = abandon_s
        self.prefix_cache = prefix_cache
        self.block_tokens = block_tokens
        #: Cached block hash to the number of running requests using it, oldest first.
        self._cache: OrderedDict[int, int] = OrderedDict()
        self._unpinned = 0
        self.prefix_hits = 0
        self.prefix_queries = 0

    @property
    def replicas(self) -> int:
        return self._replicas

    @replicas.setter
    def replicas(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"replicas must be at least 1, got {n}")
        self._replicas = n

    @property
    def cap(self) -> int:
        """The KV budget across every replica, in tokens."""
        return self.cost.kv_tokens * self._replicas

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
        m = vllm_scrape(
            kv_usage=min(1.0, self.used / self.cap),
            waiting=len(self.waiting),
            running=len(self.running),
        )
        if self.prefix_cache:
            hits, queries = PREFIX_COUNTERS
            m[hits], m[queries] = float(self.prefix_hits), float(self.prefix_queries)
        return m

    @property
    def cached_blocks(self) -> int:
        """Blocks cached in free memory, which a new request may reuse or overwrite."""
        return self._unpinned

    def cached_prefix(self, r: SimRequest, limit: int | None = None) -> int:
        """How many of `r`'s leading blocks are cached, never covering its last token
        or more than `limit` tokens."""
        if not self.prefix_cache:
            return 0
        b = self.block_tokens
        cap = r.prompt + r.generated - 1
        if limit is not None:
            cap = min(cap, limit)
        n = 0
        for h in r.arrival.blocks:
            if (n + 1) * b > cap or h not in self._cache:
                break
            n += 1
        return n

    def _hit(self, r: SimRequest, free: int) -> int:
        """Leading blocks of `r` cached, that fit in `free` tokens; pinned for `r`."""
        n = self.cached_prefix(r, free - 1)
        r._pinned = r.arrival.blocks[:n]
        for h in r._pinned:
            if self._cache[h] == 0:
                self._unpinned -= 1
            self._cache[h] += 1
            self._cache.move_to_end(h)
        return n * self.block_tokens

    def _release(self, r: SimRequest) -> None:
        """`r` stops using its KV: its pinned blocks unpin and its full blocks stay
        cached, the last one first in line to be freed."""
        for h in r._pinned:
            self._cache[h] -= 1
            if self._cache[h] == 0:
                self._unpinned += 1
        r._pinned = ()
        full = r.arrival.blocks[: r.computed // self.block_tokens]
        for h in reversed(full):
            if h not in self._cache:
                self._cache[h] = 0
                self._unpinned += 1
            self._cache.move_to_end(h)

    def _trim(self) -> None:
        """Free cached blocks, oldest first, until they fit beside the running batch."""
        room = max(0, self.cap - self.used) // self.block_tokens
        if self._unpinned <= room:
            return
        for h in [h for h, refs in self._cache.items() if refs == 0]:
            if self._unpinned <= room:
                break
            del self._cache[h]
            self._unpinned -= 1

    def request_metrics(self, r: SimRequest) -> dict[str, float]:
        """What a gateway knows about the engine and one candidate request: the scrape,
        plus the KV it has committed (resident, plus every queued request's pending
        tokens, and the rest of every running prompt still in prefill) and the candidate's
        prompt, both as shares of the cache."""
        cap = self.cap
        prefill = sum(r.pending for r in self.running if not r.decoding)
        committed = self.used + prefill + sum(q.pending for q in self.waiting)
        m = self.metrics()
        m["admitperf:kv_committed"] = committed / cap
        m["admitperf:prompt_share"] = r.prompt / cap
        m["admitperf:tier_rank"] = float(TIERS[r.arrival.tier])
        m["admitperf:replicas"] = float(self._replicas)
        return m

    def victim(self) -> SimRequest:
        if self.rule == "vllm":
            return self.running[-1]
        return min(self.running, key=lambda r: (r.generated, -r.prompt))

    def _evict(self, r: SimRequest) -> None:
        self.running.remove(r)
        if self.prefix_cache:
            self._release(r)
        r.evict()
        self.waiting.appendleft(r)
        self.preemptions += 1

    def step(self) -> list[SimRequest]:
        """Run one step and return the requests it finished or its clients abandoned."""
        return self._abandon() + self._step()

    def _abandon(self) -> list[SimRequest]:
        if self.abandon_s is None:
            return []
        limit = self.abandon_s

        def gone(r: SimRequest) -> bool:
            return r.t_first is None and self.now - r.arrival.t >= limit

        out = [r for r in self.waiting if gone(r)] + [r for r in self.running if gone(r)]
        if not out:
            return out
        self.waiting = deque(r for r in self.waiting if not gone(r))
        for r in out:
            if r in self.running:
                self.running.remove(r)
                if self.prefix_cache:
                    self._release(r)
            r.status = "abandoned"
        return out

    def _step(self) -> list[SimRequest]:
        if self.rule == "vllm":
            return self._step_vllm()
        return self._step_sglang()

    def _step_vllm(self) -> list[SimRequest]:
        """vLLM V1 `Scheduler.schedule()` (v0.32.0), in tokens instead of blocks.

        Running requests in order each take a chunk, one token to decode or as much of
        the prompt as the token budget allows. A chunk that does not fit in free KV
        preempts the newest running request, repeatedly, and a request that preempts
        itself ends the pass. Queued requests are admitted only in a step that preempted
        nothing; each gets a chunk sized by the token budget alone, and one that does not
        fit stops admission (`allocate_slots` returns None, then `break`). Neither kind
        of chunk is shrunk to fit free memory."""
        cap = self.cap
        n = self._replicas
        budget = self.max_batched_tokens * n
        work: dict[int, tuple[SimRequest, int]] = {}
        reserved = 0
        preempted = False
        i = 0
        while i < len(self.running) and budget > 0:
            r = self.running[i]
            chunk = 1 if r.decoding else min(r.pending, budget)
            while self.used + reserved + chunk > cap:
                victim = self.running[-1]
                if id(victim) in work:
                    budget += work[id(victim)][1]
                    reserved -= work.pop(id(victim))[1]
                self._evict(victim)
                preempted = True
                if victim is r:
                    break
            if r not in self.running:
                break
            work[id(r)] = (r, chunk)
            reserved += chunk
            budget -= chunk
            i += 1
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.max_running * n
        ):
            r = self.waiting[0]
            free = cap - self.used - reserved
            hit = self.cached_prefix(r, free - 1) * self.block_tokens if self.prefix_cache else 0
            chunk = min(r.prompt + r.generated - hit, budget)
            if hit + chunk > free:
                break
            self.waiting.popleft()
            if self.prefix_cache:
                hit = self._hit(r, free)
                r.computed, r.cached = hit, r.cached + hit
                r.queried += r.prompt + r.generated
                self.prefix_hits += hit
                self.prefix_queries += r.prompt + r.generated
            self.running.append(r)
            work[id(r)] = (r, chunk)
            reserved += chunk
            budget -= chunk
        if not work:
            if self.prefix_cache:
                self._trim()
            return []
        return self._advance(work)

    def _step_sglang(self) -> list[SimRequest]:
        cap = self.cap
        n = self._replicas
        decode = [r for r in self.running if r.decoding]
        while decode and self.used + len(decode) > cap:
            self._evict(self.victim())
            decode = [r for r in self.running if r.decoding]

        budget = self.max_batched_tokens * n - len(decode)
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
        while self.waiting and budget > 0 and free > 0 and len(self.running) < self.max_running * n:
            r = self.waiting.popleft()
            if self.prefix_cache:
                hit = self._hit(r, free)
                r.computed, r.cached = hit, r.cached + hit
                r.queried += r.prompt + r.generated
                self.prefix_hits += hit
                self.prefix_queries += r.prompt + r.generated
                free -= hit
            chunk = min(r.pending, budget, free)
            self.running.append(r)
            work[id(r)] = (r, chunk)
            budget, free, prefill = budget - chunk, free - chunk, prefill + chunk

        if not work:
            # Partial prefills filled the cache and none can finish: free one.
            if self.running:
                self._evict(self.victim())
            if self.prefix_cache:
                self._trim()
            return []

        return self._advance(work)

    def _advance(self, work: dict[int, tuple[SimRequest, int]]) -> list[SimRequest]:
        """Run the scheduled chunks as one step and return the requests it finished."""
        n = self._replicas
        decode = [r for r, chunk in work.values() if r.decoding]
        prefill = sum(chunk for r, chunk in work.values() if not r.decoding)
        context = sum(r.computed for r in decode)
        self.now += self.cost.step_s(math.ceil(len(decode) / n), context / n, prefill / n)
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
            if self.prefix_cache:
                self._release(r)
        if self.prefix_cache:
            self._trim()
        return done
