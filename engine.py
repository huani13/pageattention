"""The engine: continuous batching, chunked prefill and page management.

Every step():
    1. schedule  all decodes first, then prefill chunks with the leftover token budget. While
                 there is budget left, admit waiting requests, if pages are available
    2. forward   one packed forward pass for everything scheduled
    3. update    append new tokens, free the pages of finished requests

With prefix_caching=True, a request skips the start of its prompt if the pages for it are still
in the cache, see pages.py. So requests are admitted as late as possible: only when they can
start right away, and when the requests before them have filled their pages.

With overlap=True, step N + 1 does 1 and 2 before step N does 3. The GPU then always has
its next step queued, instead of idling while Python prepares it. The catch is that step
N + 1 is built before anyone has seen the tokens of step N. So 2 appends a placeholder
(None) to each request that gets a token, and 3 replaces it. If step N + 1 needs that
token as input, it is copied over on the GPU.
"""

from collections import deque
from dataclasses import dataclass, field

import torch

from attention import ALGORITHMS
from graphs import StepGraphs, to_device
from model import Batch, PagedKVCache, Span
from pages import PagePool


@dataclass
class Request:
    id: int
    tokens: list[int | None]  # prompt + generated tokens. None = still being computed
    max_tokens: int
    num_prompt: int
    generated: int = 0  # placeholders included
    num_computed: int = 0  # tokens whose K/V is already in the cache
    pages: list[int] = field(default_factory=list)
    num_shared: int = 0  # leading pages that other requests can use too
    last_shared: int = PagePool.ROOT  # the name of the last one of them, see pages.py
    finished: bool = False

    @property
    def remaining(self):
        """Tokens still to run. 1 = decoding, more = prefilling."""
        return len(self.tokens) - self.num_computed


@dataclass
class Step:
    """A forward pass that was launched on the GPU, and may still be running there."""

    new_tokens: list[tuple[Request, int, int]]  # (request, index in its tokens, row)
    on_gpu: torch.Tensor  # [rows] next tokens
    on_cpu: torch.Tensor  # the same, valid once done has fired
    done: torch.cuda.Event | None  # None on a CPU, where nothing runs in the background


class Engine:
    def __init__(
        self,
        model,
        num_pages=8192,  # 131,072 tokens, 15 GB with Qwen3-0.6B
        page_size=16,
        token_budget=2048,
        max_running=256,
        stop_ids=(),
        attention="gather",
        graphs=False,
        prefill_graphs=False,  # for small prefills too. Needs graphs, and FlashInfer
        overlap=False,
        compiled=False,
        prefix_caching=False,
    ):
        # Every running request may decode in the same step, 1 token each.
        assert max_running <= token_budget
        weight = model.embed_tokens.weight
        self.model = model
        self.device = weight.device
        # One extra page that no request ever gets. Padding rows of CUDA graphs need
        # somewhere to write their K/V.
        self.cache = PagedKVCache(model.cfg, num_pages + 1, page_size, weight.device, weight.dtype)
        self.algorithm = ALGORITHMS[attention](model.cfg, self.cache)
        self.compiled = compiled
        self.graphs = None
        if graphs:
            self.graphs = StepGraphs(
                model, self.cache, self.algorithm, num_pages, prefill_graphs, compiled
            )
        self.num_pages = num_pages
        self.page_size = page_size
        self.token_budget = token_budget
        self.max_running = max_running
        self.stop_ids = set(stop_ids)

        self.pool = PagePool(num_pages, page_size, prefix_caching)
        self.waiting = deque()
        self.running = []  # oldest first
        self.num_preemptions = 0
        self.num_cached_tokens = 0  # prompt tokens that prefix caching saved us
        self.next_id = 0
        self.overlap = overlap
        self.in_flight = None  # with overlap: the Step that was launched but not read yet

    # ---------------------------------------------------------------- public

    def add_request(self, prompt, max_tokens):
        """Queue a prompt (list of token ids). Returns the request id."""
        total = len(prompt) + max_tokens
        if not prompt or max_tokens < 1:
            raise ValueError("need a non-empty prompt and max_tokens >= 1")
        if self.pages_for(total) > self.num_pages:
            raise ValueError(f"{total} tokens can never fit in the KV cache")
        if total > self.model.cfg.max_position_embeddings:
            raise ValueError(f"{total} tokens exceed the model's context length")
        req = Request(self.next_id, list(prompt), max_tokens, len(prompt))
        self.next_id += 1
        self.waiting.append(req)
        return req.id

    def has_work(self):
        return bool(self.waiting or self.running or self.in_flight)

    def step(self):
        """Run one forward pass. Returns [(request id, new token, finished), ...].

        With overlap, the tokens are those of the pass before it.
        """
        step = self.launch()
        if self.overlap:
            step, self.in_flight = self.in_flight, step
        return self.update(step) if step else []

    def launch(self):
        """Start a forward pass without waiting for it. None if there is nothing to run."""
        scheduled = self.schedule()
        if not scheduled:
            return None
        on_gpu = self.forward(scheduled)
        # A real copy, always: the next replay of the same CUDA graph overwrites on_gpu.
        on_cpu, done = on_gpu.to("cpu", non_blocking=True, copy=True), None
        if on_gpu.is_cuda:
            done = torch.cuda.Event()
            done.record()  # fires once the GPU gets past the copy above

        new_tokens = []
        for row, (req, n) in enumerate(scheduled):
            req.num_computed += n
            if req.remaining > 0:
                continue  # prompt not finished, so this prediction is meaningless
            new_tokens.append((req, len(req.tokens), row))
            req.tokens.append(None)
            req.generated += 1
        return Step(new_tokens, on_gpu, on_cpu, done)

    # ------------------------------------------------------------- scheduling

    def pages_for(self, num_tokens):
        return -(-num_tokens // self.page_size)  # ceil division

    def schedule(self):
        """Pick (request, number of tokens) pairs. Decodes always come first."""
        scheduled = []
        preemptions = self.num_preemptions

        i = 0
        while i < len(self.running):  # preemption can shrink the list as we go
            req = self.running[i]
            # With overlap, a request can be here just to wait for its last token.
            more = req.generated < req.max_tokens
            if req.remaining == 1 and more and self.ensure_page(req):
                scheduled.append((req, 1))
            i += 1

        # Chunked prefill: a long prompt only gets what is left of the budget,
        # so it can't stall the requests that are already decoding.
        budget = self.token_budget - len(scheduled)
        prefills = [req for req in self.running if req.remaining > 1]
        while budget > 0:
            if prefills:
                req = prefills.pop(0)
            # A request that just lost its pages must not take them back right away. Its last
            # token may also still be unknown.
            elif self.num_preemptions > preemptions or not (req := self.admit()):
                break
            n = min(req.remaining, budget)
            scheduled.append((req, n))
            budget -= n
            # From here on others can use these pages, even in this step: every layer writes
            # all K/V before its attention reads any.
            self.share_pages(req, req.num_computed + n)

        # Gather and find_unknown_tokens want single tokens first. Decodes already are, but a
        # prefill chunk can be 1 token long too, so sort (stable) to be sure.
        return sorted(scheduled, key=lambda item: item[1] > 1)

    def admit(self):
        """Continuous batching: a new request may join on any step. None if there is no room."""
        if not self.waiting or len(self.running) >= self.max_running:
            return None
        req = self.waiting[0]
        cached, name = self.pool.match(req.tokens)
        unused = sum(self.pool.users[page] == 0 for page in cached)  # these count as free
        need = self.pages_for(len(req.tokens)) - len(cached)
        # Keep one spare page per running request, so that a new request
        # doesn't immediately force a preemption.
        if need + unused + len(self.running) > len(self.pool.free):
            return None
        self.waiting.popleft()
        self.pool.take(cached)
        req.pages = cached + [self.pool.allocate() for _ in range(need)]
        req.num_shared, req.last_shared = len(cached), name
        req.num_computed = len(cached) * self.page_size
        self.num_cached_tokens += req.num_computed
        self.running.append(req)
        return req

    def share_pages(self, req, num_computed):
        """Offer the pages that are full after num_computed tokens to other requests."""
        S = self.page_size
        while self.pool.caching and (end := (req.num_shared + 1) * S) <= num_computed:
            tokens = req.tokens[end - S : end]
            if None in tokens:
                break  # update calls this again when it is known
            req.last_shared = self.pool.share(req.pages[req.num_shared], req.last_shared, tokens)
            req.num_shared += 1

    def ensure_page(self, req):
        """Make room for one more token. False if req itself was preempted."""
        if len(req.tokens) <= len(req.pages) * self.page_size:
            return True
        while not self.pool.free:  # a victim may only have pages that others use too
            # The newest request loses its pages. Requests are visited oldest
            # first, so the victim is never one we already scheduled.
            victim = self.running[-1]
            self.preempt(victim)
            if victim is req:
                return False
        req.pages.append(self.pool.allocate())
        return True

    def preempt(self, req):
        """Drop the K/V but keep the tokens. They are prefilled again later."""
        self.release(req)
        req.num_computed = req.num_shared = 0
        req.last_shared = PagePool.ROOT
        self.waiting.appendleft(req)
        self.num_preemptions += 1

    def release(self, req):
        if req in self.running:
            self.running.remove(req)
        else:
            self.waiting.remove(req)  # preempted while its last token was in flight
        self.pool.release(req.pages)
        req.pages = []

    # ---------------------------------------------------------------- forward

    @torch.inference_mode()  # for the inputs too: torch.compile treats other tensors as a new case
    def forward(self, scheduled):
        """Returns the next token of every scheduled request, on the GPU."""
        unknown = self.find_unknown_tokens(scheduled)
        rows, last = self.rows(scheduled)
        spans = self.spans(scheduled)
        if self.graphs and self.graphs.fits(len(spans), len(rows)):
            return self.graphs.run(rows, last, spans, unknown)
        rows = to_device(rows, self.device)
        if unknown:
            rows[unknown[0], 0] = unknown[1]
        batch = Batch.from_rows(rows, to_device(last, self.device), self.algorithm.plan(spans))
        return self.model(batch, self.cache, self.compiled).argmax(-1)

    def find_unknown_tokens(self, scheduled):
        """Inputs that the step in flight is still computing: (rows, values), or None.

        Only a decode can need one, and decodes come first in the batch, one row each.
        """
        rows = [i for i, (req, _) in enumerate(scheduled) if req.tokens[req.num_computed] is None]
        if not rows:
            return None
        source = {req.id: row for req, _, row in self.in_flight.new_tokens}
        source = [source[scheduled[i][0].id] for i in rows]
        return to_device(rows, self.device), self.in_flight.on_gpu[to_device(source, self.device)]

    def rows(self, scheduled):
        """The inputs, one row per new token: [token, position, write_page, write_offset].

        And the row of each request's last token.
        """
        S, rows, last = self.page_size, [], []
        for req, n in scheduled:
            for pos in range(req.num_computed, req.num_computed + n):
                rows.append([req.tokens[pos] or 0, pos, req.pages[pos // S], pos % S])  # None -> 0
            last.append(len(rows) - 1)
        return rows, last

    def spans(self, scheduled):
        """What the attention needs to know about each request."""
        lengths = [req.num_computed + n for req, n in scheduled]
        return [
            Span(n, length, req.pages[: self.pages_for(length)])
            for (req, n), length in zip(scheduled, lengths)
        ]

    def update(self, step):
        """Wait for a step's tokens and hand them out."""
        if step.done:
            step.done.synchronize()
        next_tokens = step.on_cpu.tolist()
        events = []
        for req, index, row in step.new_tokens:
            if req.finished:
                continue  # it hit a stop token after this step was launched
            token = next_tokens[row]
            req.tokens[index] = token
            self.share_pages(req, req.num_computed)
            req.finished = token in self.stop_ids or index + 1 == req.num_prompt + req.max_tokens
            if req.finished:
                # The next step may still write to these pages. That is fine: whoever
                # gets them next is launched later, and the GPU runs steps in order.
                self.release(req)
            events.append((req.id, token, req.finished))
        return events
