"""The engine: continuous batching, chunked prefill and page management.

Every step():
    1. admit     move waiting requests into the batch while pages are available
    2. schedule  all decodes first, then prefill chunks with the leftover token budget
    3. forward   one packed forward pass for everything scheduled
    4. update    append new tokens, free the pages of finished requests

With overlap=True, step N + 1 does 1 to 3 before step N does 4. The GPU then always has
its next step queued, instead of idling while Python prepares it. The catch is that step
N + 1 is built before anyone has seen the tokens of step N. So 3 appends a placeholder
(None) to each request that gets a token, and 4 replaces it. If step N + 1 needs that
token as input, it is copied over on the GPU.
"""

from collections import deque
from dataclasses import dataclass, field

import torch

from graphs import DecodeGraphs, to_device
from model import Batch, Group, PagedKVCache


@dataclass
class Request:
    id: int
    tokens: list[int | None]  # prompt + generated tokens. None = still being computed
    max_tokens: int
    num_prompt: int
    generated: int = 0  # placeholders included
    num_computed: int = 0  # tokens whose K/V is already in the cache
    pages: list[int] = field(default_factory=list)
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
        num_pages=2048,
        page_size=16,
        token_budget=512,
        max_running=64,
        stop_ids=(),
        graphs=False,
        overlap=False,
        compiled=False,
    ):
        # Every running request may decode in the same step, 1 token each.
        assert max_running <= token_budget
        weight = model.embed_tokens.weight
        self.model = model
        self.device = weight.device
        # One extra page that no request ever gets, for the padding rows of CUDA graphs.
        self.cache = PagedKVCache(model.cfg, num_pages + 1, page_size, weight.device, weight.dtype)
        self.compiled = compiled
        self.graphs = None
        if graphs:
            self.graphs = DecodeGraphs(model, self.cache, dummy_page=num_pages, compiled=compiled)
        self.num_pages = num_pages
        self.page_size = page_size
        self.token_budget = token_budget
        self.max_running = max_running
        self.stop_ids = set(stop_ids)

        self.free_pages = deque(range(num_pages))
        self.waiting = deque()
        self.running = []  # oldest first
        self.num_preemptions = 0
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
        self.admit()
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

    def admit(self):
        """Continuous batching: new requests may join on any step."""
        while self.waiting and len(self.running) < self.max_running:
            req = self.waiting[0]
            need = self.pages_for(len(req.tokens))
            # Keep one spare page per running request, so that a new request
            # doesn't immediately force a preemption.
            if need + len(self.running) > len(self.free_pages):
                break
            self.waiting.popleft()
            req.pages = [self.free_pages.popleft() for _ in range(need)]
            self.running.append(req)

    def schedule(self):
        """Pick (request, number of tokens) pairs. Decodes always come first."""
        scheduled = []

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
        for req in self.running:
            if req.remaining > 1 and budget > 0:
                n = min(req.remaining, budget)
                scheduled.append((req, n))
                budget -= n

        # build_batch wants single tokens first. Decodes already are, but a
        # prefill chunk can be 1 token long too, so sort (stable) to be sure.
        return sorted(scheduled, key=lambda item: item[1] > 1)

    def ensure_page(self, req):
        """Make room for one more token. False if req itself was preempted."""
        if len(req.tokens) <= len(req.pages) * self.page_size:
            return True
        if not self.free_pages:
            # The newest request loses its pages. Requests are visited oldest
            # first, so the victim is never one we already scheduled.
            victim = self.running[-1]
            self.preempt(victim)
            if victim is req:
                return False
        req.pages.append(self.free_pages.popleft())
        return True

    def preempt(self, req):
        """Drop the K/V but keep the tokens. They are prefilled again later."""
        self.release(req)
        req.num_computed = 0
        self.waiting.appendleft(req)
        self.num_preemptions += 1

    def release(self, req):
        if req in self.running:
            self.running.remove(req)
        else:
            self.waiting.remove(req)  # preempted while its last token was in flight
        self.free_pages.extend(req.pages)
        req.pages = []

    # ---------------------------------------------------------------- forward

    @torch.inference_mode()  # for the inputs too: torch.compile treats other tensors as a new case
    def forward(self, scheduled):
        """Returns the next token of every scheduled request, on the GPU."""
        unknown = self.find_unknown_tokens(scheduled)
        # Prefill chunks come in too many shapes to record. A step with any runs normally.
        if self.graphs and all(n == 1 for _, n in scheduled):
            return self.graphs.run([self.decode_row(req) for req, _ in scheduled], unknown)
        batch = self.build_batch(scheduled)
        if unknown:
            rows, values = unknown
            batch.tokens[rows] = values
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

    def decode_row(self, req):
        """One request's input for DecodeGraphs.run."""
        pos, S = req.num_computed, self.page_size
        return [req.tokens[pos] or 0, pos, req.pages[pos // S], pos % S, *req.pages[: self.pages_for(pos + 1)]]

    def build_batch(self, scheduled):
        S = self.page_size
        tokens, positions, write_page, write_offset, last = [], [], [], [], []
        for req, n in scheduled:
            span = range(req.num_computed, req.num_computed + n)
            tokens += [token or 0 for token in req.tokens[span.start : span.stop]]  # None -> 0
            positions += span
            write_page += [req.pages[p // S] for p in span]
            write_offset += [p % S for p in span]
            last.append(len(tokens) - 1)

        def tensor(x):
            return to_device(x, self.device)

        positions = tensor(positions)

        # All single-token requests share one group; each longer chunk gets its own.
        singles = [req for req, n in scheduled if n == 1]
        groups = []
        if singles:
            groups.append(self.build_group(0, singles, 1, positions))
        start = len(singles)
        for req, n in scheduled[len(singles) :]:
            groups.append(self.build_group(start, [req], n, positions))
            start += n

        return Batch(
            tokens=tensor(tokens),
            positions=positions,
            write_page=tensor(write_page),
            write_offset=tensor(write_offset),
            last=tensor(last),
            groups=groups,
        )

    def build_group(self, start, reqs, T, positions):
        used = [r.pages[: self.pages_for(r.num_computed + T)] for r in reqs]
        P = max(len(pages) for pages in used)
        # Pad short page tables with page 0. The mask hides it.
        table = to_device([p + [0] * (P - len(p)) for p in used], self.device)

        # Token at position p may see positions 0..p. That one rule covers
        # causality, the unused end of the last page, and padded pages.
        pos = positions[start : start + len(reqs) * T].view(len(reqs), 1, T, 1)
        mask = torch.arange(P * self.page_size, device=self.device) <= pos
        return Group(start, len(reqs), T, table, mask)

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
            req.finished = token in self.stop_ids or index + 1 == req.num_prompt + req.max_tokens
            if req.finished:
                # The next step may still write to these pages. That is fine: whoever
                # gets them next is launched later, and the GPU runs steps in order.
                self.release(req)
            events.append((req.id, token, req.finished))
        return events
