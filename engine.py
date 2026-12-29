"""The engine: continuous batching, chunked prefill and page management.

Every step():
    1. admit     move waiting requests into the batch while pages are available
    2. schedule  all decodes first, then prefill chunks with the leftover token budget
    3. forward   one packed forward pass for everything scheduled
    4. update    append new tokens, free the pages of finished requests
"""

import heapq
from collections import deque
from dataclasses import dataclass, field
from itertools import accumulate

import torch

from model import Batch, FlexGroup, Group, InPlaceGroup, PagedKVCache, VarlenGroup

# Query block sizes for FlexAttention. Prefill is padded to a multiple of its block.
DECODE_Q_BLOCK = 16
PREFILL_Q_BLOCK = 64


@dataclass
class Request:
    id: int
    tokens: list[int]  # prompt + generated tokens
    max_tokens: int
    generated: int = 0
    num_computed: int = 0  # tokens whose K/V is already in the cache
    pages: list[int] = field(default_factory=list)

    @property
    def remaining(self):
        """Tokens still to run. 1 = decoding, more = prefilling."""
        return len(self.tokens) - self.num_computed


class Engine:
    def __init__(
        self,
        model,
        num_pages=512,
        page_size=64,
        token_budget=512,
        max_running=64,
        stop_ids=(),
        in_place_min_tokens=12288,
        flex=False,
        varlen=False,
    ):
        # Every running request may decode in the same step, 1 token each.
        assert max_running <= token_budget
        if flex and (page_size < 16 or page_size & (page_size - 1)):
            raise ValueError("FlexAttention needs a page_size that is a power of 2, at least 16")
        weight = model.embed_tokens.weight
        if flex and varlen:
            raise ValueError("pick one of flex and varlen")
        # Limits of FlashAttention 2, the kernel behind varlen_attn on most GPUs.
        if varlen and weight.is_cuda:
            if page_size % 256:
                raise ValueError("varlen_attn needs a page_size that is a multiple of 256")
            if weight.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("varlen_attn needs a float16 or bfloat16 model")
        self.model = model
        self.device = weight.device
        self.cache = PagedKVCache(
            model.cfg, num_pages, page_size, weight.device, weight.dtype, token_major=flex or varlen
        )
        self.num_pages = num_pages
        self.page_size = page_size
        self.token_budget = token_budget
        self.max_running = max_running
        self.stop_ids = set(stop_ids)
        # Decode in place once gathering would copy at least this many token slots.
        # Below that, the fixed cost of the in-place path is not worth it.
        self.in_place_min_tokens = in_place_min_tokens
        # Use FlexAttention or varlen_attn for everything, instead of the other two paths.
        self.flex = flex
        self.varlen = varlen

        # A heap, so we always hand out the lowest free page. In-place attention
        # scans the pool from page 0, so used pages should stay packed at the front.
        self.free_pages = list(range(num_pages))
        self.waiting = deque()
        self.running = []  # oldest first
        self.num_preemptions = 0
        self.next_id = 0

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
        req = Request(self.next_id, list(prompt), max_tokens)
        self.next_id += 1
        self.waiting.append(req)
        return req.id

    def has_work(self):
        return bool(self.waiting or self.running)

    def step(self):
        """Run one forward pass. Returns [(request id, new token, finished), ...]."""
        self.admit()
        scheduled = self.schedule()
        if not scheduled:
            return []
        logits = self.model(self.build_batch(scheduled), self.cache)
        return self.update(scheduled, logits.argmax(-1).tolist())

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
            req.pages = [heapq.heappop(self.free_pages) for _ in range(need)]
            self.running.append(req)

    def schedule(self):
        """Pick (request, number of tokens) pairs. Decodes always come first."""
        scheduled = []

        i = 0
        while i < len(self.running):  # preemption can shrink the list as we go
            req = self.running[i]
            if req.remaining == 1 and self.ensure_page(req):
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
        req.pages.append(heapq.heappop(self.free_pages))
        return True

    def preempt(self, req):
        """Drop the K/V but keep the tokens. They are prefilled again later."""
        self.release(req)
        req.num_computed = 0
        self.waiting.appendleft(req)
        self.num_preemptions += 1

    def release(self, req):
        self.running.remove(req)
        for page in req.pages:
            heapq.heappush(self.free_pages, page)
        req.pages = []

    # ---------------------------------------------------------------- forward

    def build_batch(self, scheduled):
        S = self.page_size
        tokens, positions, write_page, write_offset, last = [], [], [], [], []
        for req, n in scheduled:
            span = range(req.num_computed, req.num_computed + n)
            tokens += req.tokens[span.start : span.stop]
            positions += span
            write_page += [req.pages[p // S] for p in span]
            write_offset += [p % S for p in span]
            last.append(len(tokens) - 1)

        def tensor(x):
            return torch.tensor(x, device=self.device)

        positions = tensor(positions)

        # All single-token requests share one group; each longer chunk gets its own
        # (or, with flex and varlen, they share one too).
        singles = [req for req, n in scheduled if n == 1]
        groups = []
        if self.flex or self.varlen:
            build = self.build_flex_group if self.flex else self.build_varlen_group
            if singles:
                groups.append(build(0, scheduled[: len(singles)], decode=True))
            if len(singles) < len(scheduled):
                groups.append(build(len(singles), scheduled[len(singles) :], decode=False))
        elif singles:
            longest = max(self.pages_for(req.num_computed + 1) for req in singles)
            if len(singles) * longest * S >= self.in_place_min_tokens:
                groups.append(self.build_in_place_group(0, singles))
            else:
                groups.append(self.build_group(0, singles, 1, positions))
        if not (self.flex or self.varlen):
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
        table = torch.tensor([p + [0] * (P - len(p)) for p in used], device=self.device)

        # Token at position p may see positions 0..p. That one rule covers
        # causality, the unused end of the last page, and padded pages.
        pos = positions[start : start + len(reqs) * T].view(len(reqs), 1, T, 1)
        mask = torch.arange(P * self.page_size, device=self.device) <= pos
        return Group(start, len(reqs), T, table, mask)

    def build_in_place_group(self, start, reqs):
        S = self.page_size
        lengths = [r.num_computed + 1 for r in reqs]  # including the new token
        used = [r.pages[: self.pages_for(n)] for r, n in zip(reqs, lengths)]
        H = max(map(max, used)) + 1
        # Pages of nobody in this group keep 0 filled slots, so the mask hides them.
        owner, filled = [0] * H, [0] * H
        for i, (pages, n) in enumerate(zip(used, lengths)):
            for j, page in enumerate(pages):
                owner[page] = i
                filled[page] = min(S, n - j * S)
        owner = torch.tensor(owner, device=self.device)
        filled = torch.tensor(filled, device=self.device)
        mask = torch.arange(S, device=self.device) < filled.view(H, 1, 1, 1)
        return InPlaceGroup(start, len(reqs), owner, mask)

    def build_flex_group(self, start, scheduled, decode):
        S = self.page_size
        owner, first_pos = [-1] * self.num_pages, [0] * self.num_pages
        q_req, q_pos, used = [], [], []
        for i, (req, n) in enumerate(scheduled):
            end = req.num_computed + n
            used.append(req.pages[: self.pages_for(end)])
            for j, page in enumerate(used[i]):
                owner[page], first_pos[page] = i, j * S
            q_req += [i] * n
            q_pos += range(req.num_computed, end)

        # Every new shape compiles a new kernel, so round up to a power of 2.
        n = len(q_req)
        Q = DECODE_Q_BLOCK if decode else PREFILL_Q_BLOCK
        padded = 1 if decode else Q
        while padded < n:
            padded *= 2
        R, T = (padded, 1) if decode else (1, padded)

        # One page list per row (decode) or per block of Q tokens (prefill).
        # Lists of pure padding stay empty.
        per_list = 1 if decode else Q
        num_lists = padded // per_list
        num_pages = torch.zeros(num_lists, dtype=torch.int32)
        # As wide as the pool, so that longer requests don't change the shape.
        pages = torch.zeros(num_lists, self.num_pages, dtype=torch.int32)
        for row, first in enumerate(range(0, n, per_list)):
            reqs = dict.fromkeys(q_req[first : first + per_list])  # unique, in order
            visit = [page for i in reqs for page in used[i]]
            num_pages[row] = len(visit)
            pages[row, : len(visit)] = torch.tensor(visit)

        def tensor(x):
            return torch.tensor(x, device=self.device)

        return FlexGroup(
            start=start,
            n=n,
            q_block=Q,
            num_pages=num_pages.to(self.device).view(R, 1, -1),
            pages=pages.to(self.device).view(R, 1, -1, self.num_pages),
            q_req=tensor(q_req + [-2] * (padded - n)).view(R, T),  # -2 owns no page
            q_pos=tensor(q_pos + [0] * (padded - n)).view(R, T),
            owner=tensor(owner),
            first_pos=tensor(first_pos),
        )

    def build_varlen_group(self, start, scheduled, decode):
        # decode makes no difference here: varlen_attn sees it from max_q = 1.
        counts = [n for _, n in scheduled]
        lengths = [req.num_computed + n for req, n in scheduled]
        used = [req.pages[: self.pages_for(end)] for (req, _), end in zip(scheduled, lengths)]
        P = max(map(len, used))

        def tensor(x):
            return torch.tensor(x, dtype=torch.int32, device=self.device)

        return VarlenGroup(
            start=start,
            n=sum(counts),
            q_ends=tensor([0, *accumulate(counts)]),
            k_ends=tensor([0, *accumulate(lengths)]),
            lengths=tensor(lengths),
            page_table=tensor([pages + [0] * (P - len(pages)) for pages in used]),
            max_q=max(counts),
            max_k=max(lengths),
        )

    def update(self, scheduled, next_tokens):
        events = []
        for (req, n), token in zip(scheduled, next_tokens):
            req.num_computed += n
            if req.remaining > 0:
                continue  # prompt not finished, so this prediction is meaningless
            req.tokens.append(token)
            req.generated += 1
            finished = token in self.stop_ids or req.generated >= req.max_tokens
            if finished:
                self.release(req)
            events.append((req.id, token, finished))
        return events
