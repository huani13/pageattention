"""CUDA graphs for decode steps and small prefills.

Normally Python launches every GPU kernel one by one, and for one token per request
that takes longer than the kernels themselves. A CUDA graph records all the launches
of a step once, and then replays them with a single call.

A replay repeats exactly what was recorded: same kernels, same shapes, same memory
addresses. So each graph has its own input tensors that every step is copied into, and
the batch is padded to one of a few fixed shapes.

A step with prefill chunks has a number of requests and a number of new tokens, and gets a
graph for that pair, whatever the length of each chunk. Large steps run without one: there
the GPU needs longer than Python, so a graph would only add padding.
"""

from dataclasses import dataclass
from typing import Any, Callable

import torch

from model import Batch, Span

MAX_PREFILL = 512  # new tokens in a step, decodes included


def round_up(n):
    """Up to 8 exact, then 10, 12, 14, 16, 20, 24, 28, 32, 40, ...

    Few sizes, so few graphs, but never more than 25% padding.
    """
    step = max(1, 2 ** (n.bit_length() - 3))
    return -(-n // step) * step


def prefill_shape(requests, tokens):
    """Pad requests to 4, 16, 64, ... and tokens to a multiple of 64.

    Coarser than round_up, as there are pairs of them. A request more costs little, because
    it has no tokens. A graph always has at least one token per request.
    """
    B = 4
    while B < requests:
        B *= 4
    return B, max(-(-tokens // 64) * 64, B)


def to_device(x, device):
    """A tensor from a list, without waiting for the GPU.

    A normal copy to the GPU first waits for all work queued there, which would undo
    the overlap. From pinned memory, the copy can be queued like any other work.
    """
    x = torch.tensor(x)
    return x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x


@dataclass
class Graph:
    rows: torch.Tensor  # [N, 4], see StepGraphs.run
    last: torch.Tensor  # [B]
    attention: Any  # the plan it was recorded with
    next_tokens: torch.Tensor  # [B], overwritten by every replay
    replay: Callable


class StepGraphs:
    def __init__(self, model, cache, algorithm, padding_page, prefill, compiled):
        self.model = model
        self.cache = cache
        self.algorithm = algorithm
        self.padding_page = padding_page  # where tokens that don't exist write their K/V
        self.max_prefill = MAX_PREFILL if prefill and algorithm.graphs_prefill else 0
        self.compiled = compiled
        self.device = cache.k.device
        self.graphs = {}  # (B, N, algorithm's key) -> Graph, recorded when first needed
        # One memory pool for all graphs, which is safe because they never run at once.
        self.pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def fits(self, requests, tokens):
        return tokens == requests or tokens <= self.max_prefill

    def run(self, rows, last, spans, unknown=None):
        """Run a step. Returns the next token of each request.

        A row is [token, position, write_page, write_offset]. last: each request's last row.
        spans: see attention.py. unknown: (rows, tokens), inputs that only the GPU knows so far.
        """
        n = len(spans)
        if len(rows) == n:
            B, N = round_up(n), 0
        else:
            B, N = prefill_shape(n, len(rows))
        key = B, N, self.algorithm.graph_key(spans)
        if key not in self.graphs:
            self.graphs[key] = self.record(*key)
        graph = self.graphs[key]

        rows = rows + [self.padding_row()] * ((N or B) - len(rows))
        graph.rows.copy_(to_device(rows, self.device), non_blocking=True)
        if N:  # else it never changes
            graph.last.copy_(to_device(last + [0] * (B - n), self.device), non_blocking=True)
        if unknown:
            graph.rows[unknown[0], 0] = unknown[1]
        padding = Span(0, 0, []) if N else self.padding_decode()
        graph.attention.load(spans + [padding] * (B - n))
        graph.replay()
        return graph.next_tokens[:n]

    def padding_row(self):
        return [0, 0, self.padding_page, 0]

    def padding_decode(self):
        return Span(new=1, length=1, pages=[self.padding_page])

    def record(self, B, N, key):
        rows = torch.tensor([self.padding_row()] * (N or B), device=self.device)
        last = torch.arange(B, device=self.device)
        attention = self.algorithm.graph_plan(B, N, key)
        if N:
            # As many tokens as there can be, all in one request.
            pages = [self.padding_page] * -(-N // self.cache.page_size)
            attention.load([Span(N, N, pages)] + [Span(0, 0, [])] * (B - 1))
        else:
            attention.load([self.padding_decode()] * B)
        if self.device.type != "cuda":
            # No graphs on a CPU. Run the same padded step, so that tests cover it.
            next_tokens = torch.zeros(B, dtype=torch.long)
            return Graph(
                rows, last, attention, next_tokens,
                lambda: next_tokens.copy_(self.step(rows, last, attention)),
            )  # fmt: skip

        # Warm up first: one-time setup inside PyTorch, and torch.compile's own compiling,
        # must not end up in the graph.
        for _ in range(2):
            self.step(rows, last, attention)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            next_tokens = self.step(rows, last, attention)
        return Graph(rows, last, attention, next_tokens, graph.replay)

    @torch.inference_mode()
    def step(self, rows, last, attention):
        """What gets recorded. Everything that changes between steps comes from its arguments."""
        batch = Batch.from_rows(rows, last, attention)
        # argmax inside the graph, so each graph keeps B tokens and not B * vocab_size logits.
        return self.model(batch, self.cache, self.compiled).argmax(-1)
