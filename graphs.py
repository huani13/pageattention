"""CUDA graphs for decode steps.

Normally Python launches every GPU kernel one by one, and for one token per request
that takes longer than the kernels themselves. A CUDA graph records all the launches
of a step once, and then replays them with a single call.

A replay repeats exactly what was recorded: same kernels, same shapes, same memory
addresses. So each graph has its own input tensor that every step is copied into, and
the batch is padded to one of a few fixed shapes.
"""

from dataclasses import dataclass
from typing import Any, Callable

import torch

from model import Batch


def round_up(n):
    """Up to 8 exact, then 10, 12, 14, 16, 20, 24, 28, 32, 40, ...

    Few sizes, so few graphs, but never more than 25% padding.
    """
    step = max(1, 2 ** (n.bit_length() - 3))
    return -(-n // step) * step


def to_device(x, device):
    """A tensor from a list, without waiting for the GPU.

    A normal copy to the GPU first waits for all work queued there, which would undo
    the overlap. From pinned memory, the copy can be queued like any other work.
    """
    x = torch.tensor(x)
    return x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x


@dataclass
class Graph:
    inputs: torch.Tensor  # [B, 4], see DecodeGraphs.run
    attention: Any  # the plan it was recorded with
    next_tokens: torch.Tensor  # [B], overwritten by every replay
    replay: Callable


class DecodeGraphs:
    def __init__(self, model, cache, algorithm, padding, compiled):
        self.model = model
        self.cache = cache
        self.algorithm = algorithm
        self.padding = padding  # (row, span) of a request that doesn't exist
        self.compiled = compiled
        self.device = cache.k.device
        self.graphs = {}  # (B, algorithm's key) -> Graph, recorded when first needed
        # One memory pool for all graphs, which is safe because they never run at once.
        self.pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def run(self, rows, spans, unknown=None):
        """Decode one token per request. Returns the next tokens, [num requests].

        A row is [token, position, write_page, write_offset]. spans: see attention.py.
        unknown: (rows, tokens), input tokens that only the GPU knows so far.
        """
        n, B = len(rows), round_up(len(rows))
        key = B, self.algorithm.graph_key(spans)
        if key not in self.graphs:
            self.graphs[key] = self.record(*key)
        graph = self.graphs[key]

        row, span = self.padding
        graph.inputs.copy_(to_device(rows + [row] * (B - n), self.device), non_blocking=True)
        if unknown:
            graph.inputs[unknown[0], 0] = unknown[1]
        graph.attention.load(spans + [span] * (B - n))
        graph.replay()
        return graph.next_tokens[:n]

    def record(self, B, key):
        row, span = self.padding
        inputs = torch.tensor([row] * B, device=self.device)
        attention = self.algorithm.graph_plan(B, key)
        attention.load([span] * B)
        if self.device.type != "cuda":
            # No graphs on a CPU. Run the same padded step, so that tests cover it.
            next_tokens = torch.zeros(B, dtype=torch.long)
            return Graph(
                inputs, attention, next_tokens, lambda: next_tokens.copy_(self.decode(inputs, attention))
            )

        # Warm up first: one-time setup inside PyTorch, and torch.compile's own compiling,
        # must not end up in the graph.
        for _ in range(2):
            self.decode(inputs, attention)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            next_tokens = self.decode(inputs, attention)
        return Graph(inputs, attention, next_tokens, graph.replay)

    @torch.inference_mode()
    def decode(self, inputs, attention):
        """What gets recorded. Everything that changes between steps comes from its arguments."""
        # A real copy: columns have gaps between their values, and torch.compile would compile
        # again for every gap size. contiguous() is not enough, it skips single rows.
        columns = inputs.T.clone(memory_format=torch.contiguous_format)
        tokens, positions, write_page, write_offset = columns.unbind()
        batch = Batch(
            tokens=tokens,
            positions=positions,
            write_page=write_page,
            write_offset=write_offset,
            last=torch.arange(len(inputs), device=self.device),
            attention=attention,
        )
        # argmax inside the graph, so each graph keeps B tokens and not B * vocab_size logits.
        return self.model(batch, self.cache, self.compiled).argmax(-1)
