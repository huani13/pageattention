"""CUDA graphs for decode steps.

Normally Python launches every GPU kernel one by one, and for one token per request
that takes longer than the kernels themselves. A CUDA graph records all the launches
of a step once, and then replays them with a single call.

A replay repeats exactly what was recorded: same kernels, same shapes, same memory
addresses. So each graph has its own input tensor that every step is copied into, and
the batch is padded to one of a few fixed shapes.
"""

from dataclasses import dataclass
from typing import Callable

import torch

from model import Batch, Group


def round_up(n):
    """Up to 8 exact, then 10, 12, 14, 16, 20, 24, 28, 32, 40, ...

    Few sizes, so few graphs, but never more than 25% padding. That matters because
    gathering copies the padding too.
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
    inputs: torch.Tensor  # [B, 4 + P], see DecodeGraphs.run
    next_tokens: torch.Tensor  # [B], overwritten by every replay
    replay: Callable


class DecodeGraphs:
    def __init__(self, model, cache, dummy_page, compiled):
        self.model = model
        self.cache = cache
        # Padding rows need somewhere to write their K/V. No request owns this page.
        self.dummy_page = dummy_page
        self.compiled = compiled
        self.device = cache.k.device
        self.graphs = {}  # (B, P) -> Graph, recorded the first time a shape shows up
        # One memory pool for all graphs, which is safe because they never run at once.
        self.pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def run(self, rows, unknown=None):
        """Decode one token per request. Returns the next tokens, [num requests].

        A row is [token, position, write_page, write_offset, *page table of the request].
        unknown: (rows, tokens), input tokens that only the GPU knows so far.
        """
        B = round_up(len(rows))
        P = round_up(max(map(len, rows)) - 4)
        if (B, P) not in self.graphs:
            self.graphs[B, P] = self.record(B, P)
        graph = self.graphs[B, P]

        padded = [row + [self.dummy_page] * (4 + P - len(row)) for row in rows]
        padded += [self.padding_row(P)] * (B - len(rows))
        graph.inputs.copy_(to_device(padded, self.device))
        if unknown:
            graph.inputs[unknown[0], 0] = unknown[1]
        graph.replay()
        return graph.next_tokens[: len(rows)]

    def padding_row(self, P):
        return [0, 0, self.dummy_page, 0] + [self.dummy_page] * P

    def record(self, B, P):
        inputs = torch.tensor([self.padding_row(P)] * B, device=self.device)
        if self.device.type != "cuda":
            # No graphs on a CPU. Run the same padded step, so that tests cover it.
            next_tokens = torch.zeros(B, dtype=torch.long)
            return Graph(inputs, next_tokens, lambda: next_tokens.copy_(self.decode(inputs)))

        # Warm up first: one-time setup inside PyTorch, and torch.compile's own compiling,
        # must not end up in the graph.
        for _ in range(2):
            self.decode(inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            next_tokens = self.decode(inputs)
        return Graph(inputs, next_tokens, graph.replay)

    @torch.inference_mode()
    def decode(self, inputs):
        """What gets recorded. Everything that changes between steps comes from inputs."""
        # A real copy: columns have gaps between their values, and torch.compile would compile
        # again for every gap size. contiguous() is not enough, it skips single rows.
        columns = inputs[:, :4].T.clone(memory_format=torch.contiguous_format)
        tokens, positions, write_page, write_offset = columns.unbind()
        # Without the gaps too: gathering pages was about 15% slower when the table had them.
        table = inputs[:, 4:].contiguous()
        B, P = table.shape
        slots = torch.arange(P * self.cache.page_size, device=self.device)
        mask = slots <= positions.view(B, 1, 1, 1)  # the same rule as Engine.build_group
        batch = Batch(
            tokens=tokens,
            positions=positions,
            write_page=write_page,
            write_offset=write_offset,
            last=torch.arange(B, device=self.device),
            groups=[Group(0, B, 1, table, mask)],
        )
        # argmax inside the graph, so each graph keeps B tokens and not B * vocab_size logits.
        return self.model(batch, self.cache, self.compiled).argmax(-1)
