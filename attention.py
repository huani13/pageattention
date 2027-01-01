"""The attention algorithms. Engine(attention=...) picks one from ALGORITHMS.

An algorithm turns the requests of a step into a plan. All the rest of the code
only uses these methods, so adding an algorithm means writing one class and its plan:

    algorithm.plan(spans)           a loaded plan for any mix of prefill and decode
    algorithm.graph_key(spans)      what a CUDA graph depends on, besides its batch size
    algorithm.graph_plan(B, N, key) an empty plan for B requests, to record in a graph.
                                    N = 0: one new token each. Otherwise: up to N in total
    algorithm.graphs_prefill        whether it can do N > 0

    plan.load(spans)                on the CPU, before each step: send the page lists to the GPU
    plan.start()                    on the GPU, once per step, before the first layer
    plan.attend(q, k_pool, v_pool)  on the GPU, once per layer

A CUDA graph records start and attend, but not load. So load must write into the same
tensors every time, and must not wait for the GPU, or it would undo the overlap.

Shapes, with the letters of model.py: q is [N, q_heads, D], a pool is [pages, S, kv_heads, D],
and attend returns [N, q_heads * D].
"""

from itertools import accumulate, chain

import torch
import torch.nn.functional as F

from graphs import round_up, to_device


# ---------------------------------------------------------------------- gather


class Gather:
    """Pure PyTorch: copy each request's pages into one padded tensor, then call SDPA."""

    graphs_prefill = False  # each mix of chunk lengths has tensors of other shapes

    def __init__(self, cfg, cache):
        self.page_size = cache.page_size
        self.device = cache.k.device

    def plan(self, spans):
        # Requests with the same number of new tokens need no query padding. So all
        # single tokens (they come first) share a group, and each longer chunk gets its own.
        singles = [s for s in spans if s.new == 1]
        groups = [singles] if singles else []
        groups += [[s] for s in spans[len(singles) :]]
        plan = GatherPlan([self.group(len(g), g[0].new, max(len(s.pages) for s in g)) for g in groups])
        plan.load(spans)
        return plan

    def graph_key(self, spans):
        return round_up(max(len(s.pages) for s in spans))

    def graph_plan(self, B, N, P):
        return GatherPlan([self.group(B, 1, P)])

    def group(self, B, T, P):
        return GatherGroup(B, T, P, self.page_size, self.device)


class GatherPlan:
    def __init__(self, groups):
        self.groups = groups

    def load(self, spans):
        for g in self.groups:
            g.load(spans[: g.B])
            spans = spans[g.B :]

    def start(self):
        for g in self.groups:
            g.start()

    def attend(self, q, k_pool, v_pool):
        qs = q.split([g.B * g.T for g in self.groups])
        return torch.cat([g.attend(q, k_pool, v_pool) for g, q in zip(self.groups, qs)])


class GatherGroup:
    """B requests with T new tokens each, and page tables padded to P pages."""

    def __init__(self, B, T, P, page_size, device):
        self.B, self.T, self.P = B, T, P
        self.lengths = torch.empty(B, dtype=torch.long, device=device)
        # A tensor of its own, not a slice of a wider one: gathering pages was about 15%
        # slower when the table had gaps between its rows.
        self.page_table = torch.empty(B, P, dtype=torch.long, device=device)
        self.new = torch.arange(T, device=device)
        self.slots = torch.arange(P * page_size, device=device)

    def load(self, spans):
        device = self.lengths.device
        self.lengths.copy_(to_device([s.length for s in spans], device), non_blocking=True)
        # Pad short page tables with page 0. The mask hides it.
        table = [s.pages + [0] * (self.P - len(s.pages)) for s in spans]
        self.page_table.copy_(to_device(table, device), non_blocking=True)

    def start(self):
        # Token at position p may see positions 0..p. That one rule covers
        # causality, the unused end of the last page, and padded pages.
        positions = self.lengths[:, None] - self.T + self.new  # [B, T]
        self.mask = self.slots <= positions[:, None, :, None]  # [B, 1, T, P * S]

    def attend(self, q, k_pool, v_pool):
        q = q.unflatten(0, (self.B, self.T)).transpose(1, 2)
        k = self.gather(k_pool, q.shape[1])
        v = self.gather(v_pool, q.shape[1])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
        return out.transpose(1, 2).flatten(2).flatten(0, 1)

    def gather(self, pool, q_heads):
        # This copy is the price of pure PyTorch. FlashInfer reads pages in place.
        x = pool[self.page_table]  # [B, P, S, kv_heads, D]
        x = x.flatten(1, 2).transpose(1, 2)  # [B, kv_heads, P * S, D]
        return x.repeat_interleave(q_heads // pool.shape[2], dim=1)


# ------------------------------------------------------------------ flashinfer


class FlashInfer:
    """FlashInfer's kernel, which walks each request's page list and copies no K/V.

    It takes all requests in one call, whatever their lengths. Half precision only.
    On a CPU, a slow version of the same computation takes its place, for the tests.
    """

    graphs_prefill = True

    def __init__(self, cfg, cache):
        self.shape = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        self.page_size = cache.page_size
        self.num_pages = cache.k.shape[1]
        self.dtype = cache.k.dtype
        self.device = cache.k.device
        self.eager = None
        if self.device.type == "cuda":
            # Scratch space for the kernels. Plans can share it, because steps never overlap
            # on the GPU. FlashInfer recommends 128 MB, but a graph for 256 requests and 512 new
            # tokens reserves up to 143 MB.
            self.workspace = torch.empty(256 << 20, dtype=torch.uint8, device=self.device)
            self.eager = self.wrapper()

    def wrapper(self, **options):
        # FlashInfer has a decode wrapper too. With use_tensor_cores it runs the same kernel,
        # but it has one pinned buffer for its schedule where this one has two. With overlap,
        # a step is planned while the one before may still be reading that buffer.
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        return BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, kv_layout="NHD", backend="fa2", **options
        )

    def plan(self, spans):
        plan = FlashInferPlan(self, self.eager)
        plan.load(spans)
        return plan

    def graph_key(self, spans):
        return None  # the page lists can have any length

    def graph_plan(self, B, N, key):
        if self.device.type != "cuda":
            return FlashInferPlan(self, None)

        def buffer(n):
            return torch.zeros(n, dtype=torch.int32, device=self.device)

        wrapper = self.wrapper(
            use_cuda_graph=True,
            qo_indptr_buf=buffer(B + 1),
            paged_kv_indptr_buf=buffer(B + 1),
            paged_kv_indices_buf=buffer(self.num_pages * B),  # requests can share all pages
            paged_kv_last_page_len_buf=buffer(B),
            max_total_num_rows=N or B,
        )
        # Without the hint, FlashInfer prepares for one request having all the new tokens.
        return FlashInferPlan(self, wrapper, uniform_q_len=None if N else 1)


class FlashInferPlan:
    def __init__(self, algorithm, wrapper, **options):
        self.algorithm = algorithm
        self.wrapper = wrapper
        self.options = options

    def load(self, spans):
        a = self.algorithm

        def tensor(x):
            x = torch.tensor(x, dtype=torch.int32)
            return x.pin_memory() if self.wrapper else x

        q_ends = tensor([0, *accumulate(s.new for s in spans)])
        page_ends = tensor([0, *accumulate(len(s.pages) for s in spans)])
        pages = tensor(list(chain.from_iterable(s.pages for s in spans)))
        last_page_len = tensor([(s.length - 1) % a.page_size + 1 for s in spans])
        if not self.wrapper:
            self.lists = q_ends, page_ends, pages, last_page_len
            return
        # FlashInfer schedules on the CPU, so it wants the rest there. But it would wait
        # for the GPU while copying the page ids, unless they already are on the GPU.
        pages = pages.to(a.device, non_blocking=True)
        self.wrapper.plan(
            q_ends, page_ends, pages, last_page_len, *a.shape, a.page_size,
            causal=True, q_data_type=a.dtype, **self.options,
        )  # fmt: skip

    def start(self):
        pass

    def attend(self, q, k_pool, v_pool):
        if self.wrapper:
            return self.wrapper.run(q, (k_pool, v_pool)).flatten(1)
        return slow_paged_attention(q, k_pool, v_pool, *self.lists)


def slow_paged_attention(q, k_pool, v_pool, q_ends, page_ends, pages, last_page_len):
    """What FlashInfer computes, one request at a time."""
    S = k_pool.shape[1]
    result = torch.zeros_like(q.flatten(1))  # a graph may have more rows than new tokens
    for i, last in enumerate(last_page_len.tolist()):
        queries = q[q_ends[i] : q_ends[i + 1]].transpose(0, 1)  # [q_heads, T, D]
        if not queries.shape[1]:
            continue
        mine = pages[page_ends[i] : page_ends[i + 1]].to(q.device)
        length = (len(mine) - 1) * S + last
        k, v = (
            pool[mine].flatten(0, 1)[:length].transpose(0, 1)  # [kv_heads, length, D]
            .repeat_interleave(q.shape[1] // pool.shape[2], dim=0)
            for pool in (k_pool, v_pool)
        )  # fmt: skip
        slots = torch.arange(length, device=q.device)
        mask = slots <= slots[length - queries.shape[1] :, None]  # the queries come last
        out = F.scaled_dot_product_attention(queries, k, v, attn_mask=mask)
        result[q_ends[i] : q_ends[i + 1]] = out.transpose(0, 1).flatten(1)
    return result


ALGORITHMS = {"gather": Gather, "flashinfer": FlashInfer}
