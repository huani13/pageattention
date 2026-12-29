"""Qwen3 in plain PyTorch, with attention that reads a paged KV cache.

Attention has four paths, and the engine picks one per group:
    gather     copy each request's pages into one padded tensor, then call SDPA
    in place   bring the queries to the pages instead, so no K/V is ever copied
    flex       FlexAttention: compile a kernel that walks each request's page list
    varlen     varlen_attn: call FlashAttention's ready-made kernel that does the same

Shape letters used below:
    N   new tokens in this step, all requests packed back to back
    B   requests in an attention group
    T   new tokens per request in that group
    P   pages per request in that group (padded to the longest)
    S   page size, in tokens
    D   head dimension
"""

import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.nn.attention.varlen import varlen_attn


@dataclass
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    @classmethod
    def from_file(cls, path):
        raw = json.loads(Path(path).read_text())
        # Newer transformers versions nest rope_theta under rope_parameters.
        raw.setdefault("rope_theta", raw.get("rope_parameters", {}).get("rope_theta"))
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})


class PagedKVCache:
    """One big pool of pages. Any page can belong to any request.

    k and v are always indexed [layer, page, kv_head, slot, D]. token_major only
    changes the order in memory: slots before heads, so that all pages together
    are one long run of tokens. The flex and varlen paths need that to read the pool
    uncopied.
    """

    def __init__(self, cfg, num_pages, page_size, device, dtype, token_major=False):
        self.page_size = page_size
        L, heads, D = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim

        def pool():
            if token_major:
                shape = (L, num_pages, page_size, heads, D)
                return torch.zeros(shape, device=device, dtype=dtype).transpose(2, 3)
            # Heads first, so (page, head) is a ready bmm batch for the in-place path.
            return torch.zeros((L, num_pages, heads, page_size, D), device=device, dtype=dtype)

        self.k, self.v = pool(), pool()


@dataclass
class Group:
    """Requests with the same number of new tokens, so attention needs no query padding.

    Its tokens are rows [start : start + B * T] of the packed batch.
    """

    start: int
    B: int
    T: int
    page_table: torch.Tensor  # [B, P] page ids in logical order
    mask: torch.Tensor  # [B, 1, T, P * S] True = may attend


@dataclass
class InPlaceGroup:
    """Requests with 1 new token each, attending to pages [0 : H] of the pool in place.

    Every page has at most one owner. Unowned pages in that range are masked out.
    """

    start: int
    B: int
    owner: torch.Tensor  # [H] which request (0..B-1) each page belongs to
    mask: torch.Tensor  # [H, 1, 1, S] True = may attend


@dataclass
class FlexGroup:
    """Requests attended with FlexAttention, laid out as R rows of T query tokens.

        decode    R = requests (padded), T = 1: each row has its own page list
        prefill   R = 1, T = all prompt tokens (padded), packed back to back

    The page lists say which pages the kernel visits. They work on blocks of Q
    queries, so a block that straddles two requests visits the pages of both. The
    exact rule (own pages, own past) comes from the four tensors below them.
    """

    start: int
    n: int  # real tokens. The other R * T - n are padding, and their output is dropped
    q_block: int  # Q
    num_pages: torch.Tensor  # [R, 1, T / Q] length of each page list
    pages: torch.Tensor  # [R, 1, T / Q, pool pages] the page lists, padded with 0
    q_req: torch.Tensor  # [R, T] which request each query belongs to
    q_pos: torch.Tensor  # [R, T] its position in that request
    owner: torch.Tensor  # [pool pages] which request owns each page, -1 = nobody
    first_pos: torch.Tensor  # [pool pages] position held by each page's slot 0


@dataclass
class VarlenGroup:
    """Requests attended with varlen_attn, their n new tokens packed back to back.

    The kernel takes a request's queries to be the last of its tokens. So lengths is
    all it needs to know for causality and for the unused end of the last page.
    """

    start: int
    n: int
    q_ends: torch.Tensor  # [B + 1] request i's queries are rows q_ends[i] : q_ends[i + 1]
    k_ends: torch.Tensor  # [B + 1] the same for K/V. Required, but page_table replaces it
    lengths: torch.Tensor  # [B] cached tokens per request, the new ones included
    page_table: torch.Tensor  # [B, P] page ids in logical order, padded with 0
    max_q: int  # most new tokens in any request
    max_k: int  # largest length


@dataclass
class Batch:
    tokens: torch.Tensor  # [N]
    positions: torch.Tensor  # [N] position of each token inside its own request
    write_page: torch.Tensor  # [N] page that receives this token's K/V
    write_offset: torch.Tensor  # [N] slot inside that page
    last: torch.Tensor  # [num requests] row of each request's last new token
    groups: list[Group | InPlaceGroup | FlexGroup | VarlenGroup]


def apply_rope(x, cos, sin):
    # x: [N, heads, D], cos/sin: [N, 1, D / 2]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


def flex_paged_attention(
    q, k, v, num_pages, pages, q_req, q_pos, owner, first_pos, page_size, q_block
):
    """q: [R, q_heads, T, D], k/v: [1, kv_heads, pool tokens, D]. Returns q's shape."""

    # Compiled into the kernel. kv_idx is a token's place in the pool, not in its request.
    def mask_mod(b, h, q_idx, kv_idx):
        page = kv_idx // page_size
        mine = owner[page] == q_req[b, q_idx]
        return mine & (first_pos[page] + kv_idx % page_size <= q_pos[b, q_idx])

    block_mask = BlockMask.from_kv_blocks(
        num_pages,
        pages,
        BLOCK_SIZE=(q_block, page_size),
        mask_mod=mask_mod,
        seq_lengths=(q.shape[2], k.shape[2]),
        compute_q_blocks=False,  # only the backward pass needs them
    )
    options = None
    if q.shape[2] > 1:
        # Keep prefill on the general kernel, and its tiles inside our blocks.
        options = {
            "FORCE_USE_FLEX_ATTENTION": True,
            "BLOCK_M": q_block,
            "BLOCK_N": min(page_size, 64),
        }
    return flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True, kernel_options=options)


# dynamic=False: a new shape compiles a new kernel. Left to itself, PyTorch would
# make the batch size dynamic after its first change, and FlexAttention only uses
# its fast decode kernel when the batch size is a constant. The engine pads to a
# few fixed shapes, but still more than the default limit of 8 recompiles.
torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
compiled_flex_paged_attention = torch.compile(flex_paged_attention, dynamic=False, fullgraph=True)


def slow_varlen_attn(
    q, k, v, cu_seq_q, cu_seq_k, max_q, max_k, *, window_size, enable_gqa, seqused_k, block_table
):
    """What varlen_attn computes for us, one request at a time. It has no CPU version."""
    outs = []
    for i, (start, end) in enumerate(pairwise(cu_seq_q.tolist())):
        length = seqused_k[i].item()
        keys, values = (
            pool[block_table[i]].flatten(0, 1)[:length].transpose(0, 1)  # [kv_heads, length, D]
            .repeat_interleave(q.shape[1] // pool.shape[2], dim=0)
            for pool in (k, v)
        )
        slots = torch.arange(length, device=q.device)
        mask = slots <= slots[length - (end - start) :, None]  # the queries come last
        out = F.scaled_dot_product_attention(q[start:end].transpose(0, 1), keys, values, attn_mask=mask)
        outs.append(out.transpose(0, 1))
    return torch.cat(outs)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q_heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.D = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.q_heads * self.D, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.D, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.D, bias=False)
        self.o_proj = nn.Linear(self.q_heads * self.D, cfg.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)

    def forward(self, x, batch, k_pool, v_pool, cos, sin):
        # k_pool / v_pool: this layer's pages, [num_pages, kv_heads, S, D]
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.q_heads, self.D)))
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv_heads, self.D)))
        v = self.v_proj(x).unflatten(-1, (self.kv_heads, self.D))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # 1. Write the new K/V into its pages.
        k_pool[batch.write_page, :, batch.write_offset] = k
        v_pool[batch.write_page, :, batch.write_offset] = v

        # 2. Attend, one group at a time.
        outs = []
        paths = {
            Group: self.attend,
            InPlaceGroup: self.attend_in_place,
            FlexGroup: self.attend_flex,
            VarlenGroup: self.attend_varlen,
        }
        for g in batch.groups:
            outs.append(paths[type(g)](q, g, k_pool, v_pool))
        return self.o_proj(torch.cat(outs))

    def attend(self, q, g, k_pool, v_pool):
        q = q[g.start : g.start + g.B * g.T].unflatten(0, (g.B, g.T)).transpose(1, 2)
        k = self.gather(k_pool, g.page_table)
        v = self.gather(v_pool, g.page_table)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=g.mask)
        return out.transpose(1, 2).flatten(2).flatten(0, 1)  # [B * T, q_heads * D]

    def gather(self, pool, page_table):
        x = pool[page_table]  # [B, P, kv_heads, S, D]
        x = x.transpose(1, 2).flatten(2, 3)  # [B, kv_heads, P * S, D]
        return x.repeat_interleave(self.q_heads // self.kv_heads, dim=1)

    def attend_in_place(self, q, g, k_pool, v_pool):
        """Attention without copying K/V: score every page, then merge per request.

        R = q_heads / kv_heads, the query heads that share one K/V head.
        """
        H, S = len(g.owner), k_pool.shape[2]
        R = self.q_heads // self.kv_heads
        # Softmax needs more precision than bfloat16.
        wide = torch.promote_types(q.dtype, torch.float32)
        k = k_pool[:H].flatten(0, 1)  # [H * kv_heads, S, D], a view
        v = v_pool[:H].flatten(0, 1)

        # Send each request's query to all of its pages, and score them.
        q = q[g.start : g.start + g.B].unflatten(1, (self.kv_heads, R))  # [B, kv_heads, R, D]
        q = q[g.owner].flatten(0, 1)  # [H * kv_heads, R, D]
        scores = torch.bmm(q, k.transpose(1, 2)).to(wide) / self.D**0.5
        scores = scores.view(H, self.kv_heads, R, S).masked_fill(~g.mask, float("-inf"))

        # Softmax over all pages of a request: subtract its max, exp, divide by its sum.
        merged = (g.B, self.kv_heads, R)
        index = g.owner[:, None, None].expand(H, self.kv_heads, R)
        top = scores.new_full(merged, float("-inf"))
        top.scatter_reduce_(0, index, scores.amax(-1), "amax")
        weights = (scores - top[g.owner].unsqueeze(-1)).exp()
        total = scores.new_zeros(merged).index_add_(0, g.owner, weights.sum(-1))

        # Weighted sum of V inside each page, then add up the pages of each request.
        out = torch.bmm(weights.to(v.dtype).flatten(0, 1), v).to(wide)
        out = out.view(H, self.kv_heads, R, self.D)
        out = out.new_zeros(*merged, self.D).index_add_(0, g.owner, out)
        return (out / total.unsqueeze(-1)).to(v.dtype).flatten(1)  # [B, q_heads * D]

    def attend_flex(self, q, g, k_pool, v_pool):
        R, T = g.q_req.shape
        q = q[g.start : g.start + g.n]
        q = F.pad(q, (0, 0, 0, 0, 0, R * T - g.n))  # pad the token dimension
        q = q.unflatten(0, (R, T)).transpose(1, 2)  # [R, q_heads, T, D]
        # The whole pool as one sequence, shared by every row. A view: .view() would
        # raise if the pool were not token_major.
        k, v = (
            pool.transpose(1, 2).view(1, -1, self.kv_heads, self.D).transpose(1, 2)
            for pool in (k_pool, v_pool)
        )
        # The kernel only exists compiled. Uncompiled, PyTorch scores the whole pool
        # and uses nothing but mask_mod: slow, but good enough to test the mask on CPU.
        attention = compiled_flex_paged_attention if q.is_cuda else flex_paged_attention
        out = attention(
            q, k, v, g.num_pages, g.pages, g.q_req, g.q_pos, g.owner, g.first_pos,
            k_pool.shape[2], g.q_block,
        )
        return out.transpose(1, 2).flatten(2).flatten(0, 1)[: g.n]  # [n, q_heads * D]

    def attend_varlen(self, q, g, k_pool, v_pool):
        attention = varlen_attn if q.is_cuda else slow_varlen_attn
        out = attention(
            q[g.start : g.start + g.n],
            k_pool.transpose(1, 2),  # [pool pages, S, kv_heads, D], as it is in memory
            v_pool.transpose(1, 2),
            g.q_ends,
            g.k_ends,
            g.max_q,
            g.max_k,
            window_size=(-1, 0),  # causal
            enable_gqa=True,
            seqused_k=g.lengths,
            block_table=g.page_table,
        )
        return out.flatten(1)  # [n, q_heads * D]


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, *args):
        x = x + self.self_attn(self.input_layernorm(x), *args)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    @classmethod
    def load(cls, path, device="cuda", dtype=torch.bfloat16):
        """Load a Hugging Face checkpoint folder (config.json + *.safetensors)."""
        from safetensors.torch import load_file

        path = Path(path)
        cfg = Config.from_file(path / "config.json")
        weights = {}
        for file in sorted(path.glob("*.safetensors")):
            weights.update(load_file(file))
        weights = {name.removeprefix("model."): w for name, w in weights.items()}
        if cfg.tie_word_embeddings:
            weights["lm_head.weight"] = weights["embed_tokens.weight"]

        with torch.device("meta"):
            model = cls(cfg)
        model.load_state_dict(weights, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.to(device=device, dtype=dtype).eval()

    @torch.inference_mode()
    def forward(self, batch, cache):
        """Run one step. Returns next-token logits, [num requests, vocab_size]."""
        x = self.embed_tokens(batch.tokens)  # [N, hidden_size]

        D = self.cfg.head_dim
        freqs = self.cfg.rope_theta ** (-torch.arange(0, D, 2, device=x.device).double() / D)
        angles = batch.positions[:, None, None] * freqs  # [N, 1, D / 2]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        for i, layer in enumerate(self.layers):
            x = layer(x, batch, cache.k[i], cache.v[i], cos, sin)

        # Only each request's last token predicts something we need.
        return self.lm_head(self.norm(x[batch.last]))
