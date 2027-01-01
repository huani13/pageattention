"""Qwen3 in plain PyTorch. The attention itself, which reads a paged KV cache, is in attention.py.

Shape letters used below:
    N   new tokens in this step, all requests packed back to back
    B   requests that are attended together
    T   new tokens per request, among those
    P   pages per request, among those (padded to the longest)
    S   page size, in tokens
    D   head dimension
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.fx.experimental._config
import torch.nn.functional as F
from torch import nn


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
    """One big pool of pages. Any page can belong to any request."""

    def __init__(self, cfg, num_pages, page_size, device, dtype):
        self.page_size = page_size
        shape = (
            cfg.num_hidden_layers,
            num_pages,
            page_size,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)


@dataclass
class Batch:
    tokens: torch.Tensor  # [N]
    positions: torch.Tensor  # [N] position of each token inside its own request
    write_page: torch.Tensor  # [N] page that receives this token's K/V
    write_offset: torch.Tensor  # [N] slot inside that page
    last: torch.Tensor  # [num requests] row of each request's last new token
    attention: Any  # the plan of an algorithm in attention.py

    @classmethod
    def from_rows(cls, rows, last, attention):
        """rows: [N, 4], with token, position, write_page and write_offset."""
        # A real copy: columns have gaps between their values, and torch.compile would compile
        # again for every gap size. contiguous() is not enough, it skips single rows.
        columns = rows.T.clone(memory_format=torch.contiguous_format)
        return cls(*columns.unbind(), last, attention)


class Span(NamedTuple):
    """What one request does in a step: its last `new` tokens attend to all `length`.

    To fill up a graph, there can also be requests with no tokens and no pages.
    """

    new: int
    length: int  # cached tokens, the new ones included
    pages: list[int]  # exactly the pages that hold them, in order


def apply_rope(x, cos, sin):
    # x: [N, heads, D], cos/sin: [N, 1, D / 2]
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q_heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.D = cfg.head_dim
        # Q, K and V in one matrix: one large multiplication is faster than three small ones.
        self.heads = [self.q_heads, self.kv_heads, self.kv_heads]
        self.qkv_proj = nn.Linear(cfg.hidden_size, sum(self.heads) * self.D, bias=False)
        self.o_proj = nn.Linear(self.q_heads * self.D, cfg.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)

    def write(self, x, cos, sin, page, offset, k_pool, v_pool):
        """Write the new K/V into its pages. Returns the queries, [N, q_heads, D].

        k_pool / v_pool: this layer's pages, [pages, S, kv_heads, D].
        """
        q, k, v = self.qkv_proj(x).unflatten(-1, (-1, self.D)).split(self.heads, dim=1)
        k_pool[page, offset] = apply_rope(self.k_norm(k), cos, sin)
        v_pool[page, offset] = v
        return apply_rope(self.q_norm(q), cos, sin)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, batch, k_pool, v_pool, cos, sin, compiled=False):
        before, after = COMPILED if compiled else PLAIN
        q = before(self, x, cos, sin, batch.write_page, batch.write_offset, k_pool, v_pool)
        out = batch.attention.attend(q, k_pool, v_pool)
        return after(self, x, out)

    def before(self, x, *args):
        """Everything in front of the attention, and the K/V write."""
        return self.self_attn.write(self.input_layernorm(x), *args)

    def after(self, x, out):
        """Everything behind it."""
        x = x + self.self_attn.o_proj(out)
        return x + self.mlp(self.post_attention_layernorm(x))


# torch.compile fuses the many small operations around the attention into a few kernels.
# The attention stays as it is: compiled, it made decode steps with 16 or more requests
# over 2.5x slower (EXPERIMENTS.md, 3).
# All layers share the compiled code. dynamic=True makes it work for any number of tokens,
# except that PyTorch compiles separately for 1 token.
#
# The K/V write in Block.before must stay in place. torch.compile copies the whole cache
# if K and V share one tensor, or if one function writes to several layers. So keep the
# pools separate and compile one layer at a time.

# Otherwise sizes that are equal by chance in the first call are assumed to be always equal.
torch.fx.experimental._config.use_duck_shape = False
PLAIN = (Block.before, Block.after)
COMPILED = (
    torch.compile(Block.before, dynamic=True, fullgraph=True),
    torch.compile(Block.after, dynamic=True, fullgraph=True),
)


# Our name -> the checkpoint's, in the order that the code above splits them.
MERGED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}


def merge_projections(weights):
    for merged, parts in MERGED.items():
        first = f"{parts[0]}.weight"
        for prefix in [name.removesuffix(first) for name in weights if name.endswith(first)]:
            matrices = [weights.pop(f"{prefix}{part}.weight") for part in parts]
            weights[f"{prefix}{merged}.weight"] = torch.cat(matrices)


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
        merge_projections(weights)
        if cfg.tie_word_embeddings:
            weights["lm_head.weight"] = weights["embed_tokens.weight"]

        with torch.device("meta"):
            model = cls(cfg)
        model.load_state_dict(weights, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.to(device=device, dtype=dtype).eval()

    @torch.inference_mode()
    def forward(self, batch, cache, compiled=False):
        """Run one step. Returns next-token logits, [num requests, vocab_size]."""
        x = self.embed_tokens(batch.tokens)  # [N, hidden_size]

        D = self.cfg.head_dim
        freqs = self.cfg.rope_theta ** (-torch.arange(0, D, 2, device=x.device).double() / D)
        angles = batch.positions[:, None, None] * freqs  # [N, 1, D / 2]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        batch.attention.start()
        for i, layer in enumerate(self.layers):
            x = layer(x, batch, cache.k[i], cache.v[i], cos, sin, compiled)

        # Only each request's last token predicts something we need.
        return self.lm_head(self.norm(x[batch.last]))
