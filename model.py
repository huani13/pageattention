"""Qwen3 in plain PyTorch, with attention that reads a paged KV cache.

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
from pathlib import Path

import torch
import torch._dynamo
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
class Batch:
    tokens: torch.Tensor  # [N]
    positions: torch.Tensor  # [N] position of each token inside its own request
    write_page: torch.Tensor  # [N] page that receives this token's K/V
    write_offset: torch.Tensor  # [N] slot inside that page
    last: torch.Tensor  # [num requests] row of each request's last new token
    groups: list[Group]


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
        self.q_proj = nn.Linear(cfg.hidden_size, self.q_heads * self.D, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.D, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.D, bias=False)
        self.o_proj = nn.Linear(self.q_heads * self.D, cfg.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.D, eps=cfg.rms_norm_eps)

    def write(self, x, cos, sin, page, offset, k_pool, v_pool):
        """Write the new K/V into its pages. Returns the queries, [N, q_heads, D].

        k_pool / v_pool: this layer's pages, [pages, S, kv_heads, D].
        """
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.q_heads, self.D)))
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv_heads, self.D)))
        k_pool[page, offset] = apply_rope(k, cos, sin)
        v_pool[page, offset] = self.v_proj(x).unflatten(-1, (self.kv_heads, self.D))
        return apply_rope(q, cos, sin)

    def attend(self, q, page_table, mask, k_pool, v_pool):
        """Attention for one group. q: [B * T, q_heads, D]. Returns [B * T, q_heads * D]."""
        q = q.unflatten(0, (page_table.shape[0], mask.shape[2])).transpose(1, 2)
        k = self.gather(k_pool, page_table)
        v = self.gather(v_pool, page_table)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).flatten(2).flatten(0, 1)

    def gather(self, pool, page_table):
        # This copy is the price of pure PyTorch. FlashInfer reads pages in place.
        x = pool[page_table]  # [B, P, S, kv_heads, D]
        x = x.flatten(1, 2).transpose(1, 2)  # [B, kv_heads, P * S, D]
        return x.repeat_interleave(self.q_heads // self.kv_heads, dim=1)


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

    def forward(self, x, batch, k_pool, v_pool, cos, sin, compiled=False):
        before, attend, after = COMPILED if compiled else PLAIN
        q = before(self, x, cos, sin, batch.write_page, batch.write_offset, k_pool, v_pool)
        outs = [
            attend(self.self_attn, q[g.start : g.start + g.B * g.T], g.page_table, g.mask, k_pool, v_pool)
            for g in batch.groups
        ]
        return after(self, x, torch.cat(outs))

    def before(self, x, *args):
        """Everything in front of the attention, and the K/V write."""
        return self.self_attn.write(self.input_layernorm(x), *args)

    def after(self, x, out):
        """Everything behind it."""
        x = x + self.self_attn.o_proj(out)
        return x + self.mlp(self.post_attention_layernorm(x))


# torch.compile fuses the many small operations of a layer into a few kernels.
# Three functions instead of one, because the number of groups changes between steps, and
# one function around the loop over them would be compiled again for every number.
# All layers share the compiled code. dynamic=True makes it work for any number of tokens,
# requests and pages, except that PyTorch compiles separately for sizes of 1.
#
# The K/V write in Block.before must stay in place. torch.compile copies the whole cache
# if K and V share one tensor, or if one function writes to several layers. So keep the
# pools separate and compile one layer at a time.

# Otherwise sizes that are equal by chance in the first call are assumed to be always equal.
torch.fx.experimental._config.use_duck_shape = False
# The default of 8 versions per function is tight for attend, and one more is an error.
torch._dynamo.config.recompile_limit = 32
PLAIN = (Block.before, Attention.attend, Block.after)
COMPILED = tuple(torch.compile(f, dynamic=True, fullgraph=True) for f in PLAIN)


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
    def forward(self, batch, cache, compiled=False):
        """Run one step. Returns next-token logits, [num requests, vocab_size]."""
        x = self.embed_tokens(batch.tokens)  # [N, hidden_size]

        D = self.cfg.head_dim
        freqs = self.cfg.rope_theta ** (-torch.arange(0, D, 2, device=x.device).double() / D)
        angles = batch.positions[:, None, None] * freqs  # [N, 1, D / 2]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        for i, layer in enumerate(self.layers):
            x = layer(x, batch, cache.k[i], cache.v[i], cos, sin, compiled)

        # Only each request's last token predicts something we need.
        return self.lm_head(self.norm(x[batch.last]))
