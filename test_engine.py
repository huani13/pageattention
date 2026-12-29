"""Check the engine against Hugging Face's Qwen3 on a tiny random model (CPU is fine).

    pip install pytest transformers
    pytest test_engine.py
"""

import copy
import functools
import random

import pytest
import torch
from torch.nn.attention.varlen import varlen_attn
from transformers import Qwen3Config, Qwen3ForCausalLM

import model as model_module
from engine import Engine
from model import Qwen3, slow_varlen_attn


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.manual_seed(0)
    reference = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=199,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,  # 2 per K/V head: the flex decode kernel needs a power of 2
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            tie_word_embeddings=True,
            initializer_range=0.5,  # large weights give varied, not repetitive, output
        )
    )
    path = tmp_path_factory.mktemp("model")
    reference.save_pretrained(path)
    # float64, so rounding can't flip an argmax and hide or fake a bug
    return reference.double().eval(), Qwen3.load(path, device="cpu", dtype=torch.float64)


@functools.cache
@torch.inference_mode()
def expected_output(reference, prompt, max_tokens):
    """The slow, obviously correct way: no batching and no cache."""
    tokens = list(prompt)
    for _ in range(max_tokens):
        tokens.append(reference(torch.tensor([tokens]), use_cache=False).logits[0, -1].argmax().item())
    return tokens[len(prompt) :]


SETTINGS = {
    "default": dict(),
    "small_chunks": dict(token_budget=8, max_running=4),
    "one_token_pages": dict(page_size=1, num_pages=600),
    "big_pages": dict(page_size=128, num_pages=16),
    "preemption": dict(page_size=4, num_pages=30, token_budget=16, max_running=8),
    "in_place": dict(in_place_min_tokens=0),
    "flex": dict(flex=True),
    "flex_small_chunks": dict(flex=True, page_size=16, token_budget=40, max_running=5),
    "flex_preemption": dict(flex=True, page_size=16, num_pages=6, max_running=8),
    "varlen": dict(varlen=True),
    "varlen_small_chunks": dict(varlen=True, page_size=16, token_budget=40, max_running=5),
    "varlen_preemption": dict(varlen=True, page_size=16, num_pages=6, max_running=8),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_matches_reference(models, name):
    reference, model = models
    check_against_reference(reference, model, SETTINGS[name], "preemption" in name)


# Compiled FlexAttention has code of its own, which only runs on a GPU: page lists
# and generated kernels. Inductor doesn't support float64 there, hence float32.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", [name for name in SETTINGS if name.startswith("flex")])
def test_compiled_flex_matches_reference(models, name):
    reference, model = models
    model = copy.deepcopy(model).to("cuda", torch.float32)
    check_against_reference(reference, model, SETTINGS[name], "preemption" in name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_flex_decode_uses_the_decode_kernel(models, monkeypatch):
    """PyTorch falls back to its general kernel without telling us, so spy on its choice."""
    from torch._inductor.kernel.flex import flex_attention as lowering

    choices, decide = [], lowering._use_flex_decoding

    def spy(query, *args):
        decode_kernel = decide(query, *args)
        choices.append((int(query.get_size()[2]) == 1, decode_kernel))
        return decode_kernel

    monkeypatch.setattr(lowering, "_use_flex_decoding", spy)
    monkeypatch.setattr(torch._inductor.config, "fx_graph_cache", False)
    torch._dynamo.reset()  # forget kernels compiled by earlier tests
    engine = Engine(copy.deepcopy(models[1]).to("cuda", torch.float32), flex=True)
    for _ in range(3):
        engine.add_request([1, 2, 3, 4, 5], 4)
    while engine.has_work():
        engine.step()
    # (is it decode, did it get the decode kernel)
    assert set(choices) == {(True, True), (False, False)}


def check_against_reference(reference, model, settings, expect_preemption):
    rng = random.Random(1)
    jobs = [
        ([rng.randrange(199) for _ in range(rng.choice([1, 2, 7, 16, 17, 33, 60]))], rng.randint(1, 30))
        for _ in range(14)
    ]
    engine = Engine(model, **settings)

    outputs, pending = {}, list(jobs)
    while pending or engine.has_work():
        # Requests arrive while others are already running.
        for prompt, max_tokens in pending[:2]:
            outputs[engine.add_request(prompt, max_tokens)] = []
        pending = pending[2:]
        for req_id, token, _ in engine.step():
            outputs[req_id].append(token)

        used = [page for req in engine.running for page in req.pages]
        assert sorted([*used, *engine.free_pages]) == list(range(engine.num_pages))

    for (prompt, max_tokens), output in zip(jobs, outputs.values()):
        assert output == expected_output(reference, tuple(prompt), max_tokens)
    if expect_preemption:
        assert engine.num_preemptions > 0


def test_flex_page_lists_cover_the_mask(models, monkeypatch):
    """On CPU the page lists are ignored, so check them against the mask directly."""
    engine = Engine(models[1], flex=True, page_size=16, num_pages=40, token_budget=100)
    S, build, kinds = engine.page_size, engine.build_flex_group, set()

    def checked_build(start, scheduled, decode):
        g = build(start, scheduled, decode)
        kinds.add(decode)
        slots = torch.arange(engine.num_pages * S)
        page = slots // S
        mask = g.owner[page] == g.q_req[..., None]  # [R, T, pool tokens]
        mask &= g.first_pos[page] + slots % S <= g.q_pos[..., None]
        # Each real query sees exactly its own past, the token itself included.
        assert mask.sum(-1).flatten()[: g.n].tolist() == (g.q_pos.flatten()[: g.n] + 1).tolist()
        for r, t in mask.any(-1).nonzero().tolist():
            block = t // g.q_block
            visited = g.pages[r, 0, block, : g.num_pages[r, 0, block]].tolist()
            assert len(set(visited)) == len(visited)  # a page listed twice counts twice
            assert set(page[mask[r, t]].tolist()) <= set(visited)
        return g

    monkeypatch.setattr(engine, "build_flex_group", checked_build)
    for n in (5, 70, 33, 16, 130, 1):
        engine.add_request(list(range(n)), 20)
    while engine.has_work():
        engine.step()
    assert kinds == {True, False}


def run_varlen_engine(model, page_size, spy_on, spy, monkeypatch):
    """Generate with prompts that end just before, on and after a page boundary."""
    monkeypatch.setattr(model_module, spy_on, spy)
    engine = Engine(model, varlen=True, page_size=page_size, num_pages=24, token_budget=100)
    rng = random.Random(2)
    for n in (5, page_size - 1, page_size, page_size + 1, 450, 1):
        engine.add_request([rng.randrange(199) for _ in range(n)], 20)
    while engine.has_work():
        engine.step()


def test_varlen_arguments(models, monkeypatch):
    """The CPU version ignores some arguments that the real kernel relies on."""
    decodes = set()

    def spy(q, k, v, cu_seq_q, cu_seq_k, max_q, max_k, **kwargs):
        lengths, table = kwargs["seqused_k"], kwargs["block_table"]
        for x in (cu_seq_q, cu_seq_k, lengths, table):
            assert x.dtype == torch.int32
        assert cu_seq_q[-1] == len(q) and cu_seq_q.diff().max() == max_q
        assert cu_seq_k.diff().equal(lengths) and lengths.max() == max_k
        assert table.shape == (len(lengths), -(-max_k // k.shape[1]))
        assert k.is_contiguous() and v.is_contiguous()  # the pool itself, not a copy
        decodes.add(max_q == 1)
        return slow_varlen_attn(q, k, v, cu_seq_q, cu_seq_k, max_q, max_k, **kwargs)

    run_varlen_engine(models[1], 256, "slow_varlen_attn", spy, monkeypatch)
    assert decodes == {True, False}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_varlen_kernel_matches_slow_version(models, monkeypatch):
    """The kernel has no float32, where tokens could be compared. So compare each call."""
    decodes = set()

    def spy(q, k, v, *args, **kwargs):
        out = varlen_attn(q, k, v, *args, **kwargs)
        expected = slow_varlen_attn(q.double(), k.double(), v.double(), *args, **kwargs)
        error = (out.double() - expected).abs().max() / expected.abs().max()
        assert error < 0.02  # bfloat16 rounds to about 0.4%
        decodes.add(args[2] == 1)
        return out

    model = copy.deepcopy(models[1]).to("cuda", torch.bfloat16)
    run_varlen_engine(model, 256, "varlen_attn", spy, monkeypatch)
    assert decodes == {True, False}


def test_stop_token(models):
    reference, model = models
    prompt = [5, 6, 7]
    expected = expected_output(reference, tuple(prompt), 20)
    stop = expected[-1]
    engine = Engine(model, stop_ids=[stop])
    engine.add_request(prompt, 20)
    output = []
    while engine.has_work():
        output += [token for _, token, _ in engine.step()]
    assert output == expected[: expected.index(stop) + 1]


def test_rejects_request_that_can_never_fit(models):
    engine = Engine(models[1], num_pages=2, page_size=4)
    with pytest.raises(ValueError):
        engine.add_request([1] * 5, 4)
