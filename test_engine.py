"""Check the engine against Hugging Face's Qwen3 on a tiny random model (CPU is fine).

    pip install pytest transformers
    pytest test_engine.py
"""

import copy
import functools
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine import Engine
from graphs import round_up
from model import Qwen3


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.manual_seed(0)
    reference = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=199,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=6,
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
    "graphs": dict(graphs=True),
    "graphs_preemption": dict(graphs=True, page_size=4, num_pages=30, token_budget=16, max_running=8),
    "overlap": dict(overlap=True),
    "overlap_preemption": dict(overlap=True, page_size=4, num_pages=30, token_budget=16, max_running=8),
    "overlap_graphs": dict(overlap=True, graphs=True, token_budget=8, max_running=4),
    "overlap_graphs_preemption": dict(
        overlap=True, graphs=True, page_size=4, num_pages=30, token_budget=16, max_running=8
    ),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_matches_reference(models, name):
    check_against_reference(*models, name)


# Real CUDA graphs, kernels and memory. float32 is what every GPU kernel supports.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", SETTINGS)
def test_matches_reference_on_gpu(models, name):
    reference, model = models
    check_against_reference(reference, copy.deepcopy(model).to("cuda", torch.float32), name)


def check_against_reference(reference, model, name):
    rng = random.Random(1)
    jobs = [
        ([rng.randrange(199) for _ in range(rng.choice([1, 2, 7, 16, 17, 33, 60]))], rng.randint(1, 30))
        for _ in range(14)
    ]
    engine = Engine(model, **SETTINGS[name])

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
    if "preemption" in name:
        assert engine.num_preemptions > 0
    if engine.graphs:
        assert len(engine.graphs.graphs) > 1  # several shapes, recorded and replayed


def test_round_up():
    sizes = [round_up(n) for n in range(1, 2000)]
    assert all(n <= size < n * 1.25 for n, size in enumerate(sizes, 1))
    assert sorted(set(sizes))[:14] == [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24]


@pytest.mark.parametrize("overlap", [False, True])
def test_stop_token(models, overlap):
    reference, model = models
    prompt = [5, 6, 7]
    expected = expected_output(reference, tuple(prompt), 20)
    stop = expected[-1]
    engine = Engine(model, stop_ids=[stop], overlap=overlap)
    engine.add_request(prompt, 20)
    output = []
    while engine.has_work():
        output += [token for _, token, _ in engine.step()]
    assert output == expected[: expected.index(stop) + 1]
    assert len(engine.free_pages) == engine.num_pages


def test_overlap_stops_and_preemptions(models, monkeypatch):
    """Stop tokens show up one step late, also for requests that were just preempted."""
    reference, model = models
    launched_too_far = finished_while_waiting = 0
    release = Engine.release

    def spy(engine, req):
        nonlocal finished_while_waiting
        finished_while_waiting += req in engine.waiting
        release(engine, req)

    monkeypatch.setattr(Engine, "release", spy)
    for seed in range(30):
        rng = random.Random(seed)
        prompts = [[rng.randrange(199) for _ in range(rng.randint(1, 12))] for _ in range(8)]
        stop_ids = set(range(seed, 199, 15))
        engine = Engine(
            model, page_size=2, num_pages=20, token_budget=16, max_running=8,
            stop_ids=stop_ids, graphs=seed % 2 == 0, overlap=True,
        )  # fmt: skip
        outputs = {engine.add_request(p, 14): [] for p in prompts}
        while engine.has_work():
            for req_id, token, _ in engine.step():
                outputs[req_id].append(token)
            if engine.in_flight:
                launched_too_far += any(req.finished for req, _, _ in engine.in_flight.new_tokens)
        assert sorted(engine.free_pages) == list(range(engine.num_pages))
        for prompt, output in zip(prompts, outputs.values()):
            expected = expected_output(reference, tuple(prompt), 14)
            end = next((i for i, t in enumerate(expected, 1) if t in stop_ids), 14)
            assert output == expected[:end]
    # Both rare cases really happened.
    assert launched_too_far > 0 and finished_while_waiting > 0


def test_rejects_request_that_can_never_fit(models):
    engine = Engine(models[1], num_pages=2, page_size=4)
    with pytest.raises(ValueError):
        engine.add_request([1] * 5, 4)
