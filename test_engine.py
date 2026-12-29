"""Check the engine against Hugging Face's Qwen3 on a tiny random model (CPU is fine).

    pip install pytest transformers
    pytest test_engine.py
"""

import copy
import functools
import random
import shutil

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine import Engine
from graphs import round_up
from model import COMPILED, Qwen3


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
    "compiled": dict(compiled=True),
    "everything": dict(compiled=True, overlap=True, graphs=True, token_budget=40, max_running=8),
}


needs_compiler = pytest.mark.skipif(
    not shutil.which("g++"), reason="on a CPU, torch.compile needs g++ and the Python headers"
)


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=needs_compiler) if "compiled" in s else n for n, s in SETTINGS.items()],
)
def test_matches_reference(models, name):
    check_against_reference(*models, name)


# Real CUDA graphs, kernels and memory. float32 is what every GPU kernel supports.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", SETTINGS)
def test_matches_reference_on_gpu(models, name):
    reference, model = models
    torch._dynamo.reset()  # PyTorch limits how often one function is compiled, CPU included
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


@needs_compiler
def test_layers_share_compiled_code(models):
    """Compiling is slow, so it must not happen again for every layer or shape."""
    model = models[1]
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    for graphs in (False, True):
        engine = Engine(model, compiled=True, graphs=graphs)
        for batch in [(3,), (40,), (1,), (30, 5), (20, 50, 7, 9), (1, 2, 60, 18, 33, 70)]:
            for n in batch:
                engine.add_request(list(range(n)), 25)
            while engine.has_work():
                engine.step()
    # before and after: for 1 token and for more.
    # attend: for 1 request with 1 token, 1 with more, and more with 1. Each for 1 page and for more.
    count = counters["stats"]["unique_graphs"]
    assert count <= 2 + 2 + 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@torch.inference_mode()
def test_compiled_write_copies_nothing_on_gpu(models):
    """torch.compile may turn an in-place write into a copy of the whole cache."""
    torch._dynamo.reset()
    model = copy.deepcopy(models[1]).to("cuda", torch.float32)
    x, rope = torch.ones(4, 48, device="cuda"), torch.ones(4, 1, 8, device="cuda")
    page = torch.arange(4, device="cuda")

    def extra_memory(num_pages):
        k_pool, v_pool = torch.zeros(2, num_pages, 16, 2, 16, device="cuda")
        for _ in range(3):  # compile first, measure the last call
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            COMPILED[0](model.layers[0], x, rope, rope, page, page, k_pool, v_pool)
        assert k_pool[page, page].any() and v_pool[page, page].any()
        return torch.cuda.max_memory_allocated() - before

    # Some memory is always needed (about 9 MB), but it must not grow with the cache.
    assert extra_memory(20000) == extra_memory(100)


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
