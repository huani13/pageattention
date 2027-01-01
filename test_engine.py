"""Check the engine against Hugging Face's Qwen3 on a tiny random model (CPU is fine).

    pip install pytest transformers
    pytest test_engine.py
"""

import copy
import functools
import random
import shutil
from collections import Counter

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from attention import ALGORITHMS, slow_paged_attention
from engine import Engine
from graphs import prefill_shape, round_up
from model import COMPILED, Config, PagedKVCache, Qwen3, Span
from pages import PagePool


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
    "everything": dict(
        compiled=True, overlap=True, graphs=True, prefix_caching=True, page_size=4, token_budget=40, max_running=8
    ),
    "caching": dict(prefix_caching=True, page_size=4),
    "caching_preemption": dict(prefix_caching=True, page_size=4, num_pages=30, token_budget=16, max_running=8),
    "caching_overlap_graphs_preemption": dict(
        prefix_caching=True, overlap=True, graphs=True, page_size=4, num_pages=30, token_budget=16, max_running=8
    ),
}
# On a CPU this runs slow_paged_attention, so it tests the page lists and not the kernel.
FLASHINFER_SETTINGS = {
    f"flashinfer_{name}": dict(SETTINGS[name], attention="flashinfer")
    for name in ("default", "small_chunks", "graphs", "overlap_graphs_preemption")
}
FLASHINFER_SETTINGS |= {
    f"flashinfer_prefill_graphs_{name}": dict(SETTINGS[name], attention="flashinfer", prefill_graphs=True)
    for name in ("graphs", "overlap_graphs_preemption", "caching_overlap_graphs_preemption")
}


needs_compiler = pytest.mark.skipif(
    not shutil.which("g++"), reason="on a CPU, torch.compile needs g++ and the Python headers"
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=needs_compiler) if "compiled" in s else n
        for n, s in (SETTINGS | FLASHINFER_SETTINGS).items()
    ],
)
def test_matches_reference(models, name):
    check_against_reference(*models, name)


# Real CUDA graphs, kernels and memory. In float32, which FlashInfer doesn't have: it has its
# own tests below.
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
    # Prompts that start like the ones before them.
    system = [rng.randrange(199) for _ in range(21)]
    jobs += [(system[: rng.randint(9, 21)] + [rng.randrange(199)] * rng.randint(0, 6), 12) for _ in range(8)]
    engine = Engine(model, **(SETTINGS | FLASHINFER_SETTINGS)[name])

    outputs, pending = {}, list(jobs)
    while pending or engine.has_work():
        # Requests arrive while others are already running.
        for prompt, max_tokens in pending[:2]:
            outputs[engine.add_request(prompt, max_tokens)] = []
        pending = pending[2:]
        for req_id, token, _ in engine.step():
            outputs[req_id].append(token)

        used = Counter(page for req in engine.running for page in req.pages)
        assert sorted([*used, *engine.pool.free]) == list(range(engine.num_pages))
        assert all(engine.pool.users[page] == used[page] for page in range(engine.num_pages))
        assert engine.pool.caching or not used or max(used.values()) == 1

    for (prompt, max_tokens), output in zip(jobs, outputs.values()):
        assert output == expected_output(reference, tuple(prompt), max_tokens)
    if "preemption" in name:
        assert engine.num_preemptions > 0
    if engine.graphs:
        assert len(engine.graphs.graphs) > 1  # several shapes, recorded and replayed
        assert any(N for _, N, _ in engine.graphs.graphs) == ("prefill_graphs" in name)
    assert (engine.num_cached_tokens > 0) == engine.pool.caching


def random_spans(rng, page_size, num_pages, new):
    """One request per entry of new, with that many new tokens and random pages of its own."""
    free = rng.sample(range(num_pages), num_pages)
    spans = []
    for n in new:
        length = n + rng.randrange(5 * page_size)
        spans.append(Span(n, length, [free.pop() for _ in range(-(-length // page_size))]))
    return spans


@torch.inference_mode()
def check_attention(name, device, dtype, tolerance):
    """Compare an algorithm with slow_paged_attention, also when a graph is replayed."""
    cfg = Config(199, 48, 96, 1, 4, 2, 64, 1e-6, 1e6, 512, True)
    cache = PagedKVCache(cfg, 100, 16, device, dtype)
    k_pool, v_pool = cache.k[0].normal_(), cache.v[0].normal_()
    algorithm = ALGORITHMS[name](cfg, cache)
    rng = random.Random(3)

    def check(out, q, spans):
        slow = ALGORITHMS["flashinfer"](cfg, PagedKVCache(cfg, 1, 16, "cpu", dtype)).plan(spans)
        expected = slow_paged_attention(q.double(), k_pool.double(), v_pool.double(), *slow.lists)
        error = (out.double() - expected).abs().max() / expected.abs().max()
        assert error < tolerance

    for new in [(1,), (1, 1, 1), (40,), (1, 1, 7, 33), (16, 17)]:
        spans = random_spans(rng, 16, 100, new)
        q = torch.randn(sum(new), 4, 64, device=device, dtype=dtype)
        plan = algorithm.plan(spans)
        plan.start()
        check(plan.attend(q, k_pool, v_pool), q, spans)

    # Record a plan with one batch, then load others into it.
    for B in (1, 3, 8):
        q = torch.empty(B, 4, 64, device=device, dtype=dtype)
        plan = algorithm.graph_plan(B, 0, algorithm.graph_key([Span(1, 1, [0] * 5)]))

        def run():
            plan.start()
            return plan.attend(q, k_pool, v_pool)

        plan.load([Span(1, 1, [0])] * B)
        if device == "cuda":
            for _ in range(2):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
        for _ in range(5):
            spans = random_spans(rng, 16, 100, [1] * B)
            q.normal_()
            plan.load(spans)
            if device == "cuda":
                graph.replay()
            else:
                out = run()
            check(out, q, spans)

    if not algorithm.graphs_prefill:
        return
    # One graph for up to 8 requests with up to 64 new tokens, in any mix.
    q = torch.empty(64, 4, 64, device=device, dtype=dtype)
    plan = algorithm.graph_plan(8, 64, None)
    empty = Span(0, 0, [])
    plan.load([Span(64, 64, [0] * 4)] + [empty] * 7)
    if device == "cuda":
        for _ in range(2):
            plan.attend(q, k_pool, v_pool)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = plan.attend(q, k_pool, v_pool)
    for new in [(1, 1, 7, 33), (64,), (2,), (1,) * 7 + (57,), (16, 17), (30, 1, 5)]:
        spans = random_spans(rng, 16, 100, new)
        q.normal_()
        plan.load(spans + [empty] * (8 - len(new)))
        if device == "cuda":
            graph.replay()
        else:
            out = plan.attend(q, k_pool, v_pool)
        check(out[: sum(new)], q[: sum(new)], spans)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_attention(name):
    check_attention(name, "cpu", torch.float64, 1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", ALGORITHMS)
def test_attention_on_gpu(name):
    check_attention(name, "cuda", torch.bfloat16, 0.02)  # bfloat16 rounds to about 0.4%


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", ALGORITHMS)
@torch.inference_mode()
def test_load_does_not_wait_on_gpu(name):
    """Waiting would undo the overlap, silently."""
    cfg = Config(199, 48, 96, 1, 4, 2, 64, 1e-6, 1e6, 512, True)
    algorithm = ALGORITHMS[name](cfg, PagedKVCache(cfg, 100, 16, "cuda", torch.bfloat16))
    spans = [Span(1, 20, [i, i + 1]) for i in range(8)]
    plan = algorithm.graph_plan(8, 0, algorithm.graph_key(spans))
    plan.load(spans)  # the first one may set things up
    torch.cuda.synchronize()
    x = torch.ones(8192, 8192, device="cuda")
    for _ in range(20):
        x = x @ x * 1e-4  # keeps the GPU busy for a while
    busy = torch.cuda.Event()
    busy.record()
    plan.load(spans)
    assert not busy.query()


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
    # before and after, each for 1 token and for more
    assert counters["stats"]["unique_graphs"] == 4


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


def test_prefill_shape():
    for requests in range(1, 257):
        for tokens in (requests + 1, requests + 63, 512):
            B, N = prefill_shape(requests, tokens)
            assert B >= requests and N >= tokens and N >= B
    shapes = {prefill_shape(r, t) for r in range(1, 257) for t in range(r + 1, 513)}
    assert len(shapes) <= 32


def test_page_pool():
    pool = PagePool(4, 2, caching=True)
    a, b, c = (pool.allocate() for _ in range(3))
    name = pool.share(b, pool.share(a, pool.ROOT, [1, 2]), [3, 4])
    assert pool.match([1, 2, 3, 4, 5]) == ([a, b], name)
    assert pool.match([1, 2, 3, 4])[0] == [a]  # one token has to be left
    assert pool.match([3, 4, 5])[0] == []  # the same tokens after other ones
    pool.take([a])
    pool.release([a, b, c])
    assert a not in pool.free and pool.match([1, 2, 3, 4, 5])[0] == [a, b]
    # Pages without cached content go first, then the end of a prefix.
    assert pool.allocate() == c
    pool.allocate(), pool.release([a])
    assert pool.allocate() == b and pool.match([1, 2, 3, 4, 5])[0] == [a]


@pytest.mark.parametrize("overlap", [False, True])
def test_later_requests_reuse_pages(models, overlap):
    """Of requests that run in the same step, and of answers in earlier requests."""
    reference, model = models
    engine = Engine(model, page_size=4, prefix_caching=True, overlap=overlap)

    def ask(prompts, max_tokens):
        outputs = {engine.add_request(p, max_tokens): [] for p in prompts}
        while engine.has_work():
            for req_id, token, _ in engine.step():
                outputs[req_id].append(token)
        for prompt, output in zip(prompts, outputs.values()):
            assert output == expected_output(reference, tuple(prompt), max_tokens)
        return list(outputs.values())

    system = list(range(20))
    [answer, _] = ask([system + [50], system + [60]], 9)
    assert engine.num_cached_tokens == 20
    # 21 + 9 tokens, of which the last was never an input: 7 full pages
    ask([system + [50] + answer + [70, 71]], 3)
    assert engine.num_cached_tokens == 20 + 28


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
    assert len(engine.pool.free) == engine.num_pages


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
            stop_ids=stop_ids, graphs=seed % 2 == 0, overlap=True, prefix_caching=seed % 3 == 0,
        )  # fmt: skip
        outputs = {engine.add_request(p, 14): [] for p in prompts}
        while engine.has_work():
            for req_id, token, _ in engine.step():
                outputs[req_id].append(token)
            if engine.in_flight:
                launched_too_far += any(req.finished for req, _, _ in engine.in_flight.new_tokens)
        assert sorted(engine.pool.free) == list(range(engine.num_pages))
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
