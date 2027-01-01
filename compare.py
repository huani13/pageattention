"""Our engine, with gather and with FlashInfer, against vLLM.

    python compare.py                                  needs a GPU, vllm and flashinfer
    python compare.py --engines gather vllm --tests fixed
    python compare.py --tests arrivals --rates 2 8     requests per second
    python compare.py --tests sharegpt                 real conversations instead of random tokens
    python compare.py --tests prefix long-prefill long-decode
    python compare.py --engines flashinfer:cache=0,prefill_graphs=0 previous
                                                       without two features, and the code in old/
    python compare.py --engines flashinfer:budget=1024,running=128,kv=131072
                                                       other limits than the usual ones
    python compare.py --limits budget=512,running=64,kv=65536,cache=0
                                                       for all engines: those of experiments 6 to 13
    python compare.py --rounds 3 --repeats 3           how much do the numbers move?
    python compare.py --tests text                     do all engines write normal text?
    python compare.py --tiny --engines gather          small random model, to check that the script runs

All engines go through the same loop: add requests as token ids, call step(), and note
when each token arrives. There is no HTTP server. Each engine gets a process of its own,
so that none finds the GPU memory taken.
"""

import argparse
import gc
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PAGE_SIZE = 64
# budget: tokens per step. running: requests at once. kv: tokens in the KV cache.
# cache: prefix caching. prefill_graphs: only in our engine.
LIMITS = dict(budget=2048, running=256, kv=150016, cache=1, prefill_graphs=1)


def parse_limits(text):
    limits = {k: int(v) for k, v in (c.split("=") for c in text.split(",") if c)}
    assert limits.keys() <= LIMITS.keys(), text
    return limits


def make_engine(spec, args):
    """spec: a name from ENGINES, optionally with other limits: name:budget=2048,running=128"""
    name, _, changes = spec.partition(":")
    limits = LIMITS | parse_limits(args.limits) | parse_limits(changes)
    return ENGINES[name](args, limits)


# The same limits as ours.
def matched(limits):
    return dict(
        block_size=PAGE_SIZE,
        num_gpu_blocks_override=limits["kv"] // PAGE_SIZE + 1,  # vLLM keeps one for itself
        max_num_batched_tokens=limits["budget"],
        max_num_seqs=limits["running"],
        enable_prefix_caching=bool(limits["cache"]),
    )


# On an A10 vLLM uses FlashAttention's kernel, unless told otherwise.
ENGINES = {
    "gather": lambda args, limits: Ours("gather", args, limits),
    "flashinfer": lambda args, limits: Ours("flashinfer", args, limits),
    # Before the merged projections, prefill graphs and prefix caching. First:
    # mkdir old && git archive 41afbbf | tar -x -C old
    "previous": lambda args, limits: Ours("flashinfer", args, limits, folder="old"),
    "vllm": lambda args, limits: VLLM(args, in_process=True, **matched(limits)),
    "vllm-flashinfer": lambda args, limits: VLLM(
        args, in_process=True, attention_backend="FLASHINFER", **matched(limits)
    ),
    "vllm-default": lambda args, limits: VLLM(args, in_process=False),
}
TESTS = ["text", "fixed", "all-at-once", "sharegpt", "arrivals", "prefix", "long-prefill", "long-decode"]
FIXED = {
    "1 x 128": [128],
    "1 x 1024": [1024],
    "16 x 1024": [1024] * 16,
    "64 x 512": [512] * 64,
}


def model_path(name):
    from huggingface_hub import snapshot_download

    return snapshot_download(name)


class Ours:
    def __init__(self, attention, args, limits, folder=None):
        import torch

        if folder:
            sys.path.insert(0, str(Path(__file__).with_name(folder)))
            features = {}
        else:
            features = dict(
                prefix_caching=bool(limits["cache"]),
                prefill_graphs=bool(limits["prefill_graphs"]) and attention == "flashinfer",
            )

        from engine import Engine
        from model import Config, Qwen3

        if args.tiny:
            torch.manual_seed(0)  # every engine has to get the same model
            model = Qwen3(Config(150000, 48, 96, 2, 4, 2, 64, 1e-6, 1e6, 40960, True)).eval()
        else:
            model = Qwen3.load(model_path(args.model))
        on_gpu = torch.cuda.is_available()
        self.engine = Engine(
            model,
            num_pages=limits["kv"] // PAGE_SIZE,
            page_size=PAGE_SIZE,
            token_budget=limits["budget"],
            max_running=limits["running"],
            attention=attention,
            graphs=True,
            overlap=True,
            compiled=on_gpu,
            **features,
        )

    def add(self, prompt, max_tokens):
        return self.engine.add_request(prompt, max_tokens)

    def busy(self):
        return self.engine.has_work()

    def step(self):
        """Returns [(request id, its new tokens), ...]."""
        return [(req_id, [token]) for req_id, token, _ in self.engine.step()]

    def stats(self):
        """Running totals. A graph recorded, or a preemption, while timing shows up as a slow step."""
        return {
            "graphs": len(self.engine.graphs.graphs),
            "preemptions": self.engine.num_preemptions,
            "cached tokens": getattr(self.engine, "num_cached_tokens", 0),
        }


class VLLM:
    def __init__(self, args, in_process, **options):
        # By default, vLLM schedules in a second process.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = str(int(not in_process))
        from vllm import LLM

        self.engine = LLM(model_path(args.model), dtype="bfloat16", **options).llm_engine
        config = self.engine.vllm_config
        print(
            f"block size {config.cache_config.block_size}, blocks {config.cache_config.num_gpu_blocks},"
            f" prefix caching {config.cache_config.enable_prefix_caching},"
            f" token budget {config.scheduler_config.max_num_batched_tokens},"
            f" max running {config.scheduler_config.max_num_seqs},"
            f" async scheduling {config.scheduler_config.async_scheduling},"
            f" attention {config.attention_config.backend or 'auto'}, in process {in_process}",
            flush=True,
        )
        self.next_id = 0
        self.num_cached_tokens = 0

    def add(self, prompt, max_tokens):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,  # we have no detokenizer either
            output_kind=RequestOutputKind.DELTA,  # only the new tokens
        )
        self.next_id += 1
        self.engine.add_request(str(self.next_id), {"prompt_token_ids": prompt}, params)
        return self.next_id

    def busy(self):
        return self.engine.has_unfinished_requests()

    def step(self):
        outputs = self.engine.step()
        self.num_cached_tokens += sum(out.num_cached_tokens or 0 for out in outputs if out.finished)
        return [(int(out.request_id), list(out.outputs[0].token_ids)) for out in outputs]

    def stats(self):
        return {"cached tokens": self.num_cached_tokens}


# ----------------------------------------------------------------------- tests


@dataclass
class Workload:
    jobs: list  # [(arrival time, prompt, output length), ...], by arrival time
    # Called with the number of a finished job, its prompt and its output. Returns the prompt
    # and output length of a job that starts right then, or None.
    follow_up: Callable | None = None


def run(engine, workload):
    """Returns the jobs that ran, and one [(time, token), ...] for each of them.

    Times are in seconds from the start.
    """
    pending = deque(workload.jobs)
    jobs, outputs = [], {}
    number = {}  # request id -> place in jobs

    def add(at, prompt, max_tokens):
        req_id = engine.add(prompt, max_tokens)
        number[req_id] = len(jobs)
        jobs.append((at, prompt, max_tokens))
        outputs[req_id] = []

    start = time.perf_counter()
    while pending or engine.busy():
        now = time.perf_counter() - start
        while pending and pending[0][0] <= now:
            add(*pending.popleft())
        if not engine.busy():
            time.sleep(max(0, pending[0][0] - now))
            continue
        events = engine.step()
        now = time.perf_counter() - start
        for req_id, tokens in events:
            outputs[req_id] += [(now, token) for token in tokens]
            _, prompt, max_tokens = jobs[number[req_id]]
            if workload.follow_up and len(outputs[req_id]) == max_tokens:
                answer = [token for _, token in outputs[req_id]]
                if follow_up := workload.follow_up(number[req_id], prompt, answer):
                    add(now, *follow_up)
    for (_, _, max_tokens), output in zip(jobs, outputs.values(), strict=True):
        assert len(output) == max_tokens
    return jobs, list(outputs.values())


def percentile(values, p):
    return sorted(values)[min(int(len(values) * p / 100), len(values) - 1)]


def summarize(jobs, outputs):
    first = [output[0][0] - at for (at, _, _), output in zip(jobs, outputs)]
    # Time per token of each request, after its first
    per_token = [(out[-1][0] - out[0][0]) / (len(out) - 1) for out in outputs]
    end = max(out[-1][0] for out in outputs)

    # Decode steps: from when all requests have their first token until one finishes.
    begin, stop = max(out[0][0] for out in outputs), min(out[-1][0] for out in outputs)
    times = sorted({at for out in outputs for at, _ in out if begin <= at <= stop})
    steps = [b - a for a, b in zip(times, times[1:])]
    tenth = max(len(steps) // 10, 1)
    # Between two tokens of a request. A long prefill of another one shows up here.
    gaps = [b - a for out in outputs for (a, _), (b, _) in zip(out, out[1:])]
    return {
        "tokens/s": sum(map(len, outputs)) / end,
        "prompt tokens/s": sum(len(prompt) for _, prompt, _ in jobs) / max(out[0][0] for out in outputs),
        "first p50": percentile(first, 50) * 1e3,
        "first p99": percentile(first, 99) * 1e3,
        "per token p50": percentile(per_token, 50) * 1e3,
        "per token p99": percentile(per_token, 99) * 1e3,
        "step p50": percentile(steps, 50) * 1e3 if steps else None,
        "step p99": percentile(steps, 99) * 1e3 if steps else None,
        "steps, first 10%": statistics.median(steps[:tenth]) * 1e3 if steps else None,
        "steps, last 10%": statistics.median(steps[-tenth:]) * 1e3 if steps else None,
        "gap p99": percentile(gaps, 99) * 1e3,
        "gap max": max(gaps) * 1e3,
        "start": [out[0][1] for out in outputs],
    }


def make_tests(args, seed):
    """{test name: Workload}. The seed changes the prompts, but not their lengths or arrival times.

    If two runs had the same prompts, vLLM's prefix cache would skip the prefill.
    """
    tests = {}
    rng, ids = random.Random(0), random.Random(seed)
    scale = 16 if args.tiny else 1

    def tokens(n):
        # The ids leave out Qwen's special tokens at the end.
        return [ids.randrange(150000) for _ in range(n // scale)]

    def job(at, prompt_length, output_length):
        return at, tokens(prompt_length), output_length // scale

    def mixed(at):
        return job(at, rng.randint(32, 1024), rng.randint(32, 256))

    if "fixed" in args.tests:
        for name, lengths in FIXED.items():
            tests[name] = Workload([job(0, n, 128) for n in lengths])
    if "all-at-once" in args.tests:
        tests["all at once"] = Workload([mixed(0) for _ in range(200 // scale)])
    if "prefix" in args.tests:
        # A long system prompt that all requests start with.
        system = tokens(2048)
        lengths = [(rng.randint(32, 256), rng.randint(32, 128)) for _ in range(200 // scale)]
        tests["shared prompt"] = Workload([(0, system + tokens(n), m // scale) for n, m in lengths])
        tests["chats"] = chats(rng, tokens, scale)
    if "long-prefill" in args.tests:
        for n in (4096, 8192, 16384, 32768):
            tests[f"1 x {n}"] = Workload([job(0, n, 32)])
        tests["8 x 8192"] = Workload([job(0, 8192, 32) for _ in range(8)])
        # What do requests that are decoding notice of a long prompt? See the gaps.
        decoding = [job(0, 128, 512) for _ in range(16)]
        tests["1 x 32768 while 16 decode"] = Workload([*decoding, job(0.5, 32768, 32)])
    if "long-decode" in args.tests:
        for count, n in ((1, 8192), (16, 4096), (64, 2048)):
            tests[f"{count} x 128, {n} out"] = Workload([job(0, 128, n) for _ in range(count)])
    if "sharegpt" in args.tests:
        # Here the seed picks other conversations, so the lengths do change.
        real = json.loads(Path(args.sharegpt).read_text())
        random.Random(seed).shuffle(real)
        tests["sharegpt"] = Workload([(0, prompt, n) for prompt, n in real[:300]])
    if "arrivals" in args.tests:
        for rate in args.rates:
            jobs, at = [], 0
            while (at := at + rng.expovariate(rate)) < args.seconds:
                jobs.append(mixed(at))
            tests[f"{rate:g} per second"] = Workload(jobs)
    return tests


def chats(rng, tokens, scale, count=32, turns=5):
    """Every message after the first contains the whole chat so far, with the engine's answers."""
    system = tokens(512)
    # Drawn in advance, because chats don't take turns in the same order in every engine.
    messages = [[(tokens(rng.randint(32, 256)), rng.randint(64, 256) // scale) for _ in range(turns)] for _ in range(count)]
    place = [(chat, 0) for chat in range(count)]  # job number -> (chat, turn)

    def follow_up(number, prompt, answer):
        chat, turn = place[number]
        if turn + 1 == turns:
            return None
        place.append((chat, turn + 1))
        message, max_tokens = messages[chat][turn + 1]
        return prompt + answer + message, max_tokens

    return Workload([(0, system + messages[chat][0][0], messages[chat][0][1]) for chat in range(count)], follow_up)


def prepare_sharegpt(args, path):
    """Save [(prompt, output length), ...], from people's real conversations with a chatbot."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from prompts import chat

    raw = hf_hub_download(
        "anon8231489123/ShareGPT_Vicuna_unfiltered",
        "ShareGPT_V3_unfiltered_cleaned_split.json",
        repo_type="dataset",
    )
    talks = [talk["conversations"][:2] for talk in json.loads(Path(raw).read_text())]
    talks = [t for t in talks if len(t) == 2 and t[0]["from"] == "human"]
    random.Random(0).shuffle(talks)
    tokenizer = Tokenizer.from_file(str(Path(model_path(args.model)) / "tokenizer.json"))
    chats = []
    for question, answer in talks[:12000]:
        prompt = tokenizer.encode(chat(question["value"])).ids
        n = len(tokenizer.encode(answer["value"]).ids)
        # The same limits as in vLLM's own benchmark.
        if len(prompt) >= 4 and n >= 4 and len(prompt) <= 1024 and len(prompt) + n <= 2048:
            chats.append((prompt, n))
    path.write_text(json.dumps(chats))
    lengths = [sorted(len(p) for p, _ in chats), sorted(n for _, n in chats)]
    print(f"{len(chats)} conversations, median prompt {lengths[0][len(chats) // 2]}, output {lengths[1][len(chats) // 2]}")


def write_text(engine, args):
    """Answer a few normal prompts. Returns one list of tokens per prompt."""
    from tokenizers import Tokenizer

    from prompts import PROMPTS, chat

    tokenizer = Tokenizer.from_file(str(Path(model_path(args.model)) / "tokenizer.json"))
    ends = {tokenizer.token_to_id(token) for token in ("<|im_end|>", "<|endoftext|>")}
    outputs = {engine.add(tokenizer.encode(chat(prompt)).ids, 128): [] for prompt in PROMPTS}
    while engine.busy():
        for req_id, tokens in engine.step():
            outputs[req_id] += tokens
    texts = []
    for prompt, tokens in zip(PROMPTS, outputs.values()):
        # The engines ignore stop tokens here, so cut the rest off.
        end = next((i for i, token in enumerate(tokens) if token in ends), len(tokens))
        texts.append(tokens[:end])
        print(f"\n> {prompt}\n{tokenizer.decode(tokens[:end])}", flush=True)
    return texts


def report_text(results):
    """Greedy, so ideally all are equal. But rounding can swap two almost equally likely tokens."""
    print("\nTokens that are the same as in the first engine, before the first difference:")
    for r in results:
        cells = []
        for tokens, expected in zip(r["text"], results[0]["text"]):
            pairs = enumerate(zip(tokens, expected))
            same = next((i for i, (a, b) in pairs if a != b), min(len(tokens), len(expected)))
            cells.append(f"{same} of {len(expected)}")
        print(f"{r['engine']:<17}" + "".join(f"{x:>15}" for x in cells))


def worker(args):
    engine = make_engine(args.worker, args)
    if "text" in args.tests:
        print(f"\n======== {args.worker} ========")
        text = write_text(engine, args)
        with open(args.results, "a") as file:
            print(json.dumps({"engine": args.worker, "text": text}), file=file)
    with open(args.results, "a") as file:
        warm = False
        first = 1000 * args.round  # no seed is used twice in a round, or in two rounds
        for test, workload in make_tests(args, first).items():
            if test in args.skip:
                continue
            # Our engine compiles and records graphs when it first needs them.
            if "per second" not in test:
                run(engine, workload)
            elif not warm:
                run(engine, make_tests(argparse.Namespace(**vars(args) | {"tests": ["all-at-once"]}), first)["all at once"])
                # Requests that finish one after the other, to go through all batch sizes.
                run(engine, Workload([(0, [i] * 32, 40 + 3 * i) for i in range(LIMITS["running"])]))
                warm = True
            for repeat in range(1, args.repeats + 1):
                workload = make_tests(args, first + repeat)[test]
                gc.collect()
                gc.freeze()  # vLLM does this too. Pauses would show up in the p99
                before = engine.stats()
                jobs, outputs = run(engine, workload)
                result = summarize(jobs, outputs) | {k: v - before[k] for k, v in engine.stats().items()}
                print(json.dumps({"engine": args.worker, "test": test, **result}), file=file, flush=True)
            print(f"{args.worker}: {test} done", flush=True)


def report(results):
    columns = ["tokens/s", "first p50", "first p99", "per token p50", "per token p99", "step p50", "step p99"]
    columns += ["steps, first 10%", "steps, last 10%", "gap p99", "gap max", "prompt tokens/s"]
    columns += ["cached tokens", "graphs", "preemptions", "same start"]
    print("\nTimes in ms. graphs and preemptions: how many happened while timing, ours only.")
    print("gap: time between two tokens of a request.")
    print("same start: requests whose first token is the same as in the first engine listed.")
    print("With several runs: the median, and below it the lowest and highest.")
    for test in dict.fromkeys(r["test"] for r in results):
        rows = {}
        for r in results:
            if r["test"] == test:
                rows.setdefault(r["engine"], []).append(r)
        width = max(map(len, rows)) + 2
        print(f"\n{test}\n{'':<{width}}" + "".join(f"{c:>18}" for c in columns))
        for name, runs in rows.items():
            for r, expected in zip(runs, next(iter(rows.values()))):
                same = [a == b for a, b in zip(r["start"], expected["start"])]
                r["same start"] = sum(same) / len(same)
            cells, ranges = [], []
            for c in columns:
                values = sorted(r[c] for r in runs if r.get(c) is not None)
                cells.append(f"{statistics.median(values):.2f}" if values else "-")
                ranges.append(f"{values[0]:.2f}-{values[-1]:.2f}" if values else "")
            print(f"{name:<{width}}" + "".join(f"{x:>18}" for x in cells))
            if len(runs) > 1:
                print(f"{f'  {len(runs)} runs':<{width}}" + "".join(f"{x:>18}" for x in ranges))


def run_and_watch_memory(command):
    """Run a worker. Returns (its exit code, the most GPU memory in use meanwhile, in GiB).

    Asks the driver, which sees all processes and everything they reserve. And from here, so
    that it takes no time from the engine.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:  # no GPU
        return subprocess.run(command).returncode, None
    process, peak = subprocess.Popen(command), 0
    while process.poll() is None:
        peak = max(peak, pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
        time.sleep(0.2)
    return process.returncode, peak / 2**30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", default=list(ENGINES))
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=["fixed", "all-at-once"])
    parser.add_argument("--limits", default="", help="for all engines, such as budget=512,cache=0")
    parser.add_argument("--skip", nargs="+", default=[], help="workloads by name, such as those that don't fit in the cache")
    parser.add_argument("--rates", nargs="+", type=float, default=[2, 8, 16])
    parser.add_argument("--seconds", type=float, default=60, help="how long requests keep arriving")
    parser.add_argument("--rounds", type=int, default=1, help="how often to start every engine")
    parser.add_argument("--repeats", type=int, default=1, help="how often to time each test in a round")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--sharegpt", help=argparse.SUPPRESS)
    parser.add_argument("--results", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)

    folder = Path(tempfile.mkdtemp())
    results, sharegpt = folder / "results.jsonl", folder / "sharegpt.json"
    results.touch()
    if "sharegpt" in args.tests:
        prepare_sharegpt(args, sharegpt)
    failed, peaks = [], {}
    # All engines once, then all again: if the machine slows down, it doesn't hit just one.
    for round in range(1, args.rounds + 1):
        for name in args.engines:
            command = [sys.executable, "-u", __file__, *sys.argv[1:], "--worker", name, "--round", str(round)]
            code, peak = run_and_watch_memory([*command, "--results", str(results), "--sharegpt", str(sharegpt)])
            peaks[name] = max(peak or 0, peaks.get(name, 0))
            if code:
                failed.append(name)  # the others are still worth having
    results = [json.loads(line) for line in results.read_text().splitlines()]
    if texts := [r for r in results if "text" in r]:
        report_text(texts)
    if timings := [r for r in results if "test" in r]:
        report(timings)
    if any(peaks.values()):
        print("\nPeak GPU memory in GiB, warm-up included:")
        for name, peak in peaks.items():
            print(f"{peak:>6.2f}  {name}")
    if failed:
        sys.exit(f"\nfailed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
