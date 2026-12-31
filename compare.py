"""Our engine, with gather and with FlashInfer, against vLLM.

    python compare.py                                  needs a GPU, vllm and flashinfer
    python compare.py --engines gather vllm --tests fixed
    python compare.py --tests arrivals --rates 2 8     requests per second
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
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

PAGE_SIZE = 64
KV_TOKENS = 65536
TOKEN_BUDGET = 512
MAX_RUNNING = 64

# The same limits as ours. Our engine has no prefix caching.
MATCHED = dict(
    block_size=PAGE_SIZE,
    num_gpu_blocks_override=KV_TOKENS // PAGE_SIZE + 1,  # vLLM keeps one for itself
    max_num_batched_tokens=TOKEN_BUDGET,
    max_num_seqs=MAX_RUNNING,
    enable_prefix_caching=False,
)
# On an A10 vLLM uses FlashAttention's kernel, unless told otherwise.
ENGINES = {
    "gather": lambda tiny: Ours("gather", tiny),
    "flashinfer": lambda tiny: Ours("flashinfer", tiny),
    "vllm": lambda tiny: VLLM(in_process=True, **MATCHED),
    "vllm-flashinfer": lambda tiny: VLLM(in_process=True, attention_backend="FLASHINFER", **MATCHED),
    "vllm-default": lambda tiny: VLLM(in_process=False),
}
FIXED = {
    "1 x 128": [128],
    "1 x 1024": [1024],
    "16 x 1024": [1024] * 16,
    "64 x 512": [512] * 64,
}


def model_path():
    from huggingface_hub import snapshot_download

    return snapshot_download("Qwen/Qwen3-0.6B")


class Ours:
    def __init__(self, attention, tiny):
        import torch

        from engine import Engine
        from model import Config, Qwen3

        if tiny:
            torch.manual_seed(0)  # every engine has to get the same model
            model = Qwen3(Config(150000, 48, 96, 2, 4, 2, 64, 1e-6, 1e6, 40960, True)).eval()
        else:
            model = Qwen3.load(model_path())
        on_gpu = torch.cuda.is_available()
        self.engine = Engine(
            model,
            num_pages=KV_TOKENS // PAGE_SIZE,
            page_size=PAGE_SIZE,
            token_budget=TOKEN_BUDGET,
            max_running=MAX_RUNNING,
            attention=attention,
            graphs=True,
            overlap=True,
            compiled=on_gpu,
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
        return {"graphs": len(self.engine.graphs.graphs), "preemptions": self.engine.num_preemptions}


class VLLM:
    def __init__(self, in_process, **options):
        # By default, vLLM schedules in a second process.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = str(int(not in_process))
        from vllm import LLM

        self.engine = LLM(model_path(), dtype="bfloat16", **options).llm_engine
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
        return [(int(out.request_id), list(out.outputs[0].token_ids)) for out in self.engine.step()]

    def stats(self):
        return {}


# ----------------------------------------------------------------------- tests


def run(engine, jobs, seed):
    """jobs: [(arrival time, prompt length, output length), ...], by arrival time.

    Returns one [(time, token), ...] per job. Times are in seconds from the start.
    """
    # The seed changes the prompts. If the warm-up had the same ones, vLLM's prefix cache
    # would skip the prefill. The ids leave out Qwen's special tokens at the end.
    rng = random.Random(seed)
    pending = deque((at, [rng.randrange(150000) for _ in range(n)], out) for at, n, out in jobs)
    outputs = {}
    start = time.perf_counter()
    while pending or engine.busy():
        now = time.perf_counter() - start
        while pending and pending[0][0] <= now:
            _, prompt, max_tokens = pending.popleft()
            outputs[engine.add(prompt, max_tokens)] = []
        if not engine.busy():
            time.sleep(max(0, pending[0][0] - now))
            continue
        events = engine.step()
        now = time.perf_counter() - start
        for req_id, tokens in events:
            outputs[req_id] += [(now, token) for token in tokens]
    for (_, _, max_tokens), output in zip(jobs, outputs.values(), strict=True):
        assert len(output) == max_tokens
    return list(outputs.values())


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
    return {
        "tokens/s": sum(map(len, outputs)) / end,
        "first p50": percentile(first, 50) * 1e3,
        "first p99": percentile(first, 99) * 1e3,
        "per token p50": percentile(per_token, 50) * 1e3,
        "per token p99": percentile(per_token, 99) * 1e3,
        "step p50": percentile(steps, 50) * 1e3 if steps else None,
        "step p99": percentile(steps, 99) * 1e3 if steps else None,
        "start": [out[0][1] for out in outputs],
    }


def make_tests(args):
    """{test name: jobs}"""
    tests = {}
    rng = random.Random(0)
    scale = 16 if args.tiny else 1
    if "fixed" in args.tests:
        for name, lengths in FIXED.items():
            tests[name] = [(0, n // scale, 128 // scale) for n in lengths]

    def mixed():
        return rng.randint(32, 1024) // scale, rng.randint(32, 256) // scale

    if "all-at-once" in args.tests:
        tests["all at once"] = [(0, *mixed()) for _ in range(200 // scale)]
    if "arrivals" in args.tests:
        for rate in args.rates:
            jobs, at = [], 0
            while (at := at + rng.expovariate(rate)) < args.seconds:
                jobs.append((at, *mixed()))
            tests[f"{rate:g} per second"] = jobs
    return tests


def write_text(engine):
    """Answer a few normal prompts. Returns one list of tokens per prompt."""
    from tokenizers import Tokenizer

    from prompts import PROMPTS, chat

    tokenizer = Tokenizer.from_file(str(Path(model_path()) / "tokenizer.json"))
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
    engine = ENGINES[args.worker](args.tiny)
    if "text" in args.tests:
        print(f"\n======== {args.worker} ========")
        text = write_text(engine)
        with open(args.results, "a") as file:
            print(json.dumps({"engine": args.worker, "text": text}), file=file)
    with open(args.results, "a") as file:
        for test, jobs in make_tests(args).items():
            # Our engine compiles and records graphs when it first needs them.
            run(engine, jobs, seed=1)
            gc.collect()
            gc.freeze()  # vLLM does this too. Pauses would show up in the p99
            before = engine.stats()
            outputs = run(engine, jobs, seed=2)
            result = summarize(jobs, outputs) | {k: v - before[k] for k, v in engine.stats().items()}
            print(json.dumps({"engine": args.worker, "test": test, **result}), file=file, flush=True)
            print(f"{args.worker}: {test} done", flush=True)


def report(results):
    columns = ["tokens/s", "first p50", "first p99", "per token p50", "per token p99", "step p50", "step p99"]
    columns += ["graphs", "preemptions", "same start"]
    print("\nTimes in ms. graphs and preemptions: how many happened while timing, ours only.")
    print("same start: requests whose first token is the same as in the first engine listed.")
    for test in dict.fromkeys(r["test"] for r in results):
        rows = [r for r in results if r["test"] == test]
        print(f"\n{test}\n{'':<17}" + "".join(f"{c:>15}" for c in columns))
        for r in rows:
            r["same start"] = sum(a == b for a, b in zip(r["start"], rows[0]["start"])) / len(r["start"])
            cells = [r.get(c) for c in columns]
            cells = ["-" if x is None else str(x) if isinstance(x, int) else f"{x:.2f}" for x in cells]
            print(f"{r['engine']:<17}" + "".join(f"{x:>15}" for x in cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--tests", nargs="+", choices=["text", "fixed", "all-at-once", "arrivals"], default=["fixed", "all-at-once"])
    parser.add_argument("--rates", nargs="+", type=float, default=[2, 4, 8, 16])
    parser.add_argument("--seconds", type=float, default=20, help="how long requests keep arriving")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--results", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)

    results = Path(tempfile.mkdtemp()) / "results.jsonl"
    results.touch()
    failed = []
    for name in args.engines:
        command = [sys.executable, "-u", __file__, *sys.argv[1:], "--worker", name, "--results", str(results)]
        if subprocess.run(command).returncode:
            failed.append(name)  # the others are still worth having
    results = [json.loads(line) for line in results.read_text().splitlines()]
    if texts := [r for r in results if "text" in r]:
        report_text(texts)
    if timings := [r for r in results if "test" in r]:
        report(timings)
    if failed:
        sys.exit(f"\nfailed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
