"""Where does the time of a step go, in our engine and in vLLM?

    python profile_engines.py --engines flashinfer vllm-flashinfer

For decode steps and for the first token of one short prompt:

    wall        what the caller waits, without the profiler running
    GPU busy    time in which at least one kernel ran, from a trace of the GPU
    kernels     how many ran

The rest of the wall time the GPU spends waiting for the CPU. For our engine, a last table
shows what the CPU does in a step.
"""

import argparse
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import compare

STEPS = 40


def prompts(lengths, seed):
    rng = random.Random(seed)
    return [[rng.randrange(150000) for _ in range(n)] for n in lengths]


def finish(engine):
    while engine.busy():
        engine.step()


def start_decoding(engine, lengths, seed):
    """Add requests, and step until all of them have been decoding for a while."""
    waiting = {engine.add(prompt, 400) for prompt in prompts(lengths, seed)}
    while waiting:
        waiting -= {req_id for req_id, _ in engine.step()}
    for _ in range(10):
        engine.step()


def decode_steps(engine):
    """Returns the time of each step that delivers tokens."""
    times, last = [], time.perf_counter()
    while len(times) < STEPS:
        if engine.step():
            now = time.perf_counter()
            times.append(now - last)
            last = now
    return times


def first_token(engine, length, seed):
    [prompt] = prompts([length], seed)
    start = time.perf_counter()
    engine.add(prompt, 8)
    while not engine.step():
        pass
    return time.perf_counter() - start


def trace(function):
    """Run a function and return what the GPU did: [(start, duration, name), ...] in ms."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        function()
        torch.cuda.synchronize()
    path = Path(tempfile.mkdtemp()) / "trace.json"
    prof.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    return sorted((e["ts"] / 1e3, e["dur"] / 1e3, e["name"]) for e in gpu)


def busy(events):
    total, end = 0, float("-inf")
    for start, duration, _ in events:
        total += max(0, start + duration - max(end, start))
        end = max(end, start + duration)
    return total


def show(title, wall, events, count):
    if not events:
        return print(f"{title}: wall {wall * 1e3:.2f} ms, but the trace is empty")
    print(
        f"\n{title}: wall {wall * 1e3:.2f} ms, GPU busy {busy(events) / count:.2f} ms,"
        f" {len(events) / count:.0f} kernels and copies"
    )
    totals = defaultdict(lambda: [0, 0])
    for _, duration, name in events:
        totals[name][0] += duration / count
        totals[name][1] += 1 / count
    for name, (ms, n) in sorted(totals.items(), key=lambda item: -item[1][0])[:12]:
        print(f"    {ms:7.3f} ms {n:7.1f} x  {name[:110]}")


def time_the_cpu(engine):
    """Our engine only: median ms per decode step in each part of it."""
    times, undo = defaultdict(list), []

    def wrap(owner, name, label):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            times[label].append(time.perf_counter() - start)
            return result

        setattr(owner, name, timed)
        undo.append((owner, name, original))

    inner = engine.engine
    for name in ("step", "launch", "schedule", "forward", "find_unknown_tokens", "spans", "decode_row", "update"):
        wrap(inner, name, name)
    wrap(inner.graphs, "run", "graphs.run")
    for graph in inner.graphs.graphs.values():
        wrap(graph, "replay", "graphs.replay")
        wrap(graph.attention, "load", "attention.load")
    decode_steps(engine)
    steps = len(times["step"])
    print("\nCPU, ms per step. Indented parts are included in the one above them.")
    for label, depth in [
        ("step", 0), ("launch", 1), ("schedule", 2), ("forward", 2), ("find_unknown_tokens", 3), ("decode_row", 3),
        ("spans", 3), ("graphs.run", 3), ("attention.load", 4), ("graphs.replay", 4), ("update", 1),
    ]:  # fmt: skip
        print(f"    {'  ' * depth}{label:<{26 - 2 * depth}}{sum(times[label]) / steps * 1e3:7.3f}")
    for owner, name, original in undo:
        setattr(owner, name, original)


def worker(args):
    engine = compare.make_engine(args.worker, args)
    print(f"\n================ {args.worker} ================")
    ours = isinstance(engine, compare.Ours)
    for lengths in ([128], [1024], [512] * 64):
        start_decoding(engine, lengths, seed=1)  # warm up
        finish(engine)
        start_decoding(engine, lengths, seed=2)
        wall = statistics.median(decode_steps(engine))
        events = trace(lambda: decode_steps(engine)) if not args.tiny else []
        show(f"decode, {len(lengths)} x {lengths[0]}", wall, events, STEPS)
        if ours:
            time_the_cpu(engine)
        finish(engine)
    for length in (128, 1024):
        times = []
        for seed in range(25):
            times.append(first_token(engine, length, seed))
            finish(engine)
        wall = statistics.median(times[5:])
        events = trace(lambda: first_token(engine, length, 99)) if not args.tiny else []
        finish(engine)
        show(f"first token, {length} tokens (the trace may include the start of the next step)", wall, events, 1)
        if events:
            print(f"    from the first kernel's start to the last one's end: {events[-1][0] + events[-1][1] - events[0][0]:.2f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", default=["flashinfer", "vllm-flashinfer", "vllm"])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    failed = [
        name
        for name in args.engines
        if subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:], "--worker", name]).returncode
    ]
    if failed:
        sys.exit(f"\nfailed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
