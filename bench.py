"""What do CUDA graphs, overlap scheduling and torch.compile each give?

    pip install torch safetensors huggingface_hub
    python bench.py             Qwen3-0.6B, meant for a GPU
    python bench.py --settings baseline graphs
    python bench.py --tiny      small random model, to check that the script runs
"""

import argparse
import gc
import random
import statistics
import time
from pathlib import Path

import torch

from engine import Engine
from model import Config, Qwen3

SETTINGS = {
    "baseline": dict(),
    "graphs": dict(graphs=True),
    "overlap": dict(overlap=True),
    "compiled": dict(compiled=True),
    "graphs + overlap": dict(graphs=True, overlap=True),
    "graphs + compiled": dict(graphs=True, compiled=True),
    "everything": dict(graphs=True, overlap=True, compiled=True),
    "flashinfer": dict(attention="flashinfer"),
    "flashinfer everything": dict(attention="flashinfer", graphs=True, overlap=True, compiled=True),
}

# Prompt lengths, from mostly launching kernels to mostly copying pages.
WORKLOADS = {
    "1 x 128": [128],
    "1 x 1024": [1024],
    "16 x 1024": [1024] * 16,
    "64 x 512": [512] * 64,
}


def run(engine, lengths, max_tokens):
    """Returns (seconds to every first token, [seconds per decode step], [seconds to launch it], outputs)."""
    rng = random.Random(0)
    vocab_size = engine.model.cfg.vocab_size
    outputs = {}
    for n in lengths:
        outputs[engine.add_request([rng.randrange(vocab_size) for _ in range(n)], max_tokens)] = []

    launch, launch_time = engine.launch, 0.0

    def timed_launch():
        nonlocal launch_time
        start = time.perf_counter()
        step = launch()
        launch_time = time.perf_counter() - start
        return step

    engine.launch = timed_launch
    first_tokens, decode, launches = None, [], []
    start = now = time.perf_counter()
    while engine.has_work():
        # A step is pure decode once every request has its first token. Skip the tail,
        # where requests finish and the batch shrinks.
        full = first_tokens and len(engine.running) == len(lengths)
        events = engine.step()  # waits for the tokens it returns
        before, now = now, time.perf_counter()
        for req_id, token, _ in events:
            outputs[req_id].append(token)
        if full and len(engine.running) == len(lengths):
            decode.append(now - before)
            launches.append(launch_time)
        if not first_tokens and all(outputs.values()):
            first_tokens = now - start
    engine.launch = launch
    return first_tokens, decode, launches, list(outputs.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    workloads = WORKLOADS
    if args.tiny:
        cfg = Config(199, 48, 96, 2, 6, 2, 16, 1e-6, 1e6, 4096, True)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = Qwen3(cfg).to(device, dtype).eval()
        workloads = {name: [n // 16 for n in lengths] for name, lengths in WORKLOADS.items()}
    else:
        from huggingface_hub import snapshot_download

        path = snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["*.json", "*.safetensors"])
        model = Qwen3.load(Path(path), device=device)

    print(f"torch {torch.__version__} on {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}\n")
    print(
        f"{'workload':<11}{'settings':<23}{'first tokens ms':>16}{'decode p50 ms':>15}{'p99 ms':>9}"
        f"{'launch ms':>11}{'steps':>7}{'warm-up s':>11}{'same tokens':>13}"
    )
    for workload, lengths in workloads.items():
        baseline = None
        for name in args.settings:
            num_pages = sum(-(-(n + args.max_tokens) // 64) for n in lengths) + len(lengths)
            engine = Engine(
                model, num_pages=num_pages, page_size=64, token_budget=512, max_running=64, **SETTINGS[name]
            )
            # The first run compiles and records every shape this workload needs. Time the
            # second, on the same engine, because the graphs belong to it.
            start = time.perf_counter()
            run(engine, lengths, args.max_tokens)
            warmup = time.perf_counter() - start
            first_tokens, decode, launches, outputs = run(engine, lengths, args.max_tokens)
            baseline = baseline or outputs
            pairs = [pair for a, b in zip(outputs, baseline) for pair in zip(a, b)]
            same = sum(a == b for a, b in pairs) / len(pairs)
            print(
                f"{workload:<11}{name:<23}{first_tokens * 1e3:>16.1f}{statistics.median(decode) * 1e3:>15.2f}"
                f"{sorted(decode)[int(len(decode) * 0.99)] * 1e3:>9.2f}{statistics.median(launches) * 1e3:>11.2f}"
                f"{len(decode):>7}{warmup:>11.1f}{same:>13.1%}",
                flush=True,
            )
            del engine
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
