"""Compare the four attention paths on the same workloads.

    pip install torch safetensors huggingface_hub
    python bench.py             Qwen3-0.6B, meant for a GPU
    python bench.py --tiny      small random model, to check that the script runs
"""

import argparse
import random
import statistics
import time
from pathlib import Path

import torch

from engine import Engine
from model import Config, Qwen3

# varlen needs pages of 256 tokens, so everything gets those. Flex also runs with 64,
# to show what the page size itself does.
PATHS = {
    "gather": dict(page_size=256, in_place_min_tokens=float("inf")),
    "in place": dict(page_size=256, in_place_min_tokens=0),
    "flex": dict(page_size=256, flex=True),
    "flex 64": dict(page_size=64, flex=True),
    "varlen": dict(page_size=256, varlen=True),
}

# Prompt lengths. Short requests next to a long one are the interesting case: gather
# pads them all to the longest, and flex can't give the long one extra GPU workers.
WORKLOADS = {
    "1 request": [1024],
    "16 equal": [1024] * 16,
    "15 short + 1 long": [128] * 15 + [8192],
    "64 equal": [512] * 64,
}


def run(model, lengths, max_tokens, settings):
    """Returns (seconds until every prompt is prefilled, [seconds per decode step], outputs)."""
    longest = max(lengths) + max_tokens
    page_size = settings["page_size"]
    num_pages = sum(-(-(n + max_tokens) // page_size) for n in lengths) + len(lengths)
    assert longest <= model.cfg.max_position_embeddings
    engine = Engine(model, num_pages=num_pages, **settings)
    rng = random.Random(0)
    outputs = {}
    for n in lengths:
        prompt = [rng.randrange(model.cfg.vocab_size) for _ in range(n)]
        outputs[engine.add_request(prompt, max_tokens)] = []

    prefill, decode = 0.0, []
    while engine.has_work():
        # A step is pure decode once every request has produced its first token. Skip
        # the tail, where requests finish and the batch shrinks.
        full = all(outputs.values()) and len(engine.running) == len(lengths)
        start = time.perf_counter()
        events = engine.step()  # ends with .tolist(), which waits for the GPU
        elapsed = time.perf_counter() - start
        if full:
            decode.append(elapsed)
        elif not all(outputs.values()):
            prefill += elapsed
        for req_id, token, _ in events:
            outputs[req_id].append(token)
    return prefill, decode, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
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

    name = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    print(f"torch {torch.__version__} on {name}\n")
    print(f"{'workload':<20}{'path':<10}{'prefill ms':>12}{'decode p50 ms':>15}{'p99 ms':>9}{'warm-up s':>11}")
    for workload, lengths in workloads.items():
        for path, settings in PATHS.items():
            # The first run compiles every shape this workload needs. Time the second.
            start = time.perf_counter()
            run(model, lengths, args.max_tokens, settings)
            warmup = time.perf_counter() - start
            prefill, decode, _ = run(model, lengths, args.max_tokens, settings)
            p99 = sorted(decode)[int(len(decode) * 0.99)]
            print(
                f"{workload:<20}{path:<10}{prefill * 1e3:>12.1f}"
                f"{statistics.median(decode) * 1e3:>15.2f}{p99 * 1e3:>9.2f}{warmup:>11.1f}"
            )


if __name__ == "__main__":
    main()
