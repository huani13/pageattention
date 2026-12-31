"""Run Qwen3-0.6B on a few prompts.

    pip install torch safetensors tokenizers huggingface_hub
    python run.py
    python run.py --attention gather flashinfer    one after the other, to compare the texts
"""

import argparse
import json
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from attention import ALGORITHMS
from engine import Engine
from model import Qwen3
from prompts import PROMPTS, chat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention", nargs="+", choices=ALGORITHMS, default=["gather"])
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    path = Path(
        snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["*.json", "*.safetensors"])
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen3.load(path, device=device, dtype=dtype)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    stop_ids = json.loads((path / "generation_config.json").read_text())["eos_token_id"]
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]

    for attention in args.attention:
        # Everything on, except that compiling on a CPU needs a C++ compiler.
        engine = Engine(
            model, num_pages=256, stop_ids=stop_ids, attention=attention,
            graphs=True, overlap=True, compiled=device == "cuda",
        )  # fmt: skip
        generate(engine, tokenizer, args.max_tokens, f"{attention}, {device}")


def generate(engine, tokenizer, max_tokens, title):
    outputs = {}
    for prompt in PROMPTS:
        outputs[engine.add_request(tokenizer.encode(chat(prompt)).ids, max_tokens)] = []

    start = time.perf_counter()
    while engine.has_work():
        for req_id, token, _ in engine.step():
            outputs[req_id].append(token)
    elapsed = time.perf_counter() - start

    print(f"\n======== {title} ========")
    for prompt, tokens in zip(PROMPTS, outputs.values()):
        print(f"\n> {prompt}\n{tokenizer.decode(tokens)}")
    total = sum(map(len, outputs.values()))
    print(f"\n{total} tokens in {elapsed:.2f}s ({total / elapsed:.0f} tok/s)")


if __name__ == "__main__":
    main()
