"""Run Qwen3-0.6B on a few prompts.

    pip install torch safetensors tokenizers huggingface_hub
    python run.py
"""

import json
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from engine import Engine
from model import Qwen3

PROMPTS = [
    "What is the capital of Indonesia?",
    "Explain a KV cache in two sentences.",
    "Write a Python function that reverses a string.",
    "Why is the sky blue?",
]


def main():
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

    engine = Engine(model, stop_ids=stop_ids)
    outputs = {}
    for prompt in PROMPTS:
        # Qwen's chat format, with an empty think block to skip the reasoning part.
        text = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        outputs[engine.add_request(tokenizer.encode(text).ids, max_tokens=128)] = []

    start = time.perf_counter()
    while engine.has_work():
        for req_id, token, _ in engine.step():
            outputs[req_id].append(token)
    elapsed = time.perf_counter() - start

    for prompt, tokens in zip(PROMPTS, outputs.values()):
        print(f"\n> {prompt}\n{tokenizer.decode(tokens)}")
    total = sum(map(len, outputs.values()))
    print(f"\n{total} tokens in {elapsed:.2f}s ({total / elapsed:.0f} tok/s on {device})")


if __name__ == "__main__":
    main()
