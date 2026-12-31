"""Normal prompts, to see that the output is normal text."""

PROMPTS = [
    "What is the capital of Indonesia?",
    "Explain a KV cache in two sentences.",
    "Write a Python function that reverses a string.",
    "Why is the sky blue?",
]


def chat(prompt):
    """Qwen's chat format, with an empty think block to skip the reasoning part."""
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
