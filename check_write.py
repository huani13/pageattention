"""Does the compiled K/V write stay in place, or does it copy the cache?

    python check_write.py

A copy shows up as extra memory as large as the cache, and as time that grows with it.
"""

import time

import torch

import model

PAGE_SIZE, LAYERS, N = 16, 3, 32
CFG = model.Config(
    vocab_size=1000, hidden_size=1024, intermediate_size=3072, num_hidden_layers=LAYERS,
    num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
    rope_theta=1e6, max_position_embeddings=4096, tie_word_embeddings=False,
)  # fmt: skip
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def separate(k_pool, v_pool, page, offset, k, v):
    k_pool[page, offset] = k
    v_pool[page, offset] = v


def one_tensor(pool, page, offset, k, v):
    """The blog's layout: [pages, 2, kv_heads, S, D]."""
    pool[page, 0, :, offset] = k
    pool[page, 1, :, offset] = v


def separate_all_layers(k_pools, v_pools, *args):
    for i in range(LAYERS):
        separate(k_pools[i], v_pools[i], *args)


def extra_memory(f, args):
    """Bytes allocated on top of the inputs, at the peak. Only a GPU can tell."""
    if DEVICE != "cuda":
        return float("nan")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f(*args)
    return torch.cuda.max_memory_allocated() - before


def milliseconds(f, args, repeats=30):
    sync = torch.cuda.synchronize if DEVICE == "cuda" else lambda: None
    sync()
    start = time.perf_counter()
    for _ in range(repeats):
        f(*args)
    sync()
    return (time.perf_counter() - start) / repeats * 1000


@torch.inference_mode()
def main():
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name() if DEVICE == 'cuda' else 'CPU'}")

    def zeros(*shape):
        return torch.zeros(shape, device=DEVICE, dtype=DTYPE)

    kv = (CFG.num_key_value_heads, CFG.head_dim)
    block = model.Block(CFG).to(DEVICE, DTYPE)
    page = torch.arange(N, device=DEVICE)
    offset = page % PAGE_SIZE
    new = zeros(N, *kv) + 1
    x, rope = zeros(N, CFG.hidden_size) + 1, zeros(N, 1, CFG.head_dim // 2) + 1

    def pools(pages):
        return zeros(LAYERS, pages, PAGE_SIZE, *kv), zeros(LAYERS, pages, PAGE_SIZE, *kv)

    def engine_args(pages):
        k, v = pools(pages)
        return block, x, rope, rope, page, offset, k[1], v[1]

    def one_layer(pages):
        k, v = pools(pages)
        return k[1], v[1], page, offset, new, new

    def one_tensor_args(pages):
        return zeros(LAYERS, pages, 2, kv[0], PAGE_SIZE, kv[1])[1], page, offset, new, new

    cases = [
        ("our engine: Block.before", model.PLAIN[0], model.COMPILED[0], engine_args),
        ("K and V separate, one layer", separate, None, one_layer),
        ("K and V in one tensor (blog)", one_tensor, None, one_tensor_args),
        ("K and V separate, all layers", separate_all_layers, None, lambda p: (*pools(p), page, offset, new, new)),
    ]
    layer = 2 * PAGE_SIZE * kv[0] * kv[1] * new.element_size()
    print(f"{'case':30} {'pages':>6} {'layer MB':>9} | {'extra MB':>9} {'compiled':>9} | {'ms':>7} {'compiled':>9}")
    for name, plain, compiled, make_args in cases:
        compiled = compiled or torch.compile(plain, dynamic=True, fullgraph=True)
        for pages in (256, 2049):
            args = make_args(pages)
            for _ in range(3):
                plain(*args), compiled(*args)
            memory = [extra_memory(f, args) / 1e6 for f in (plain, compiled)]
            times = [milliseconds(f, args) for f in (plain, compiled)]
            print(
                f"{name:30} {pages:6} {pages * layer / 1e6:9.1f} | {memory[0]:9.2f} {memory[1]:9.2f}"
                f" | {times[0]:7.3f} {times[1]:9.3f}",
                flush=True,
            )
            del args


if __name__ == "__main__":
    main()
