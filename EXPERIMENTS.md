# Experiments

A running log of what we tried, what we measured and what we think it means.
Newest experiment last. To add one, copy the template at the end.

| # | Date | Question | Answer |
|---|---|---|---|
| 1 | 2026-12-28 | Can FlexAttention read the paged KV cache, and is it faster than our other two paths? | Yes. Fastest decode in 3 of 4 workloads, within 1 ms of the best in the other. |
| 2 | 2026-12-31 | Does a compiled K/V write copy the whole cache? | Not ours. It does if K and V share a tensor, or if one function writes to several layers. |

---

## 1. FlexAttention as a third attention path (2026-12-28)

### Question

The engine had two ways to attend over a paged KV cache:

- **gather**: copy each request's pages into one padded tensor, then call SDPA
- **in place**: send the queries to the pages, score each page, merge per request (decode only)

Kernel libraries such as FlashInfer walk each request's page list inside the kernel
instead. Can we get that in pure PyTorch with FlexAttention, and does it pay off?

### What we built

`Engine(model, flex=True)` uses FlexAttention for both prefill and decode.

| Paging idea | FlashInfer | Here |
|---|---|---|
| Pages of each request | `paged_kv_indices` | `kv_indices` (`FlexGroup.pages`) |
| Number of pages | `paged_kv_indptr` | `kv_num_blocks` (`FlexGroup.num_pages`) |
| Partly filled last page, causality | `last_page_len` | `mask_mod` |

- The page lists only say which pages to visit. `mask_mod` holds the exact rule: is this
  page mine, and is this token at or before my position?
- The pool stores slots before heads in memory, so all pages form one long sequence that
  the kernel reads without a copy.
- Decode is one row per request. Prefill packs all prompts into one row.
- `dynamic=False` matters. Otherwise PyTorch makes the batch size dynamic after its first
  change, and FlexAttention falls back from its decode kernel to the general one without
  saying so. We pad to powers of 2 to limit the number of compiled shapes.

### Setup

- NVIDIA A10 on Modal, torch 2.16.0+cu132, Python 3.12
- Speed: Qwen3-0.6B in bf16, random prompts, 128 output tokens per request, page size 64,
  token budget 512
- Each case runs twice in one process and only the second run is timed, so compile time is
  excluded. Decode steps count only while every request is still running.
- "gather" and "in place" are forced here. By default the engine picks between them by size.

### Is it correct?

All tests pass: 12 on CPU, 4 more on the GPU.

- Compiled FlexAttention gives the same tokens as Hugging Face's Qwen3, on a tiny random
  model in float32, with normal settings, small chunks and preemption.
- The page lists cover everything the mask allows, with no page listed twice.
- Decode really uses the decode kernel, and prefill the general one.

Not checked: whether the three paths give the same tokens with the real model in bf16.

### Is it fast?

Decode, ms per step (p50 / p99). Lower is better.

| Workload | gather | in place | flex |
|---|---|---|---|
| 1 request, 1024 tokens | **18.25** / 21.18 | 26.88 / 28.74 | 18.98 / 19.58 |
| 16 requests, 1024 tokens | 47.86 / 49.19 | 26.86 / 31.12 | **20.49** / 20.82 |
| 15 × 128 tokens + 1 × 8192 | 274.74 / 276.76 | 26.89 / 28.55 | **21.55** / 21.77 |
| 64 requests, 512 tokens | 96.97 / 97.75 | 27.03 / 27.81 | **23.62** / 25.22 |

Prefill, ms until every prompt is processed. Steps that also decode are included.

| Workload | gather | in place | flex |
|---|---|---|---|
| 1 request, 1024 tokens | **39.4** | 41.0 | 40.1 |
| 16 requests, 1024 tokens | 1310.9 | 1100.4 | **844.4** |
| 15 × 128 tokens + 1 × 8192 | 977.1 | 991.9 | **677.3** |
| 64 requests, 512 tokens | 4298.5 | 2433.6 | **1923.8** |

First run of each workload, in seconds. For flex this includes compiling.

| Workload | gather | in place | flex |
|---|---|---|---|
| 1 request, 1024 tokens | 2.8 | 3.5 | 10.1 |
| 16 requests, 1024 tokens | 6.8 | 4.5 | 13.6 |
| 15 × 128 tokens + 1 × 8192 | 31.4 | 4.4 | 11.4 |
| 64 requests, 512 tokens | 13.6 | 5.8 | 18.7 |

### What we learned

- **Copying pages is what hurts.** Gather pads every request to the longest one, so a single
  long request makes it about 13x slower than flex.
- **Flex beats in place by less:** 13 to 24% less time per decode step with 16 or 64 requests.
- **A wrong prediction.** FlexAttention picks how many GPU workers share a request at compile
  time. From 16 requests up, on this GPU, the default formula should give one. We expected
  the unsplit 8192-token request to slow the whole step down, but it cost only about 1 ms more
  than 16 equal requests.

### Limits

- One run per case, on one GPU.
- One request already takes about 19 ms per step, and 64 take only 24. We suspect most of the
  time is Python launching work layer by layer, which would hide the real difference between
  the kernels. **Not profiled yet.**
- No comparison with FlashInfer yet, so we can't say how close this gets to it.

### Next

1. Profile one decode step: how much is Python, how much is attention?
2. If it is mostly Python, compile the whole model instead of attention alone.
3. Add FlashInfer as a speed reference.
4. Try a larger `SPLIT_KV` on the "1 long" workload.

### Reproduce

On the branch `flex-attention`:

```bash
pytest test_engine.py                 # GPU tests are skipped without a GPU
python bench.py                       # needs a GPU

# On Modal, with a monthly spending cap (LIMIT in modal_run.py):
python modal_run.py test              # took about 1 minute, $0.01
python modal_run.py bench             # took about 4 minutes, $0.07
```

---

## 2. Does a compiled K/V write copy the cache? (2026-12-31)

### Question

The [blog](https://easonhuang.dev/blog/llm_inference_engine) we follow keeps the K/V write out
of `torch.compile`, because compiled it copies the whole cache. We want to compile it. Does
ours copy too?

### What we changed

`Engine(compiled=True)` now also compiles the K/V write and the attention. Each layer is three
compiled functions: `before` (with the write), `attend` (once per group) and `after`.

### Setup

- NVIDIA A10 on Modal, torch 2.16.0+cu132, bf16, Qwen3-0.6B's sizes, 32 new tokens, page size 16
- `check_write.py` measures the peak memory on top of the inputs. A copy shows up there.

### Results

With 2049 pages, one layer's cache is 134.3 MB. With 256 pages it is 16.8 MB.

| Compiled function | Extra MB, 256 pages | Extra MB, 2049 pages | ms, eager | ms, compiled |
|---|---|---|---|---|
| Our `Block.before`, write included | 8.72 | 8.72 | 0.284 | **0.175** |
| K and V in separate tensors, one layer | 0 | 0 | **0.018** | 0.067 |
| K and V in one tensor (blog) | 16.78 | **134.28** | **0.025** | 2.546 |
| Separate tensors, 3 layers in one function | 50.33 | **402.85** | **0.061** | 5.603 |

Times are for 2049 pages. The last three rows are the write alone.

The 13 tests that compare the engine with Hugging Face's Qwen3 passed on the GPU, their first
run there with CUDA graphs, overlap scheduling and `torch.compile`.

### What we learned

- **Ours stays in place.** Its 8.72 MB doesn't grow with the cache, and eager needs about the
  same (8.85 MB).
- **The blog is right about its own layout.** It copies exactly one layer's cache per call.
- **Two rules keep it safe:** K and V in separate tensors, and one layer per compiled function.
- **Not compiling is faster for the write alone.** It pays off for `before` as a whole.

### Limits

- One run, on one GPU. No full decode step measured yet.
- `test_compiled_write_copies_nothing_on_gpu` failed in this run, because its limit was below
  that constant memory. It was corrected afterwards and hasn't run on a GPU since.

### Next

Measure decode steps with every combination of graphs, overlap and compile.

### Reproduce

```bash
python check_write.py
python modal_run.py test              # on Modal, with the GPU tests: about 1 minute, $0.03
```

---

## Template

```markdown
## N. Title (YYYY-MM-DD)
### Question
### What we changed
### Setup
### Results
### What we learned
### Limits
### Next
```
