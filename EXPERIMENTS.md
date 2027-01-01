# Experiments

A running log of what we tried, what we measured and what we think it means.
Newest experiment last. To add one, copy the template at the end.

| # | Date | Question | Answer |
|---|---|---|---|
| 1 | 2026-12-28 | Can FlexAttention read the paged KV cache, and is it faster than our other two paths? | Yes. Fastest decode in 3 of 4 workloads, within 1 ms of the best in the other. |
| 2 | 2026-12-31 | Does a compiled K/V write copy the whole cache? | Not ours. It does if K and V share a tensor, or if one function writes to several layers. |
| 3 | 2026-12-31 | What do CUDA graphs, overlap scheduling and `torch.compile` each give with gather? | One request: graphs make decode 2.2x to 3.2x faster, overlap adds little. 16 or 64 requests: no real gain, and `compiled` makes decode 2.6x to 2.9x slower. |
| 4 | 2026-12-31 | Was the compiled attention the slow part? | Yes. Without it, compile helps everywhere. All three together: 2.7x to 4.1x faster with one request, 2 to 5% with 16 or 64. |
| 5 | 2026-12-31 | With graphs, overlap and compile on, what does FlashInfer give over gather? | Faster decode in every case: 1.2x and 1.8x with one request, 5.1x with 16 and 5.8x with 64. |
| 6 | 2026-12-31 | How close is our engine to vLLM? | With the same limits and the same kernel (FlashInfer): decode steps 8 to 11% slower, throughput with 200 requests 4% lower. With gather: 7.5x lower. |
| 7 | 2026-12-31 | And when requests arrive over time? | All engines keep up with 16 requests per second. Against vLLM with the same kernel and limits, our tokens come 11 to 15% slower, and the first token takes 2 to 7 ms longer. |
| 8 | 2026-12-31 | Where does our gap to vLLM come from? | Decode: the GPU never waits, but we run more matrix multiplications, because vLLM merges the Q, K and V projections, and the two of the MLP. First token: our GPU waits for the CPU to launch kernels. |
| 9 | 2026-12-31 | Why did gather get slower after experiment 4? | torch 2.14 instead of 2.16: 10 to 15% with 16 or 64 requests. The rewritten attention code costs about 1% or less. |
| 10 | 2026-12-31 | How much do the numbers move between runs? | About 1% for throughput and decode steps. The 3% throughput gap to vLLM in experiment 6 is real. |
| 11 | 2026-12-31 | Do larger limits help? | More running requests do: 256 instead of 64, with a larger KV cache, gives 18% more throughput with 200 requests. A larger token budget alone doesn't help there, but halves the slowest first tokens in a batch of 64. |
| 12 | 2026-12-31 | Do the results hold for real conversations? | Mostly. Against vLLM with the same kernel and limits, our throughput is 9% lower instead of 3%. Those prompts are short and the answers long. |
| 13 | 2026-12-31 | Does the gap to vLLM shrink with a larger model? | Yes. With Qwen3-4B, throughput with 200 requests is within 0.5% of vLLM with the same kernel and limits, and decode steps take 0 to 4% longer. |
| 14 | 2026-12-31 | Do merged projections, larger limits and graphs for prefill close the gap to vLLM? | Mostly. Same kernel and limits: decode steps 0.3 to 3% longer than vLLM's with Qwen3-0.6B, and 1 to 3% shorter with 4B. The first token of a short prompt is faster than vLLM's. With 200 requests, throughput is still 2 to 4% lower. |
| 15 | 2026-12-31 | What does prefix caching give? | With a shared prompt of 2048 tokens, 4.4x the throughput (0.6B) and 6.6x (4B). With chats 1.5x and 1.8x. It reuses as many tokens as vLLM does. |
| 16 | 2026-12-31 | How do we do with prompts of up to 32,768 tokens? | The first token comes 1 to 7% later than vLLM's. A token budget of 2048 instead of vLLM's 8192 makes the pauses of other requests over 4x shorter. |
| 17 | 2026-12-31 | And with outputs of up to 8192 tokens? | 0.3 to 2% slower than vLLM with 0.6B, 1 to 2% faster with 4B. Steps get up to 4.2x slower as the context grows, in every engine. |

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

## 3. CUDA graphs, overlap scheduling and torch.compile, with gather (2026-12-31)

### Question

How much does each of the three give on real decode steps, alone and together?

### What we changed

`bench.py` runs seven combinations of `graphs`, `overlap` and `compiled` on four workloads.

### Setup

- NVIDIA A10 on Modal, torch 2.16.0+cu132, Qwen3-0.6B in bf16, gather only
- Random prompts, 128 output tokens per request, page size 64, token budget 512
- `16 x 1024` means 16 requests with 1024-token prompts
- Each case runs twice on one engine and only the second run is timed. Decode steps count only
  while every request is decoding.
- Launch: how long Python takes to prepare and launch a step
- Same tokens: how many output tokens equal the baseline's, position by position

### Results

| Workload | Settings | First tokens ms | Decode p50 ms | p99 ms | Launch ms | Same tokens |
|---|---|---|---|---|---|---|
| 1 x 128 | baseline | 18.9 | 17.88 | 22.82 | 17.29 | 100.0% |
| 1 x 128 | graphs | 20.4 | 5.64 | 5.73 | 0.20 | 100.0% |
| 1 x 128 | overlap | 36.0 | 17.55 | 17.69 | 17.54 | 100.0% |
| 1 x 128 | compiled | 20.4 | 17.39 | 17.70 | 16.81 | 54.7% |
| 1 x 128 | graphs + overlap | 21.1 | 5.54 | 5.67 | 0.34 | 100.0% |
| 1 x 128 | graphs + compiled | 21.3 | 5.29 | 5.92 | 0.23 | 54.7% |
| 1 x 128 | everything | 18.7 | 5.20 | 5.46 | 0.29 | 54.7% |
| 1 x 1024 | baseline | 39.4 | 17.71 | 19.26 | 17.11 | 100.0% |
| 1 x 1024 | graphs | 42.6 | 8.05 | 8.35 | 0.24 | 100.0% |
| 1 x 1024 | overlap | 56.1 | 18.11 | 18.43 | 18.09 | 100.0% |
| 1 x 1024 | compiled | 38.3 | 17.02 | 17.51 | 16.44 | 71.1% |
| 1 x 1024 | graphs + overlap | 40.1 | 8.02 | 8.39 | 0.31 | 100.0% |
| 1 x 1024 | graphs + compiled | 39.9 | 10.64 | 11.39 | 0.24 | 71.1% |
| 1 x 1024 | everything | 39.8 | 10.59 | 11.55 | 0.34 | 71.1% |
| 16 x 1024 | baseline | 1173.5 | 39.25 | 39.60 | 18.66 | 100.0% |
| 16 x 1024 | graphs | 1176.7 | 39.79 | 40.07 | 0.32 | 100.0% |
| 16 x 1024 | overlap | 1159.8 | 38.82 | 39.16 | 38.79 | 100.0% |
| 16 x 1024 | compiled | 2123.7 | 102.04 | 102.93 | 16.87 | 72.3% |
| 16 x 1024 | graphs + overlap | 1159.4 | 39.77 | 40.15 | 0.41 | 100.0% |
| 16 x 1024 | graphs + compiled | 2150.6 | 112.23 | 113.54 | 0.34 | 72.3% |
| 16 x 1024 | everything | 2133.3 | 112.12 | 113.48 | 0.46 | 72.3% |
| 64 x 512 | baseline | 3667.7 | 77.98 | 78.51 | 20.62 | 100.0% |
| 64 x 512 | graphs | 3677.0 | 75.90 | 76.36 | 0.62 | 98.4% |
| 64 x 512 | overlap | 3630.9 | 77.01 | 78.01 | 76.92 | 100.0% |
| 64 x 512 | compiled | 8315.6 | 224.90 | 226.59 | 18.42 | 73.6% |
| 64 x 512 | graphs + overlap | 3609.9 | 75.62 | 76.21 | 0.66 | 98.4% |
| 64 x 512 | graphs + compiled | 8354.1 | 224.79 | 226.75 | 0.60 | 74.3% |
| 64 x 512 | everything | 8297.4 | 225.13 | 226.30 | 0.74 | 74.3% |

### What we learned

- **With one request, Python is the slower side.** Launching takes 17.3 of the 17.9 ms. Graphs
  cut it to 0.2 ms, and the step to 5.6 ms (128 tokens) or 8.1 ms (1024 tokens).
- **With 16 or 64 requests, the GPU is the slower side.** Launching is 19 to 21 ms of a 39 or
  78 ms step, so making it cheaper changes little.
- **Overlap gives at most 3%.** Without graphs and with one request, Python is the bottleneck,
  and overlap can't make Python faster. With graphs, there is only 0.2 to 0.6 ms left to hide.
- **`compiled` hurts whenever the cache is large.** Decode takes 102 instead of 39 ms with 16
  requests, and 225 instead of 78 with 64. Only `1 x 128` gains, 6% on top of graphs. The
  compiled attention is the likely cause: it is the only part whose work grows with the cache.
  **Why it is slow is not known yet.**
- **Overlap alone waits inside the launch** with 16 or 64 requests: it takes as long as the
  whole step. The GPU is the limit there, so nothing is lost, but we don't know what it waits for.

### Limits

- One run per case, on one GPU, and only fixed batches: no requests arriving over time.
- `compiled` changes 26 to 45% of the tokens in bf16. After one different token the rest of an
  output usually differs too, so this doesn't say how often they really disagree. Rounding is
  the likely reason, since the output matches Hugging Face's in float32 on a small model.
- Before and after the attention were not timed on their own.

`test_compiled_write_copies_nothing_on_gpu`, corrected after experiment 2, passed in this run.

### Next

1. Leave the attention uncompiled again and keep the rest compiled.
2. Find out why the compiled attention is slow.
3. Run the same benchmark with in place, flex and varlen, which don't copy pages.

### Reproduce

```bash
python bench.py                       # needs a GPU
python modal_run.py bench             # on Modal: about 9 minutes, $0.19
```

---

## 4. Leaving the attention uncompiled (2026-12-31)

### Question

Experiment 3 suggested that compiling the attention makes large batches slow. Is that right?

### What we changed

- `compiled=True` leaves the attention alone again. The K/V write and everything else in a
  layer are still compiled.
- Run 1 also dropped a copy of the page table in `graphs.py`, which only the compiled attention
  seemed to need. That made `graphs` slower with large batches, so run 2 has it back.

### Setup

Same as experiment 3, but only some of the settings. Two runs, on 5 and then 4 settings.

### Results

Decode p50 in ms. Compiling the attention or not (run 1):

| Settings | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|
| baseline | 18.75 | 18.67 | 39.46 | 78.80 |
| compiled, attention too (experiment 3) | 17.39 | 17.02 | 102.04 | 224.90 |
| compiled, attention not | 17.41 | 16.89 | 38.29 | 77.36 |

The page table is a slice of a wider tensor, so its rows have gaps between them (run 1). A
copy has none (run 2):

| Settings | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|
| graphs, table with gaps | 5.67 | 8.06 | 44.98 | 87.87 |
| graphs, table without gaps | 5.74 | 8.17 | 39.79 | 75.77 |

The final version (run 2):

| Settings | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|
| baseline | 19.09 | 19.31 | 39.66 | 78.11 |
| graphs | 5.74 | 8.17 | 39.79 | 75.77 |
| graphs + compiled | 4.88 | 7.30 | 39.11 | 74.52 |
| everything | 4.66 | 7.11 | 38.86 | 74.10 |

All 14 GPU tests passed in both runs.

### What we learned

- **The compiled attention was the slow part.** Why is still not known.
- **Compile now helps everywhere:** 11 to 15% on top of graphs with one request, 2% with 16 or 64.
- **Memory layout matters:** gaps in a small table of page numbers made whole decode steps 13
  to 16% slower.
- **Large batches are limited by gather itself.** All three features together save 2 to 5% there.

### Limits

- One run per case, on one GPU. The baseline itself moved between experiment 3 and
  these runs: by up to 9% with one request and 1% with 16 or 64. So gains of 1 or 2% are
  close to the noise.
- Only fixed batches: no requests arriving over time.

### Next

Run the same benchmark with in place, flex and varlen, which don't copy pages.

### Reproduce

```bash
python modal_run.py bench --settings baseline graphs "graphs + compiled" everything   # $0.12
```

---

## 5. FlashInfer instead of gather (2026-12-31)

### Question

Experiment 4 ended with large batches limited by gather itself. How much is won by a kernel
that reads the pages in place, with everything else the same?

### What we changed

- The attention is now swappable: `Engine(attention="gather")` or `"flashinfer"`. Each is one
  class in `attention.py`.
- FlashInfer takes all requests in one call. Its plan (which GPU thread block does which part)
  is made on the CPU before every step, outside the CUDA graph.
- Its graphs depend only on the batch size. Those of gather also depend on the longest request.

### Setup

- NVIDIA A10, Qwen3-0.6B in bfloat16, page size 64, 128 new tokens per request, token budget 512.
- CUDA graphs, overlap scheduling and `torch.compile` on for both.
- torch 2.14.0 and FlashInfer 0.7.6.post1, the versions that vLLM 0.36.0 pins. Experiments 3
  and 4 used torch 2.16.0.

### Results

| Workload | Decode p50, gather | Decode p50, FlashInfer | Speedup | First tokens, gather | First tokens, FlashInfer |
|---|---|---|---|---|---|
| 1 x 128 | 4.60 ms | 3.92 ms | 1.2x | 20.9 ms | 15.9 ms |
| 1 x 1024 | 7.29 ms | 4.13 ms | 1.8x | 54.1 ms | 32.8 ms |
| 16 x 1024 | 42.47 ms | 8.39 ms | 5.1x | 1161 ms | 543 ms |
| 64 x 512 | 83.20 ms | 14.33 ms | 5.8x | 3783 ms | 1250 ms |

"First tokens" is the time until every request has its first token.

Launching a step takes 0.47 to 0.79 ms with FlashInfer and 0.28 to 0.74 ms with gather. The
difference is up to 0.2 ms. All 18 GPU tests passed. They compare FlashInfer's output with a
slow reference, also when a CUDA graph is replayed, and check that preparing a step doesn't
wait for the GPU.

### What we learned

- **Copying pages was the limit.** The gain grows with the number of cached tokens per step.
- **Long prompts cost little now:** going from 128 to 1024 tokens adds 5% per step with
  FlashInfer, and 58% with gather.

### Limits

- One run per case, on one GPU.
- Gather is 9 to 12% slower with 16 and 64 requests than in experiment 4. That could be the older
  torch or the rewritten attention code. We haven't separated the two. (Later: it was torch, see
  experiment 9.)
- The two don't generate the same tokens: 4 to 77% are equal. The prompts are random tokens, and
  after one different token the rest differs too. bfloat16 rounding looks like the cause. With
  four normal prompts, both write normal text, equal in two cases. In the other two, one of them
  leaves the float32 text (from a CPU, 80 tokens) and the other doesn't: gather once, FlashInfer once.

### Next

Compare both with vLLM.

### Reproduce

```bash
python modal_run.py bench --settings everything "flashinfer everything"   # $0.05
```

---

## 6. Our engine against vLLM (2026-12-31)

### Question

How close does our engine get to vLLM, and does the difference come from the attention kernel
or from the rest of the engine?

### What we built

`compare.py` runs every engine through the same Python loop: add requests as token ids, call
`step()`, note when each token arrives. No HTTP server.

| Engine | Attention kernel | Limits |
|---|---|---|
| gather | copy pages, then SDPA | ours |
| flashinfer | FlashInfer | ours |
| vllm | FlashAttention, its default on an A10 | ours |
| vllm-flashinfer | FlashInfer | ours |
| vllm-default | FlashAttention | vLLM's defaults |

"Ours" is 64 running requests, a token budget of 512, 65,536 tokens of KV cache, page size 64, no
prefix caching, one process. vLLM's defaults here are 256 requests, a budget of 8192, 171,520
tokens of KV cache, prefix caching, and scheduling in a second process.

### Setup

- NVIDIA A10, Qwen3-0.6B in bfloat16, greedy, vLLM 0.36.0, torch 2.14.0, FlashInfer 0.7.6.post1.
- Our engine with CUDA graphs, overlap and compile. vLLM with its own versions of all three.
- Random prompts, fixed output lengths. One warm-up run per case with other prompts, then one
  timed run. No graph was recorded and no request was preempted while timing ours.
- All at once: 200 requests, prompts of 32 to 1024 tokens, outputs of 32 to 256.

### Results

Decode step p50 in ms, 128 new tokens per request:

| Engine | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|
| gather | 4.60 | 7.29 | 42.10 | 82.80 |
| flashinfer | 3.97 | 4.15 | 8.56 | 14.40 |
| vllm | 3.68 | 3.86 | 8.05 | 13.38 |
| vllm-flashinfer | 3.60 | 3.78 | 7.96 | 12.94 |
| vllm-default | 3.68 | 3.88 | 8.07 | 13.35 |

200 requests at once:

| Engine | Output tokens/s | First token p50 | First token p99 | Time per token p50 |
|---|---|---|---|---|
| gather | 405 | 21.2 s | 55.9 s | 148.3 ms |
| flashinfer | 2900 | 3.5 s | 7.8 s | 18.8 ms |
| vllm | 2469 | 4.1 s | 9.6 s | 23.4 ms |
| vllm-flashinfer | 3020 | 3.4 s | 7.6 s | 18.2 ms |
| vllm-default | 3461 | 1.4 s | 2.5 s | 37.0 ms |

Time to the first token of a single request, in ms:

| Engine | 128 tokens | 1024 tokens |
|---|---|---|
| gather | 21.1 | 38.6 |
| flashinfer | 16.6 | 30.3 |
| vllm | 8.6 | 26.2 |
| vllm-flashinfer | 8.2 | 26.4 |
| vllm-default | 14.6 | 21.1 |

At least 95% of the requests start with the same token as with gather, in every case.

### What we learned

- **With the same kernel and limits, we are close to vLLM.** Our decode steps take 8 to 11% longer
  (0.4 ms with one request, 1.5 ms with 64), and throughput with 200 requests is 4% lower.
- **The kernel mattered more than the engine.** Going from gather to FlashInfer gives 7.2x the
  throughput with 200 requests. Going from there to vLLM with FlashInfer gives 4%.
- **FlashInfer beat FlashAttention inside vLLM** with 200 requests at once: 22% more throughput.
  With pure decode steps they are within 3%. So the gap is probably in steps that mix prefill and
  decode, but we haven't measured those apart. It also means that our engine beats vLLM's default
  kernel at our limits, by 17%.
- **vLLM's defaults trade speed per request for throughput.** They give 15% more tokens/s than
  vllm-flashinfer at our limits, and first tokens in less than half the time, but each request then
  gets its tokens half as fast.
- **Our largest gap is the first token of a short prompt:** 16.6 ms against 8.2 ms. We launch prefill
  kernels one by one, while vLLM uses piecewise CUDA graphs there too. That is the likely cause, not
  a measured one. Experiment 8 confirms it.

### Limits

- One timed run per case, on one GPU. Differences of a few percent, such as the 4%, may be noise.
- A small model, where the time around the GPU work counts more than it would with a large one.
- No requests arriving over time yet, and no HTTP server or detokenizing.
- The "same limits" are ours. They aren't tuned for either engine.
- Prefix caching can't help here, because random prompts share nothing.
- Peak GPU memory wasn't measured.

### Next

- Requests arriving over time (`--tests arrivals`), at rates below and near these throughputs.
- Find the 0.4 to 1.5 ms per decode step, and try a larger token budget.

### Reproduce

```bash
python modal_run.py compare   # $0.27, 12 minutes
```

---

## 7. Requests arriving over time (2026-12-31)

### Question

Experiment 6 ran everything at once. What does a user notice when requests arrive at random
moments, as on a server?

### Setup

- As in experiment 6, without gather: it can't keep up beyond about 3 requests per second.
- Requests arrive for 60 seconds, at random moments with a fixed average rate. Prompts are 32 to
  1024 tokens, outputs 32 to 256. All engines get the same requests at the same times.
- 113 requests at 2 per second, 491 at 8, 972 at 16. Our engine reached 2900 tokens/s in
  experiment 6, so that is a load of about 10, 40 and 80%.
- Peak GPU memory is what the driver reports, warm-up included.

### Results

Time to the first token in ms, p50 / p99:

| Engine | 2 per second | 8 per second | 16 per second |
|---|---|---|---|
| flashinfer | 31.8 / 49.3 | 33.0 / 70.3 | 41.7 / 87.7 |
| vllm | 23.9 / 38.8 | 25.4 / 49.9 | 46.7 / 124.0 |
| vllm-flashinfer | 25.0 / 41.2 | 27.2 / 58.1 | 40.0 / 84.9 |
| vllm-default | 22.9 / 35.7 | 27.4 / 51.5 | 46.3 / 87.3 |

Time per token after the first in ms, p50 / p99:

| Engine | 2 per second | 8 per second | 16 per second |
|---|---|---|---|
| flashinfer | 4.74 / 5.39 | 6.08 / 7.68 | 10.18 / 12.80 |
| vllm | 4.23 / 4.98 | 5.53 / 7.21 | 11.52 / 16.38 |
| vllm-flashinfer | 4.12 / 4.77 | 5.37 / 7.02 | 9.18 / 11.92 |
| vllm-default | 4.26 / 5.00 | 5.62 / 7.26 | 10.82 / 14.33 |

Peak GPU memory: flashinfer 9.4 GiB, vllm 9.3, vllm-flashinfer 9.8, vllm-default 21.2.

### What we learned

- **All four keep up at every rate,** so tokens/s only shows the load here (278, 1157 and 2272).
- **Same kernel, same limits:** our tokens come 11 to 15% slower than vLLM's, and the first one
  1.7 to 6.8 ms later (p50). At 16 per second the first token is nearly equal.
- **Under high load the kernel decides more than the engine.** At 16 per second our engine beats
  vLLM with FlashAttention, by 12% per token and by 36 ms in the p99 of the first token.
- **vLLM's larger default limits don't pay off here.** They matter when requests queue up.

### Limits

- One run per rate. At 2 per second, the p99 is about the slowest single request.
- Requests are only handed to the engine between two steps, for all engines.

### Reproduce

```bash
python modal_run.py compare --tests arrivals --engines flashinfer vllm vllm-flashinfer vllm-default   # $0.38
```

---

## 8. Where the gap to vLLM comes from (2026-12-31)

### Question

With the same kernel and limits, our decode steps take 0.3 to 1.5 ms longer than vLLM's, and the
first token of a short prompt takes twice as long. Why?

### Setup

`profile_engines.py` records every kernel the GPU runs during 40 decode steps and during one
prefill. "GPU busy" is the time in which at least one kernel ran. The wall time is measured
without the profiler. Limits, model and GPU as in experiment 6.

### Results

Decode steps, in ms:

| Workload | Engine | Wall | GPU busy | Kernels and copies |
|---|---|---|---|---|
| 1 x 128 | flashinfer | 3.92 | 3.93 | 564 |
| 1 x 128 | vllm-flashinfer | 3.61 | 3.62 | 361 |
| 64 x 512 | flashinfer | 14.38 | 15.06 | 704 |
| 64 x 512 | vllm-flashinfer | 12.98 | 13.60 | 390 |

Which kernels make the difference, in ms per step:

| Part | 1 x 128, ours | 1 x 128, vLLM | 64 x 512, ours | 64 x 512, vLLM |
|---|---|---|---|---|
| Matrix multiplications in the layers | 2.42 | 2.12 | 3.80 | 2.88 |
| FlashInfer attention | 0.32 | 0.32 | 9.50 | 9.38 |
| Writing K/V to the cache | 0.09 | 0.07 | 0.37 | 0.08 |

First token of one request, in ms:

| Prompt | Engine | Wall | GPU busy, with part of the next step |
|---|---|---|---|
| 128 tokens | flashinfer | 17.7 | 9.5 |
| 128 tokens | vllm-flashinfer | 9.1 | 8.3 |
| 1024 tokens | flashinfer | 35.3 | 29.9 |
| 1024 tokens | vllm-flashinfer | 29.1 | 28.7 |

Our CPU needs 0.87 ms to launch a decode step with one request and 1.30 ms with 64. The rest of
the step it waits for the GPU.

### What we learned

- **Decode is limited by the GPU, for both engines.** Faster Python would not help there, because
  overlap already hides it.
- **The decode gap is mostly extra matrix multiplications.** We do 7 per layer, vLLM 4: it
  computes Q, K and V with one merged matrix, and the MLP's gate and up projections with another.
  That is 0.29 of the 0.31 ms gap with one request, and 0.9 of 1.5 ms with 64.
- **Writing K/V is slower too:** 0.29 ms more per step with 64 requests. vLLM has its own kernel
  for it, we use `index_put`.
- **The first-token gap is launching.** During prefill our GPU is idle about half of the time,
  waiting for Python. vLLM replays piecewise CUDA graphs there. This was a guess in experiment 6.

### Limits

- One trace per case, in one process each.
- The traces of the first token also contain part of the next step, so their "GPU busy" is too high.
- The profiler makes launching slower. That is why we don't quote wall times from it.

### Next

- Merge the projections when loading the weights: small change, and it should close most of the
  decode gap.
- CUDA graphs for prefill, for the first token of short prompts.

### Reproduce

```bash
python modal_run.py profile   # $0.12
```

---

## 9. Gather on two versions of torch (2026-12-31)

### Question

In experiment 5, gather was 9 to 12% slower than in experiment 4. Was it the older torch, or our
rewrite that made the attention swappable?

### Setup

`bench.py` with gather, for commit `ee9105b` (before the rewrite) and for the current code. Each
combination ran twice, alternating, on an A10.

### Results

Decode p50 in ms with everything on, both runs:

| torch | Code | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|---|
| 2.14.0 | before | 4.61, 4.68 | 7.35, 7.46 | 42.69, 43.68 | 84.42, 85.32 |
| 2.14.0 | after | 4.67, 4.71 | 7.42, 7.49 | 43.43, 43.82 | 85.29, 85.53 |
| 2.16.0 | before | 4.65, 4.70 | 7.11, 7.16 | 38.96, 39.06 | 74.28, 74.52 |
| 2.16.0 | after | 4.69, 4.71 | 7.15, 7.18 | 39.09, 39.14 | 74.53, 74.62 |

### What we learned

- **It was torch.** With 16 and 64 requests, 2.14 is 10 to 15% slower than 2.16.
- **The rewrite costs about 1% or less.** Launching a step takes 0.07 to 0.13 ms longer, because the page
  table is now sent separately.
- FlashInfer hasn't been measured on torch 2.16. So its 5.1x and 5.8x over gather in
  experiment 5 hold for torch 2.14, and could be smaller on 2.16.

### Reproduce

```bash
mkdir old && git archive ee9105b | tar -x -C old
python modal_run.py torch214 && python modal_run.py torch216   # $0.31
```

---

## 10. Repeating the comparison (2026-12-31)

### Question

Experiment 6 timed everything once. Are differences of a few percent real?

### Setup

The fixed batches and the 200 requests at once, 9 runs per case: every engine was started 3 times,
in turn, with 3 runs each. Prompts differ between runs, lengths don't.

### Results

Median of 9 runs, with the lowest and highest:

| Engine | 200 requests, tokens/s | Step, 1 x 128 | Step, 1 x 1024 | Step, 16 x 1024 | Step, 64 x 512 |
|---|---|---|---|---|---|
| flashinfer | 2910 (2903-2935) | 3.94 (3.91-3.95) | 4.13 (4.10-4.14) | 8.44 (8.38-8.45) | 14.32 (14.21-14.34) |
| vllm | 2453 (2448-2467) | 3.68 (3.67-3.69) | 3.87 (3.86-3.87) | 8.12 (8.09-8.13) | 13.46 (13.33-13.51) |
| vllm-flashinfer | 2998 (2989-3006) | 3.60 (3.60-3.62) | 3.78 (3.78-3.79) | 8.00 (7.98-8.01) | 12.96 (12.94-12.98) |
| vllm-default | 3427 (3413-3437) | 3.69 (3.68-3.70) | 3.88 (3.86-3.90) | 8.13 (8.04-8.16) | 13.47 (13.39-13.55) |

First token of a 128-token prompt: flashinfer 16.0 ms (15.4-17.4), vllm-flashinfer 8.3 ms (7.9-9.9).

### What we learned

- **The gap to vLLM with the same kernel is real but small:** 3% less throughput, and decode steps
  that take 5 to 10% longer. No two ranges overlap.
- **Our lead over vLLM with FlashAttention is real too:** 19% more throughput at our limits.
- One run is enough for throughput and decode steps, within about 1%. The first token of a single
  request moves more, by 10% or so.

### Limits

- All 9 runs were on the same GPU. Another A10 could shift all engines together.

### Reproduce

```bash
python modal_run.py compare --engines flashinfer vllm vllm-flashinfer vllm-default --rounds 3 --repeats 3   # $0.44
```

---

## 11. Larger limits (2026-12-31)

### Question

vLLM's defaults gave more throughput than our limits: 64 running requests and 512 tokens per step.
Which of those limits costs us, and does our engine gain as much from raising them?

### Setup

As in experiment 10, but 3 runs per case in one process. Our engine and vLLM with FlashInfer both
get token budgets of 512 to 8192, with 64 running requests and 65,536 tokens of KV cache. In the last
case, both also get 256 running requests and 150,016 tokens of KV cache.

### Results

Tokens/s, median of 3:

| Budget | Running | 200 requests, ours | 200 requests, vLLM | 64 x 512, ours | 64 x 512, vLLM |
|---|---|---|---|---|---|
| 512 | 64 | 2909 | 3001 | 3018 | 3168 |
| 1024 | 64 | 2915 | 3116 | 3218 | 3516 |
| 2048 | 64 | 2908 | 3114 | 3287 | 3575 |
| 4096 | 64 | 2898 | 3103 | 3267 | 3556 |
| 8192 | 64 | 2903 | 3129 | 3295 | 3662 |
| 8192 | 256 | 3430 | 3652 | 3302 | 3661 |

First token in ms, ours, p50 / p99:

| Budget | Running | 200 requests | 64 x 512 |
|---|---|---|---|
| 512 | 64 | 3466 / 7811 | 560 / 1228 |
| 2048 | 64 | 3192 / 7779 | 380 / 731 |
| 8192 | 64 | 3264 / 7792 | 487 / 670 |
| 8192 | 256 | 1403 / 2538 | 484 / 666 |

Peak GPU memory of our engine: 9.4 to 9.6 GiB with 64 running requests, 18.9 with 256.

### What we learned

- **The number of running requests is what limits us with many requests.** Raising it, together
  with the budget and the KV cache, gives 18% more tokens/s, and first tokens in less than half the
  time. The price: each request gets its tokens half as fast (36.5 instead of 18.7 ms).
- **With those limits our engine is as fast as vLLM's defaults** (3430 and 3427 tokens/s, experiment
  10). vLLM with FlashInfer and the same limits is still ahead: our throughput is 6% lower.
- **A larger budget alone changes nothing with 200 requests** (within 0.4%), because they mostly wait
  for a free place. It does help a batch that starts together: 7 to 9% more tokens/s and
  first tokens up to 1.8x sooner with 64 x 512.
- **vLLM gains more from a larger budget than we do** (4% with 200 requests, 16% with 64 x 512).
  So the gap grows from 3% to about 7% and from 5% to 10%. We haven't looked into why.
- 2048 is a good budget: nearly all of the gain, and the best p50 of the first token.

### Limits

- 256 running requests was only tried with the large budget and cache, not on its own.

### Reproduce

```bash
python modal_run.py compare --repeats 3 --engines flashinfer:budget=2048 flashinfer:budget=8192,running=256,kv=150016
```

The full run had 12 engines and cost $0.45.

---

## 12. Real conversations (2026-12-31)

### Question

So far all prompts were random tokens of evenly spread lengths. Does the comparison hold for text
that people really wrote?

### Setup

- ShareGPT: the first question of a conversation, in Qwen's chat format, and an output as long as
  the original answer. Filtered as in vLLM's own benchmark. Median prompt 38 tokens, median output 248.
- 300 conversations at once, 3 runs with different conversations, the same ones for every engine.
- The outputs have a fixed length, so stop tokens are ignored.

### Results

Median of 3, with the lowest and highest for tokens/s:

| Engine | Tokens/s | First token p50 | Time per token p50 |
|---|---|---|---|
| flashinfer | 4656 (4646-4704) | 4.7 s | 11.3 ms |
| vllm | 4577 (4551-4586) | 4.8 s | 11.7 ms |
| vllm-flashinfer | 5139 (5131-5163) | 4.2 s | 10.2 ms |
| vllm-default | 6190 (5800-6214) | 0.5 s | 22.4 ms |

### What we learned

- **The order of the engines stays the same.** With the same kernel and limits, our throughput is 9% lower
  than vLLM's, and still 2% higher than vLLM's with FlashAttention.
- **The gap is larger than with random prompts (3%).** Prompts are short here, so attention takes
  less of each step. The extra matrix multiplications from experiment 8 then count for more. That fits, but we
  haven't profiled this case.
- **vLLM's defaults gain a lot here, 20%,** because 256 short requests fit at once.

### Limits

- Only our usual limits for our own engine, not the larger ones from experiment 11.

### Reproduce

```bash
python modal_run.py compare --tests sharegpt --repeats 3 --engines flashinfer vllm vllm-flashinfer vllm-default   # $0.21
```

---

## 13. A larger model (2026-12-31)

### Question

Qwen3-0.6B is so small that everything around the attention counts. Does our gap to vLLM shrink
when there is more GPU work per step?

### Setup

As in experiment 10, with Qwen3-4B and 2 runs per case in one process. Our usual limits.

### Results

Median of 2 runs, decode step p50 in ms:

| Engine | 1 x 128 | 1 x 1024 | 16 x 1024 | 64 x 512 |
|---|---|---|---|---|
| gather | 20.51 | 25.29 | 107.32 | 205.10 |
| flashinfer | 19.52 | 19.74 | 25.97 | 35.18 |
| vllm | 19.07 | 19.35 | 24.99 | 35.79 |
| vllm-flashinfer | 18.97 | 19.23 | 24.92 | 35.12 |
| vllm-default | 19.13 | 19.39 | 25.08 | 35.84 |

200 requests at once, and peak GPU memory:

| Engine | Tokens/s | First token p50 | Time per token p50 | Peak memory |
|---|---|---|---|---|
| gather | 153 | 58.0 s | 388.6 ms | 22.5 GiB |
| flashinfer | 824 | 13.5 s | 63.2 ms | 17.8 GiB |
| vllm | 652 | 17.1 s | 85.0 ms | 17.7 GiB |
| vllm-flashinfer | 828 | 13.5 s | 63.1 ms | 18.2 GiB |
| vllm-default | 829 | 8.5 s | 109.6 ms | 21.6 GiB |

First token of a 128-token prompt: flashinfer 27.2 ms, vllm-flashinfer 29.5 ms.

### What we learned

- **The gap nearly disappears.** Throughput with 200 requests is 0.5% lower than vLLM's with the same
  kernel and limits (3% with the 0.6B model), and the two ranges touch. Decode steps take 0 to
  4% longer (5 to 10% before).
- **The first token of a short prompt is no longer slower.** The GPU now takes longer over a prefill
  than Python needs to launch it.
- **vLLM's defaults don't help here:** the same throughput as at our limits. The model leaves less
  memory for the KV cache, so fewer requests fit at once.
- **FlashInfer against FlashAttention matters more:** 27% more throughput inside vLLM (22% before),
  and our engine is 26% ahead of vLLM with FlashAttention.
- **Gather nearly ran out of memory:** 22.5 GiB, on a GPU where vLLM sees 22.1 GiB as usable.

### Limits

- Only 2 runs per case.
- We didn't try larger limits with this model.

### Reproduce

```bash
python modal_run.py compare --model Qwen/Qwen3-4B --repeats 2   # $0.64
```

---

## 14. Merged projections, larger limits and graphs for prefill (2026-12-31)

### Question

Experiments 8 and 11 said where our gap to vLLM comes from. Does it close once we fix that?

### What we changed

- **Merged projections** (`model.py`): Q, K and V come from one matrix, and so do the two halves of
  the MLP. 4 matrix multiplications per layer instead of 7. They are merged when loading the weights.
- **Larger limits** as the engine's defaults: 2048 tokens per step and 256 running requests.
- **CUDA graphs for prefill** (`graphs.py`): a step with prefill chunks gets a graph for its number of
  requests and of new tokens, both padded. FlashInfer takes chunks of any length in it, and requests
  without tokens as padding. Only up to 512 tokens, and only with FlashInfer.
- **Prefix caching**, see experiment 15.
- Requests are now admitted only when there is budget to start them, not as soon as pages are free.

### Setup

- A10, bfloat16, versions as in experiment 6. "Before" is commit `41afbbf`, **with the new limits**.
- Limits for all but vllm-default: 2048 tokens, 256 requests, 150,016 tokens of KV cache with
  Qwen3-0.6B and 73,728 with Qwen3-4B. The larger model leaves no room for more.
- Prefix caching on, except before. The prompts here are random, so it finds nothing.
- Median of 3 runs with 0.6B and 2 with 4B, in one process per engine.

### Results

Qwen3-0.6B:

| | Before | Now | Now, no prefill graphs | vllm-flashinfer | vllm-default |
|---|---|---|---|---|---|
| First token, 1 x 128, ms | 17.50 | 6.30 | 15.31 | 9.07 | 15.76 |
| First token, 1 x 1024, ms | 21.74 | 21.15 | 21.22 | 20.90 | 21.65 |
| Decode step, 1 x 128, ms | 3.99 | 3.64 | 3.70 | 3.63 | 3.70 |
| Decode step, 1 x 1024, ms | 4.18 | 3.83 | 3.87 | 3.81 | 3.89 |
| Decode step, 16 x 1024, ms | 8.45 | 8.26 | 8.34 | 8.02 | 8.15 |
| Decode step, 64 x 512, ms | 14.37 | 13.28 | 13.36 | 13.04 | 13.54 |
| 200 requests at once, tokens/s | 3442 | 3463 | 3413 | 3592 | 3415 |

Qwen3-4B:

| | Before | Now | Now, no prefill graphs | vllm-flashinfer | vllm-default |
|---|---|---|---|---|---|
| First token, 1 x 128, ms | 27.21 | 26.19 | 27.94 | 29.56 | 29.71 |
| First token, 1 x 1024, ms | 127.80 | 122.29 | 125.35 | 126.89 | 128.82 |
| Decode step, 1 x 128, ms | 19.15 | 18.34 | 18.47 | 18.80 | 18.94 |
| Decode step, 1 x 1024, ms | 19.39 | 18.56 | 18.70 | 19.04 | 19.20 |
| Decode step, 16 x 1024, ms | 25.52 | 24.41 | 24.50 | 24.63 | 24.81 |
| Decode step, 64 x 512, ms | 34.54 | 33.87 | 34.11 | 34.75 | 35.37 |
| 200 requests at once, tokens/s | 941 | 960 | 947 | 983 | 864 |

The text of four normal prompts is the same as vLLM's, token for token.

### What we learned

- **Merging the projections closes most of the decode gap.** With 0.6B, a step is 2 to 9% shorter than
  before, and 0.3 to 3% longer than vLLM's. With 4B it is 1 to 3% shorter than vLLM's.
- **Prefill graphs make the first token of a short prompt 2.4x faster with 0.6B,** and faster than
  vLLM's. With 4B they save 6%, because there the GPU was hardly waiting. For 1024 tokens they do
  nothing with 0.6B, as expected: that step is above the 512 tokens.
- **Many requests at once hardly gained anything:** 0.6% with 0.6B, 2% with 4B. The gap to vLLM with
  the same kernel and limits is still 4% and 2%. We don't know yet what it is.
- The larger limits aren't measured again here. "Before" gets 3442 tokens/s with them, and got 2910
  with the old ones (experiment 10).

### Limits

- One process per engine, so differences of 1 to 2% may be chance. Runs in one process move by about 0.5%.
- Merged projections have no switch, so their share is what is left of "no prefill graphs" over
  before. The later admission is in there too.

### Next

- Profile a step with a large prefill in both engines. Writing K/V was 0.3 ms slower with 64 new
  tokens (experiment 8), and prefills write up to 2048.

### Reproduce

```bash
mkdir old && git archive 41afbbf | tar -x -C old   # the engine called previous
python modal_run.py compare --repeats 3 --tests fixed all-at-once prefix long-prefill --engines flashinfer previous flashinfer:cache=0 flashinfer:prefill_graphs=0 vllm-flashinfer vllm-default   # $0.54
# The same with --model Qwen/Qwen3-4B --limits kv=73728 --repeats 2, in two jobs of 3 engines   # $1.29
```

These commands also run experiments 15 and 16.

---

## 15. Prefix caching (2026-12-31)

### Question

How much does it save to keep the K/V of finished requests, for prompts that start the same?

### What we changed

`pages.py`: a full page stays in the cache until its space is needed, the one unused for the longest
time first. A page is found by its tokens and the page before it. A request takes the pages that match
the start of its prompt, and prefills only the rest. Pages can be shared while they are in use, and
even in the step that computes them, because each layer writes all K/V before its attention.

### Setup

As in experiment 14, with two new workloads:

- **Shared prompt:** 200 requests at once, all starting with the same 2048 tokens. Then 32 to 256
  tokens of their own, and 32 to 128 output tokens.
- **Chats:** 32 at once, 5 turns each, with a shared system prompt of 512 tokens. Every message
  contains the whole chat so far, with the engine's own answers.

### Results

Tokens/s, and p50 of the first token:

| Engine | Shared, 0.6B | Chats, 0.6B | Shared, 4B | Chats, 4B |
|---|---|---|---|---|
| Before | 791, 8576 ms | 1491, 70 ms | 197, 37531 ms | 442, 319 ms |
| Now, no caching | 776, 8763 ms | 1530, 68 ms | 199, 37137 ms | 453, 316 ms |
| **Now** | 3446, 534 ms | 2314, 31 ms | 1311, 2467 ms | 804, 89 ms |
| Now, no prefill graphs | 3369, 543 ms | 2368, 29 ms | 1295, 2517 ms | 820, 83 ms |
| vllm-flashinfer | 3487, 577 ms | 2419, 28 ms | 1343, 2375 ms | 811, 85 ms |
| vllm-default | 2646, 568 ms | 2083, 50 ms | 1124, 2673 ms | 712, 154 ms |

### What we learned

- **The largest gain of all we built:** 4.4x the throughput with a shared prompt and 1.5x with chats.
  With 4B 6.6x and 1.8x, because there a prompt costs more.
- **We reuse exactly as many tokens as vLLM:** 407,552 and 172,416, with every engine that caches.
- **It costs nothing when there is nothing to find.** All random workloads are as fast with it as
  without.
- **Against vLLM with the same kernel and limits** we are 1 to 2% behind with a shared prompt, and 4%
  (0.6B) and 1% (4B) with chats.
- **Prefill graphs make chats 2% slower.** Most of those steps are a few decodes and a short message,
  and are padded to a multiple of 64 tokens. That is the likely reason, not a measured one.

### Limits

- Nothing had to be thrown out of the cache for a while. A cache that is too small would show how
  good the order is in which pages are reused.
- Chats answer at once. Real people leave time for other requests to take the pages.

### Next

- Smaller steps for the padding of prefill graphs, or none for steps that are mostly decodes.

---

## 16. Long prompts (2026-12-31)

### Question

All prompts so far had at most 1024 tokens. What happens up to 32,768, and what do other requests
notice of such a prompt?

### Setup

As in experiment 14. One prompt of 4096 to 32,768 tokens; 8 of 8192; and one of 32,768 that arrives
while 16 requests are decoding. A "pause" is the longest time between two tokens of any request.

### Results

Seconds to the first token:

| Prompt | Before, 0.6B | Now, 0.6B | vllm-flashinfer | vllm-default | Before, 4B | Now, 4B | vllm-flashinfer | vllm-default |
|---|---|---|---|---|---|---|---|---|
| 4096 | 0.107 | 0.106 | 0.100 | 0.106 | 0.574 | 0.562 | 0.542 | 0.536 |
| 8192 | 0.276 | 0.275 | 0.263 | 0.262 | 1.31 | 1.29 | 1.25 | 1.24 |
| 16,384 | 0.789 | 0.784 | 0.761 | 0.833 | 3.20 | 3.15 | 3.08 | 3.32 |
| 32,768 | 2.51 | 2.49 | 2.46 | 3.10 | 8.71 | 8.61 | 8.51 | 10.49 |

Decode step after it, in ms:

| Prompt | Now, 0.6B | vllm-flashinfer | vllm-default | Now, 4B | vllm-flashinfer | vllm-default |
|---|---|---|---|---|---|---|
| 4096 | 4.64 | 4.63 | 4.91 | 19.65 | 20.14 | 20.55 |
| 32,768 | 11.21 | 11.16 | 11.47 | 28.08 | 28.55 | 28.92 |

| | Now, 0.6B | vllm-flashinfer | vllm-default | Now, 4B | vllm-flashinfer | vllm-default |
|---|---|---|---|---|---|---|
| 8 x 8192, first token p50, s | 1.62 | 1.51 | 1.66 | 6.95 | 6.68 | 7.68 |
| 32,768 while 16 decode, longest pause, s | 0.27 | 0.26 | 1.21 | 0.81 | 0.81 | 3.85 |

### What we learned

- **Our changes do little for long prompts** (1 to 2%): their time is attention and matrix
  multiplications on the GPU.
- **vLLM with the same kernel and limits is 1 to 7% faster at the first token,** and 7% (0.6B) and 4%
  (4B) with 8 prompts of 8192. The gap is largest for the shorter ones. As with 200 requests in
  experiment 14, it shows in steps with 2048 tokens.
- **Prompt tokens get more expensive with length:** 38,500 per second at 4096 and 13,100 at
  32,768 with 0.6B, as each one attends to all before it.
- **The token budget decides how long others wait.** vLLM's 8192 gives a pause of 1.21 s and 3.85 s,
  where 2048 gives 0.27 s and 0.81 s, in both engines. From 16,384 tokens on, its defaults are also
  slower at the first token. FlashAttention instead of FlashInfer may be a part of that.

### Limits

- Only one long prompt in the test with others, and no smaller budgets.

---

## 17. Long outputs (2026-12-31)

### Question

Outputs had at most a few hundred tokens so far. How do decode steps change over thousands?

### Setup

As in experiment 14, with prompts of 128 tokens: 1 request with 8192 output tokens, 16 with 4096, and
64 with 2048. Median of 2 runs with 0.6B, one run with 4B. 64 requests don't fit in the cache with 4B.

### Results

Tokens/s, and the median decode step in the first and in the last tenth of the run, in ms:

| Model | Engine | 1 x 8192 | 16 x 4096 | 64 x 2048 |
|---|---|---|---|---|
| 0.6B | Before | 203, 4.05 to 5.78 | 1274, 5.75 to 19.30 | 2777, 9.52 to 36.47 |
| 0.6B | **Now** | 217, 3.73 to 5.47 | 1304, 5.49 to 19.00 | 2923, 8.38 to 35.26 |
| 0.6B | vllm-flashinfer | 218, 3.70 to 5.46 | 1332, 5.30 to 18.70 | 2975, 8.23 to 34.73 |
| 0.6B | vllm-default | 209, 3.80 to 5.68 | 1318, 5.39 to 18.86 | 2899, 8.50 to 35.45 |
| 4B | Before | 49.0, 19.33 to 21.49 | 519, 22.12 to 39.37 | |
| 4B | **Now** | 51.0, 18.53 to 20.71 | 541, 20.93 to 38.09 | |
| 4B | vllm-flashinfer | 49.8, 18.97 to 21.18 | 536, 21.20 to 38.34 | |

### What we learned

- **We gain 2 to 7% over before with 0.6B, and are 0.3 to 2% behind vLLM** with the same kernel and
  limits.
- **Steps get slower as the context grows, in every engine:** with 0.6B 1.5x with one request, 3.5x
  with 16 and 4.2x with 64. Reading the cache then takes most of the step, so the projections matter less.
- No graph was recorded and no request was preempted while timing.
- **With 4B we gain 4%, and are 1 to 2% ahead of vLLM** with the same kernel and limits.

### Limits

- The outputs are what the model writes after random tokens. That doesn't change the work per step.

### Reproduce

```bash
python modal_run.py compare --repeats 2 --tests long-decode --engines flashinfer previous vllm-flashinfer vllm-default   # $0.67
python modal_run.py compare --model Qwen/Qwen3-4B --limits kv=73728 --tests long-decode --skip "64 x 128, 2048 out" --engines flashinfer previous vllm-flashinfer   # at most $0.79, with one restart by Modal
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
