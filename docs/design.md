# MiniServe — Design Notes

Each major decision has a short **Why**. Sections are filled in as milestones land.

## Repository layout

The importable code lives in a single package, `miniserve/` (`engine/`, `kernels/`,
`server/`), while `bench/`, `tests/` and `docs/` sit at the repo root.
**Why:** one installable package keeps imports unambiguous (`from miniserve.engine
import ...`) and lets `pip install -e .` work in Docker and CI; benchmarks and tests are
tooling around the package, not part of it, so they stay out of the wheel.

## Configuration from `config.json`

`ModelConfig` is parsed from the checkpoint's own `config.json` rather than hard-coded.
**Why:** Qwen2.5-0.5B and 1.5B differ in width, depth and tied embeddings, and
architecture details like QKV bias and `rope_theta=1e6` are exactly the things that
silently break parity if guessed; reading them makes the same code serve both models.

## CPU-testable by construction

GPU-only code (Triton kernels) sits behind `gpu_kernels_available()` with pure-PyTorch
reference implementations in `kernels/reference.py`; tests needing CUDA carry
`@pytest.mark.gpu` and auto-skip.
**Why:** the block manager, scheduler, sampler and spec-decode math are where most
bugs live, and they are device-independent; making them run on CPU means CI actually
exercises them on every push instead of only on a rented GPU.

## Model forward: flattened batch + attention metadata

The model takes all new tokens of all sequences as one flat `[T]` tensor (no padding)
plus an `AttentionMetadata` (per-sequence `q_len`, `context_len`, block table, and a
per-token `slot_mapping` into the paged cache). Every layer first writes its new K/V
into the cache via `slot_mapping`, then dispatches: pure prefill uses per-sequence
PyTorch SDPA on the fresh K/V; everything else (decode, spec-decode verify, chunked
prefill) reads K/V back from the paged cache.
**Why:** one representation covers prefill, decode and multi-token verification, so the
scheduler and spec decoder never need a second model API, and no compute is wasted on
padding tokens. Writing K/V before attending means the cache is always the single source
of truth for later steps.

## Fused projections at load time

Q/K/V weights (and biases) are concatenated into one `qkv_proj`, and gate/up into one
`gate_up_proj`, when the checkpoint is loaded.
**Why:** each layer then launches 2 input GEMMs instead of 5. Larger GEMMs use the GPU
better, and with small decode batches the number of kernel launches matters. The math
is identical up to floating-point summation order.

## Numerics chosen to match HF

RMSNorm computes its variance in fp32, the RoPE cos/sin tables are built in fp32 and
cast to the activation dtype, and logits are upcast to fp32 before sampling.
**Why:** correctness is defined as token-for-token greedy parity with HF, so the
reduction precision has to match where it matters. fp32 logits also keep softmax and
top-p stable in the sampler.

## fp16 parity tolerance

**fp32 (CPU or GPU):** logits within 2e-3 of HF and greedy sequences token-identical,
with no exceptions allowed. **fp16 (GPU):** logits within 0.15 of HF. A greedy divergence
is accepted only if it is a *near-tie*: at the first differing step, the two
candidate tokens' logits are within 0.15 of each other in **both** HF's and MiniServe's
output. Any other mismatch fails the test.
**Why:** fp16 has about 3 significant digits, so a logit near 30 is only resolved to
about 0.03, and the two implementations round differently (fused QKV GEMM vs three
GEMMs, Triton decode vs HF's SDPA, different summation orders). When the top two tokens
are closer than that, either can win, and after one flipped token the continuations
legitimately differ. Checking the margin in both models' logits, plus requiring exact
identity in fp32 on the same GPU kernels, separates rounding from real bugs.
The first Kaggle run (T4, 2026-12-05) found 2/20 divergences per model in fp16 (0.5B at
steps 20 and 28; 1.5B at steps 25 and 16) with max |dlogit| 0.059 / 0.051. That run
predates the near-tie check; the rerun records the margins.

## Lesson: `rope_theta` location (bug found in M1)

Configs written by transformers 5.x store `rope_theta` under `rope_parameters`, not at
the top level. The first parser fell back to 10000 and produced logits that were
correct at position 0 but drifted from position 1 onward. The parser now looks in all
known locations and *rejects* RoPE scaling types it does not implement (e.g. YaRN)
instead of silently ignoring them.
**Why:** RoPE mistakes are invisible at position 0 and on repeated tokens, which is why
parity is checked at every position over many steps, not only on the first logits.

## Block manager

`BlockAllocator` keeps a FIFO free list and a ref count per physical block.
`BlockTable` maps a sequence's logical blocks to physical ones:
- `append_tokens(n)` allocates only when a block boundary is crossed;
- `fork()` shares every block (ref count +1);
- appending into a *shared, partially filled* last block first copies it (copy-on-write)
  and returns `(src, dst)` pairs that the engine applies to the GPU cache with `copy_blocks`;
- `truncate(n)` frees whole blocks past token `n` (speculative-decoding rollback).

Every mutation is all-or-nothing: the table checks `blocks_needed()` against the free count
*before* touching anything, so `OutOfBlocksError` leaves no half-allocated state.
**Why:** paging bounds waste to under one block per sequence (vs. reserving `max_model_len`
per request in a contiguous cache). Ref counts make fork/beam/prefix sharing cheap, and the
all-or-nothing contract keeps the scheduler's preemption logic simple: on failure it can
preempt and retry without undoing anything. A leak test runs 1,000 random lifecycles and
checks the ref-count invariants after every operation.

The block table stays in Python (lists) and is turned into a padded `int32` tensor once per
step. **Why:** the scheduler needs cheap mutation and the kernel needs a dense array, so
the conversion happens once at the boundary between them.

## KV cache sizing

After the weights load, one dummy prefill of `max_num_batched_tokens` measures peak
activation memory. The KV cache then gets `total * gpu_memory_utilization - peak`, divided by
`2 * layers * block_size * kv_heads * head_dim * dtype_bytes` per block.
**Why:** a measured peak adapts to the model, dtype and batch budget automatically. The
`1 - utilization` slack covers the CUDA context and fragmentation, which torch's allocator
counters can't see.

## Scheduler state machine

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (prefill step)
    RUNNING --> RUNNING: decode step
    RUNNING --> PREEMPTED: out of blocks, newest first
    PREEMPTED --> RUNNING: re-admitted, recompute prompt+output
    RUNNING --> FINISHED: eos / max_tokens / stop string
    WAITING --> FINISHED: abort
    RUNNING --> FINISHED: abort
```

Every `step()` calls `schedule()` once (iteration-level scheduling). Finished sequences free
their blocks immediately, and waiting requests can join on the very next step.
- **Admission (FCFS):** admit from the head of the queue while `max_num_seqs`,
  `max_num_batched_tokens` and `free_blocks - needed >= watermark` all hold. Stop at the
  first request that doesn't fit (no skipping ahead), so a large request can't be starved
  by a stream of small ones.
- **Prefill and decode run as separate steps.** If anything was admitted, the step is a
  prefill of exactly those sequences; otherwise every running sequence decodes one token.
- **Preemption by recompute:** if a decoding sequence needs a block and none is free, the
  *most recently admitted* running sequence is evicted (blocks freed, `num_computed = 0`)
  and pushed to the *front* of the waiting queue.
**Why:** prefill-first keeps time-to-first-token low and is simple to reason about.
Chunked prefill mixed with decode is the known improvement for decode latency. Evicting
the newest sequence throws away the least work. Recompute instead of swapping to CPU
avoids a host-memory pool and PCIe copies; for short contexts, re-prefilling is cheap
because prefill is compute-bound and batched. Requeueing at the front keeps FCFS, so
preempted requests can't starve. The scheduler also refuses configurations that could
livelock (`max_num_batched_tokens < max_model_len`, or a cache smaller than one
full-length sequence).

**Invariant:** after every step, `num_computed == len(seq) - 1`. The newest sampled
token's K/V is written by the *next* forward pass, so one representation (q_len =
`len - num_computed`) covers fresh prefill, recompute after preemption, and decode.

## Sampler

Batched over `[B, V]`: repetition penalty (HF semantics), temperature, top-k and top-p via
one shared descending sort, softmax, then inverse-CDF sampling with **one uniform draw
per row from that request's own `torch.Generator`**. Greedy rows bypass sampling (argmax).
**Why:** per-request generators make a seeded request reproducible no matter what else
is in the batch (tested). Inverse-CDF needs only one random number per row, so the
per-sequence Python work is a single scalar draw. `Sampler.probs()` returns the exact
distribution a token is drawn from, which speculative decoding reuses for its
acceptance test.

## Async engine

`AsyncLLMEngine` runs `LLMEngine.step()` in a worker thread (`asyncio.to_thread`) and
delivers each `RequestOutput` to a per-request `asyncio.Queue`. New requests and aborts
are staged in lists and applied by the loop *between* steps.
**Why:** the engine is never touched by two threads at once, so no locks are needed, and
the event loop stays responsive (accepting connections, streaming SSE) while the GPU
runs; PyTorch releases the GIL inside kernels. When a client disconnects, its stream
generator is closed, which stages an abort, and its blocks are freed before the next step.

## Detokenization and stop strings

After each token, the full output is re-decoded; text ending in an incomplete UTF-8
character (`\ufffd`) is held back until the next token. Stop strings are searched only
in the newly added tail, and the output is truncated before the match.
**Why:** re-decoding is simple and always correct for byte-level BPE. The cost is
O(n^2) per request, negligible at these lengths and listed among the Python overheads
in RESULTS.md.

## Server (OpenAI-compatible)

FastAPI app over `AsyncLLMEngine`: `/v1/completions` and `/v1/chat/completions` (SSE
streaming with one event per generated token, final usage chunk, `[DONE]`), `/v1/models`,
`/health`, and Prometheus-format `/metrics`. The first output is pulled before the response
starts, so invalid requests (prompt too long, etc.) return HTTP 400 instead of a stream
that breaks halfway. vLLM-style extensions `top_k`, `repetition_penalty` and `ignore_eos`
are accepted. Benchmarks need `ignore_eos` to fix output lengths for both servers.
**Why:** speaking the OpenAI protocol means one load generator and any standard client
can drive both MiniServe and vLLM, which is what makes the comparison fair. Closing the
engine stream in a `finally` when Starlette cancels a disconnected stream aborts the
request right away, so abandoned requests don't keep holding KV blocks (tested against
a real uvicorn server).

## Paged-attention kernel (Triton)

Decode kernel grid = `(num_seqs, num_query_heads)`. Each program loads its query vector,
maps `kv_head = q_head // group` (GQA), walks the sequence's block table one
`[block_size, head_dim]` tile at a time (masking positions past `context_len` in the last
block), and keeps an online-softmax running max, sum and accumulator in fp32. It never
materializes the full score vector, so memory per program is O(block_size * head_dim)
regardless of context length. A second kernel (`cache_ops.py`, grid `(tokens, kv_heads)`)
scatters new K and V into their slots in one launch and accepts strided K/V straight
from the fused QKV split.
**Why this shape:** it is the simplest correct paged kernel and maps one-to-one onto the
math, which makes it easy to explain and to test against the reference. Known costs: with
GQA each KV tile is re-read by `group` programs, and a single long sequence occupies
only `num_heads` programs (low occupancy at batch 1). Grouping queries per KV head and
splitting long contexts (FlashDecoding) are the next optimizations.

Prefill uses PyTorch SDPA (FlashAttention or memory-efficient backends where the GPU
supports them) on the fresh K/V instead of a custom kernel. **Why:** prefill is
compute-bound and well served by existing fused kernels. The paged layout matters for
decode, where K/V must be read back from scattered blocks.

`MINISERVE_ATTN_BACKEND=reference` forces the PyTorch path. **Why:** it gives the
paged vs. reference ablation and a fallback for debugging, with no code changes.

## Speculative decoding: math and rollback

**Setup.** The draft model (Qwen2.5-0.5B) has its own paged cache, allocator and block
table per sequence, with the same block size and block count as the target. A draft
table never holds more tokens than its target table, so the draft allocator cannot run
out first. Prefill steps run the draft over the same prompt tokens. On decode steps the
scheduler reserves `k` lookahead slots per sequence in the target cache.

**One step** for a sequence of length `n` (target cache holds positions `0..n-2`):
1. *Propose:* `k` autoregressive draft steps, sampling `d_i ~ q_i` (same temperature,
   top-k, top-p and penalties as the request).
2. *Verify:* **one** target forward over `[t_{n-1}, d_1..d_k]` (q_len = k+1) gives
   `p_1..p_{k+1}`. Repetition penalties are applied per position using the history
   up to that position.
3. *Accept:* keep `d_i` while `u_i < p_i(d_i) / q_i(d_i)`, giving an accepted prefix of
   length `a`. Then draw one more token from `norm(max(0, p_{a+1} - q_{a+1}))`, defining
   `q_{k+1} = 0` so that with `a = k` this becomes the bonus sample from `p_{k+1}`. The
   step emits `a + 1` tokens.
4. *Rollback (ragged):* the target cache is valid below position `n+a`, the draft cache
   below `min(n+a, n+k-1)`. Both block tables are `truncate`d, which frees whole blocks.
   When all `k` are accepted the draft is one token behind (it never saw `d_k`), so on
   its next step it gets q_len = 2. The general multi-query path handles this.

**Why it's exact:** for any token `x`, P(emit x at this position) = `q(x)·min(1, p(x)/q(x))
+ P(reject)·r(x)`, where `r = norm(max(0, p-q))` and `P(reject) = Σ max(0, q-p)`. That
works
out to `min(q,p)(x) + max(0, p-q)(x) = p(x)`. The output distribution is the target's,
whatever the draft. A bad draft only costs speed. Greedy is the one-hot special case:
accept iff `d_i = argmax p_i`.

**Verified by:**
- greedy spec output is token-identical to plain greedy for k ∈ {1,2,4,6}, with an
  identical draft (100% acceptance), a perturbed draft (52-78%, ragged), an unrelated
  draft (~0%), and under forced preemption;
- a chi-square test that the 1st and 2nd emitted tokens follow `p_1` and `p_2` on a toy
  problem (including a token the draft proposes but the target never emits);
- the acceptance rate equals its theoretical value `Σ min(p, q)`;
- leak checks on both allocators after rollback.

**Verify attention without a new kernel:** the multi-query batch is recast as one row
per query token (that token's sequence block table, context = position + 1) and run
through the decode kernel. **Why:** this needs no new Triton code, and the expansion is
checked on CPU against the multi-query reference. Cost: the k+1 rows re-read the shared
prefix, so verify does (k+1)x the K/V reads of a decode step. A tiled multi-query kernel
that loads each K/V block once for all k+1 queries is a next optimization.

**Why recompute the draft instead of sharing the target's cache?** They are different
models with different K/V, so they can't share a cache. Separate allocators keep draft
memory accounting independent. The cache budget is split between them in proportion to
bytes per block.

**Known limits:** a fixed `k` for every sequence (no adaptive k); draft and target run
sequentially (no overlap); spec runs only on decode steps. With large batches the
target forward stops being memory-bound, so verifying k+1 tokens costs nearly k+1 times
as much compute, and the speedup disappears. M6 measures where that crossover is.

## Benchmark methodology

- **Same work for both servers:** prompts are sent as token-id lists (identical tokens), with
  `temperature=0` and `ignore_eos=True`, so every request generates exactly `max_tokens`
  on both servers. Same model, fp16, `max_model_len=2048`, `max_num_seqs=64`,
  `gpu_memory_utilization=0.85`; vLLM prefix caching off (MiniServe has none).
- **One client:** `bench/client.py` streams over the OpenAI API for both. TTFT = first
  chunk; TPOT = (E2E - TTFT) / (tokens - 1) using the server-reported token count
  (correct even when a chunk carries several spec-decoded tokens); ITL = gap between chunks.
- **Load:** closed loop at concurrency 1/4/16/64 (N = max(16, 4 x C) requests) plus
  open-loop Poisson arrivals. Warmup requests are discarded, then 3 runs, reported as mean ± std.
- **Workloads:** fixed 128/128 random-token prompts; ShareGPT (vLLM-style filtering), or a
  documented lognormal fallback if it can't be downloaded; natural chat prompts for
  speculative decoding, since random-token prompts produce unnatural text and would
  understate draft acceptance.
- **Ablations** are server flags, so they go through the same harness:
  `--attn-backend reference` (PyTorch gather attention instead of the Triton paged
  kernel), `--reserve-full-context` (contiguous-cache memory behavior: every request
  reserves max_model_len), `--static-batching` (no joining mid-batch), and
  `--draft-model ... --num-speculative-tokens k`. vLLM also runs with
  `--enforce-eager` to isolate the effect of CUDA graphs.
- **Provenance:** every result file records GPU, driver/CUDA, torch, triton, transformers,
  vLLM versions, git hash and a `git_dirty` flag. `docs/RESULTS.md` tables are generated
  from `summary.csv` by `bench/report.py`, never typed by hand.
