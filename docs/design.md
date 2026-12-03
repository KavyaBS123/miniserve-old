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
_(M5)_
