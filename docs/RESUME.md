# MiniServe: resume bullets, pitch, interview prep

Every number below is measured and traceable to a file. Placeholders like
**[TBD: …]** mark numbers that come only from the GPU benchmark (`scripts/kaggle_bench.sh`).
Fill them in from `docs/RESULTS.md` and **delete any bullet whose number you don't
have.** Never estimate.

## Resume bullets

- Built **MiniServe**, an LLM inference server written from scratch in Python with Triton
  kernels (~2,700 LOC, ~1,500 LOC of tests): a Qwen2/Llama transformer, a **paged KV cache**
  with ref-counted copy-on-write blocks, an **iteration-level continuous-batching scheduler**
  with preemption, and an **OpenAI-compatible streaming API**. Matched HuggingFace
  Qwen2.5-0.5B logits within **7.6e-5** and greedy output token-for-token on 20 prompts x 64 tokens.
- Implemented **speculative decoding** (Qwen2.5-0.5B draft → 1.5B target) with exact
  rejection sampling, single-pass k+1 verification over the paged cache, and ragged
  per-sequence rollback in both caches. Verified output **identical to greedy** for
  k = 2/4/6 (draft acceptance **80% / 65% / 59%**, **2.6 / 3.6 / 4.5 tokens per step**) and
  distribution-preserving via chi-square tests. GPU speedup: **[TBD: x at batch 1, k=__]**,
  break-even at **[TBD: batch size]**.
- Benchmarked against **vLLM** on a T4 with one shared async load generator (closed-loop
  and Poisson; TTFT/TPOT p50/p99). MiniServe reached **[TBD: __% of vLLM throughput]** at
  concurrency **[TBD]**. Paged caching gave **[TBD: x] throughput** over contiguous
  reservation, and continuous batching **[TBD: x]** over static batching. Profiling
  attributed the gap to **[TBD: e.g. __% GPU idle / launch overhead]**.
- Wrote **129 tests** (78 run in CI on CPU; 50 GPU tests for the Triton kernels and fp16
  parity; 1 real-checkpoint HF parity test), including a 3,000-lifecycle block-leak stress test, a preemption-invariance
  test, and a real-socket client-disconnect test. Caught and fixed a silent RoPE
  misconfiguration (`rope_theta` nested under `rope_parameters` in transformers 5.x configs).

## 60-second pitch

"I wanted to really understand how LLM serving engines like vLLM work, so I built one from
scratch: MiniServe. It serves Qwen2.5 through an OpenAI-compatible streaming API. The model
code is mine. The KV cache is paged: sequences own lists of 16-token blocks rather than
contiguous memory, with ref counts and copy-on-write, and a Triton kernel reads attention
straight out of those blocks with an online softmax. A continuous-batching scheduler admits
and retires requests every step and preempts the newest request when memory runs out. On top
of that I added speculative decoding: a 0.5B model drafts tokens, the 1.5B model checks them
all in one forward pass, and rejection sampling keeps the output distribution exactly the
target's. I tested correctness first: logits match HuggingFace to about 1e-4, and batched,
preempted and speculative outputs are all identical to the plain greedy path. Then I benchmarked
against vLLM on the same GPU [TBD: and reached __% of its throughput]. The gap comes mostly
from CUDA graphs, fused kernels and Python overhead, which I measured with ablations and a
profiler, and I have a concrete list of the next optimizations."

## 15 likely interview questions

**1. Why a paged KV cache instead of a contiguous one?**
A contiguous cache has to reserve `max_model_len` slots per request up front, because
you don't know the output length in advance. Most of that sits unused, which caps
concurrency. Paging allocates 16-token blocks on demand (`BlockTable.append_tokens`
allocates only at block boundaries), so waste is under one block per sequence and the freed
memory becomes extra batch slots. The `--reserve-full-context` ablation measures exactly this.

**2. How does the decode kernel find a token's K/V?**
Position `p` lives in physical block `block_table[p // 16]` at offset `p % 16`. The Triton
kernel (`kernels/paged_attention.py`) runs one program per (sequence, query head), maps the
query head to its KV head (`h // group` for GQA), and walks the block table one
`[16, head_dim]` tile at a time, masking the partial last block.

**3. What is online softmax and why use it?**
It keeps a running max `m`, running sum `l` and a weighted accumulator. When a new tile
raises the max, the old sum and accumulator are rescaled by `exp(m_old - m_new)`. That gives
an exact softmax in one pass without storing all `context_len` scores, so per-program memory
is O(block_size x head_dim) whatever the context length.

**4. What does "continuous batching" mean concretely in your code?**
`Scheduler.schedule()` runs every engine step. Sequences that finished in the previous step
have already freed their blocks (`Scheduler.finish`), and waiting requests are admitted as
soon as budgets allow. The batch never drains. `test_continuous_batching_joins_and_leaves_each_step`
checks that a new request joins while another is mid-generation.

**5. How do you handle running out of KV memory?**
During decode, if a sequence can't get a block, the scheduler preempts the most recently
admitted running sequence: it frees its blocks, sets `num_computed = 0`, and puts it at the
**front** of the waiting queue. It is later re-prefilled (recompute). Newest-first wastes the
least work, front-of-queue keeps FCFS order, and a test shows outputs are identical with and
without preemption.

**6. Why recompute instead of swapping to CPU?**
It's simpler (no host block pool, no PCIe transfer scheduling), and for short and medium
contexts re-prefill is cheap because prefill is compute-bound and batched. Swapping wins for
very long contexts. That tradeoff is documented in design.md.

**7. How is the batch represented for the model?**
All new tokens of all sequences are flattened into one `[T]` tensor with no padding, plus
`AttentionMetadata`: per-sequence `q_len` and `context_len`, block tables, and a per-token
`slot_mapping`. Prefill, decode and k+1-token verification all use the same representation.
Each layer writes K/V via `slot_mapping` first, so the cache is always the source of truth.

**8. Walk through one speculative decoding step.**
The draft proposes `d_1..d_k` autoregressively from its own paged cache. The target runs
**one** forward over `[t_{n-1}, d_1..d_k]` for `p_1..p_{k+1}`. Keep `d_i` while
`u < p_i(d_i)/q_i(d_i)`. At the first rejection, sample from `norm(max(0, p - q))`; if all are
accepted, take a bonus token from `p_{k+1}`. Then truncate both block tables to the accepted
length. It emits 1 to k+1 tokens per step.

**9. Why does rejection sampling preserve the target distribution?**
`P(emit x) = q(x)·min(1, p(x)/q(x)) + P(reject)·r(x)`, with `P(reject) = Σ max(0, q-p)` and
`r = max(0, p-q)/Σ max(0, p-q)`. Since `Σ max(0, q-p) = Σ max(0, p-q)`, this is
`min(p,q)(x) + max(0, p-q)(x) = p(x)`. I check it with a chi-square test, and the measured
acceptance rate matches `Σ min(p, q)` within 0.01.

**10. How does rollback work with ragged acceptance?**
Each sequence keeps its own accepted length `a`. The target cache is valid below position
`n+a` and the draft cache below `min(n+a, n+k-1)`. `BlockTable.truncate` frees whole blocks
past those points; stale slots inside a kept block get overwritten later. If all k are
accepted, the draft never saw `d_k`, so its next step feeds 2 tokens (q_len = 2), which the
general attention path handles.

**11. When does speculative decoding stop helping?**
At small batch, decode is memory-bandwidth-bound, so verifying k+1 tokens costs about the
same as decoding 1, and accepted tokens are nearly free. As batch size grows, the target
forward becomes compute-bound, so verify costs nearly k+1 times as much, while the draft's
cost and rejected tokens are pure overhead. The benchmark finds the crossover at **[TBD]**.
On CPU, which isn't memory-bound the same way, I measured a slowdown (0.27-0.34x), which
fits this explanation.

**12. Why is vLLM faster than MiniServe?**
CUDA graphs (I compare vLLM with `--enforce-eager` to isolate this), fused and better-tuned
kernels (fused norm, rotary, sampling, and a GQA-aware attention kernel), and much less
per-step Python work. My runner rebuilds tensors from Python lists every step. I also
profile the engine to measure GPU idle time. **[TBD: measured fraction and profile numbers.]**

**13. How did you make sure the model is correct?**
Parity against HF on 20 prompts: logits within 7.6e-5 in fp32, and identical 64-token greedy
continuations through batched paged decode. The tiny-model tests randomize QKV biases (Qwen
initializes them to zero) so the bias path is actually exercised. This caught a real bug:
transformers 5.x nests `rope_theta` under `rope_parameters`, my parser defaulted to 10000, and
outputs were correct at position 0 but drifted after that.

**14. How do you guarantee benchmark fairness and honesty?**
The same token-id prompts, fp16, context length, batch limit, memory share, greedy decoding
and `ignore_eos` (fixed output length) for both servers, with vLLM prefix caching off. One
client measures both through the same API. There's warmup, 3 runs with mean ± std, and raw
per-request data, the environment and a git hash in every file. The RESULTS.md tables are
generated from the CSV, never typed by hand.

**15. What would you build next?**
CUDA graphs for decode at fixed batch buckets; a GQA-aware split-K decode kernel; a tiled
multi-query verify kernel; persistent GPU-side block tables; chunked prefill; prefix caching
(hashing full blocks, which the ref-counted allocator already supports); adaptive k for
speculative decoding.
