# MiniServe

A small LLM inference and serving engine written from scratch in Python with Triton GPU
kernels. It runs Qwen2.5 behind an OpenAI-compatible API, using a **paged KV cache**,
**continuous batching** with preemption, and **speculative decoding** with exact
rejection sampling, and it is benchmarked against vLLM on the same model, GPU and
workloads. No vLLM, HF `generate()` or library KV cache or scheduler is used in the
engine: the transformer forward pass, block manager, scheduler, sampler and spec decoder
are all here, in about 2,700 lines of Python and Triton, with about 1,500 lines of tests.

> **Status.** Correctness is verified on CPU, and the Triton kernels are verified on a T4
> GPU (see below). The benchmarks against vLLM are written and runnable in one command
> but **have not been run yet**. Until they are, this README has no
> performance numbers. See [PROGRESS.md](PROGRESS.md) and [docs/KAGGLE.md](docs/KAGGLE.md).

## Architecture

```mermaid
flowchart LR
    C[Client<br/>OpenAI API] -->|HTTP / SSE| API[FastAPI server<br/>server/api.py]
    API -->|generate / abort| AE[AsyncLLMEngine<br/>asyncio loop + per-request queues]
    AE -->|step in worker thread| E[LLMEngine.step]
    subgraph Engine
      E --> S[Scheduler<br/>FCFS, budgets, watermark,<br/>preempt-newest by recompute]
      S --> BM[Block manager<br/>BlockAllocator + BlockTable<br/>ref counts, CoW fork, truncate]
      E --> MR[Model runner<br/>flattened batch +<br/>AttentionMetadata]
      MR --> M[TransformerLM<br/>RMSNorm, RoPE, GQA, SwiGLU]
      M --> ATT{attention}
      ATT -->|prefill| SDPA[PyTorch SDPA]
      ATT -->|decode / verify| TK[Triton paged-attention<br/>+ K/V scatter kernels]
      TK --- KV[(Paged KV cache<br/>L x 2 x blocks x 16 x Hkv x D)]
      E --> SM[Sampler<br/>temp, top-k/p, penalty,<br/>per-request RNG]
      E --> SD[SpecDecoder<br/>draft model + own cache,<br/>1-pass verify, rejection sampling,<br/>ragged rollback]
    end
```

One engine step: **schedule** (admit waiting requests or decode the running ones,
preempting if out of blocks) → **apply copy-on-write block copies** → **one forward pass**
over all new tokens of all sequences (no padding) → **sample** → **append, detokenize,
check stop conditions, free finished sequences**. With speculative decoding, decode steps
become propose (draft, k steps) → verify (target, 1 pass over k+1 positions) → accept →
roll back both caches.

## Features

| Component | What it does | Where |
|---|---|---|
| Model | Qwen2/Llama decoder from scratch; safetensors loader; fused QKV and gate/up; honors `rope_theta`, GQA, QKV bias, tied embeddings | `engine/model.py`, `engine/weights.py` |
| Paged KV cache | `[L, 2, blocks, 16, Hkv, D]`, sized from free GPU memory; ref-counted allocator; per-sequence block tables with copy-on-write `fork` and `truncate` | `engine/kv_cache.py` |
| Triton kernels | Paged decode attention (grid batch x head, GQA, online softmax); K/V scatter; multi-query verify via a per-token view | `kernels/` |
| Continuous batching | Iteration-level FCFS scheduler with seq/token/block budgets, watermark, preemption by recompute | `engine/scheduler.py` |
| Sampler | Batched greedy, temperature, top-k, top-p, repetition penalty; per-request seeded RNG; stop tokens and strings | `engine/sampler.py` |
| Speculative decoding | Draft model with its own paged cache; one-pass verify; exact rejection sampling; ragged rollback | `engine/spec_decode.py` |
| Server | `/v1/completions`, `/v1/chat/completions` (SSE), `/v1/models`, `/health`, Prometheus `/metrics`; abort on disconnect | `server/api.py` |
| Benchmarks | Shared OpenAI client for MiniServe and vLLM, sweeps, Poisson load, ablations, plots, report, profiler | `bench/` |

## Quickstart

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
make check                      # ruff + mypy + CPU-safe tests

# One-command OpenAI-compatible server (CUDA if available, else CPU fp32)
make serve MODEL=Qwen/Qwen2.5-0.5B-Instruct
# or with speculative decoding:
python -m miniserve.server.api --model Qwen/Qwen2.5-1.5B-Instruct \
    --draft-model Qwen/Qwen2.5-0.5B-Instruct --num-speculative-tokens 4

curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
curl localhost:8000/metrics
```

Docker (Linux + NVIDIA GPU): `make docker-build && make docker-run`.
GPU tests and benchmarks on a free Kaggle T4: [docs/KAGGLE.md](docs/KAGGLE.md).

## Correctness (measured)

All of these were run; logs and commands are in [PROGRESS.md](PROGRESS.md).

| Check | Result | Where |
|---|---|---|
| Logits and greedy vs HF, Qwen2.5-0.5B-Instruct, CPU fp32, 20 prompts x 64 tokens, batched paged decode | max abs logit diff 7.6e-5; 20/20 greedy sequences identical | `tests/test_model_parity.py` |
| Block manager: 3 seeds x 1,000 random alloc/append/fork/truncate/free lifecycles | no leaks; ref counts checked after every op | `tests/test_kv_cache.py` |
| Batched == single-request outputs (greedy + 3 seeded sampling configs) | identical | `tests/test_engine.py` |
| Outputs under forced preemption | identical to no preemption | `tests/test_engine.py` |
| Scheduler stress: 5 seeds x 150 requests on a small cache | all finish, preemptions > 0, no leaks | `tests/test_scheduler.py` |
| Spec decode greedy == plain greedy, k in {1,2,4,6}, draft acceptance 0% to 100% | identical | `tests/test_spec_decode.py` |
| Spec decode on real checkpoints: Qwen2.5-1.5B target + 0.5B draft, 4 chat prompts x 48 tokens, CPU bf16 | greedy identical for k = 2/4/6; acceptance 80% / 65% / 59%; 2.6 / 3.6 / 4.5 tokens per step (CPU wall-clock not representative of GPU) | `bench/results/spec_check_*.json` |
| Spec decode output distribution (chi-square, p=0.001) and acceptance rate vs theory | pass; within 0.01 of the sum of min(p, q) | `tests/test_spec_decode.py` |
| Client disconnect on a real uvicorn server | request aborted, all blocks freed | `tests/test_server.py` |

CPU-safe suite: **79 tests pass** (also on GitHub Actions). On a **Kaggle Tesla T4**
(2026-12-05) the full suite passed, **128 tests including all 50 GPU tests**: Triton
kernels vs reference across head configs, block sizes and ragged lengths; multi-query
verify; spec decode on CUDA. fp16 HF parity: logits within 0.06 of HF for 0.5B and 1.5B,
with 2/20 greedy sequences per model diverging mid-generation. The near-tie check and a
strict fp32 GPU run are pending a rerun (see design.md, "fp16 parity tolerance").

## Results vs vLLM

**Not measured yet.** `scripts/kaggle_bench.sh` produces `docs/RESULTS.md` (tables
generated from `bench/results/summary.csv`) and `docs/figures/`. This section will hold
the summary table from that run (throughput vs concurrency, TTFT and TPOT percentiles,
fraction of vLLM throughput reached, ablations, spec-decode speedup and crossover batch
size). Nothing here will be estimated.

## Known tradeoffs and limitations

- **Single GPU only.** No tensor or pipeline parallelism, no multi-node.
- **No quantization** (fp16/bf16/fp32 only). On a T4, fp16 only, since it has no bf16.
- **Python scheduler and model runner.** Inputs are rebuilt from Python lists every step,
  and there are **no CUDA graphs**, so small-batch decode is likely bound by
  launch/CPU overhead (the profiler script will measure this).
- **Simple decode kernel.** Grid over (sequence, query head): with GQA each KV tile is
  re-read by every query head in its group, and a single long sequence gets low
  occupancy (no split-K / FlashDecoding). Spec verify reuses this kernel per query
  token, re-reading the shared prefix k+1 times.
- **Prefill and decode are separate steps** (no chunked prefill), so long prompts stall
  decoding for one step. Preemption recomputes instead of swapping to CPU.
- **No prefix caching**, so there's no shared-prefix workload (vLLM's is disabled to match).
- **Sampling:** `n=1` only; no logprobs, beam search, presence/frequency penalties or
  guided decoding. Detokenization re-decodes the full output each step (O(n²), small at
  these lengths).
- **Speculative decoding:** a fixed k for all sequences; draft and target run
  sequentially; it helps only while decode is memory-bound (small batches).
- **Docker image is untested** (no Docker or GPU on the dev machine, and Kaggle can't run Docker).

## Repository layout

```
miniserve/engine/   model, weights, attention metadata, kv_cache, sequence, scheduler,
                    sampler, spec_decode, engine (sync + async), tokenizer
miniserve/kernels/  paged_attention.py (Triton), cache_ops.py (Triton), reference.py (PyTorch)
miniserve/server/   api.py (FastAPI, OpenAI-compatible)
bench/              workloads, client, servers, vllm_runner, run_bench, spec_check,
                    profile_engine, plot, report, results/
tests/              unit + integration tests (GPU tests auto-skip without CUDA + Triton)
docs/               design.md (every design decision and why), RESULTS.md, RESUME.md, KAGGLE.md
scripts/            kaggle_gpu_check.sh, kaggle_bench.sh
```

Design decisions and their reasons: [docs/design.md](docs/design.md).
