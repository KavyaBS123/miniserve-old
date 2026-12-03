# MiniServe — Progress Log

Resume point for anyone (human or agent) picking this up after a reset.
Update after every milestone: **Done / In progress / Next / Known issues**.

## Environment notes (important)

- **Dev machine:** Apple M1 (macOS), no CUDA, no Triton. Python 3.11 venv in `.venv/`
  (system Python is 3.9, below the 3.10 floor).
- **Consequence:** everything that does not strictly need CUDA is written to run on CPU
  (model forward via the PyTorch reference attention path, block manager, scheduler,
  sampler, spec-decode logic, server with a tiny model). Triton kernels, HF-parity on
  the 1.5B model in fp16, and all vLLM benchmarks are marked `@pytest.mark.gpu` / live
  in `bench/` and **have not been run until a CUDA GPU is available**.
- **Target GPU (decided 2026-12-02): Kaggle Notebooks, NVIDIA T4 16 GB, fp16** (free tier).
  Implications: no bf16, no FlashAttention-2 for vLLM (it uses its T4-compatible backend),
  no Docker on the GPU box (Dockerfile kept but untested on GPU). Benchmarks are written
  as single scripts that launch each server as a subprocess so one notebook cell runs them.
  Plan: build M1-M5 on CPU; use Kaggle for (a) kernel + fp16 parity checks, (b) M6 benches.

## Milestone plan

| ID | Milestone | Status |
|----|-----------|--------|
| M0 | Skeleton, packaging, CI, test harness, docs scaffolding | ✅ done |
| M1 | Model (RMSNorm/RoPE/GQA/SwiGLU, safetensors loader) + HF parity tests | ✅ done (CPU fp32; fp16 GPU pending) |
| M2 | Paged KV cache: BlockAllocator, BlockTable (CoW fork), Triton decode kernel + reference | ✅ CPU parts done; ⏳ GPU kernel tests not yet run |
| M3 | Sampler, scheduler (continuous batching, preemption), sync + async engine | ✅ done (CPU) |
| M4 | OpenAI-compatible FastAPI server (SSE streaming, /metrics), Docker | ⏭ next |
| M5 | Speculative decoding (draft cache, multi-query verify, rejection sampling, rollback) | ☐ |
| M6 | Benchmarks vs vLLM + ablations + profile (GPU required) | ☐ |
| M7 | README, design.md, RESULTS.md, RESUME.md | ☐ |

## Done

### M0 — skeleton
- Package `miniserve/` (engine, kernels, server subpackages), `bench/`, `tests/`, `docs/`.
- `miniserve/config.py`: `ModelConfig.from_dict/from_file` reads HF `config.json`
  (GQA head counts, `rope_theta`, `tie_word_embeddings`, QKV bias implied by `qwen2`
  or explicit `attention_bias`, eos list). Engine/cache/scheduler/spec configs.
- `miniserve/utils.py`: `gpu_kernels_available()`, `env_info()` (attached to bench results).
- `tests/conftest.py`: auto-skips `@pytest.mark.gpu` tests without CUDA+Triton.
- `pyproject.toml` (ruff, mypy, pytest markers), `Makefile`, `Dockerfile` (CUDA image),
  `.github/workflows/ci.yml` (ruff + mypy + CPU tests on CPU-only torch).

### M1 — model + HF parity
- `engine/model.py`: `TransformerLM` (RMSNorm, rotate-half RoPE with fp32 tables, GQA,
  QKV bias, SwiGLU, tied/untied head). Built on the meta device, weights assigned in place.
- `engine/weights.py`: safetensors loader; fuses QKV(+bias) and gate/up at load time.
- `engine/attention.py`: flattened batch + `AttentionMetadata` (q_lens, context_lens, block
  tables, slot_mapping). Prefill uses per-sequence SDPA; decode, verify and chunked
  prefill use the paged path (PyTorch reference for now; Triton comes in M2).
- `kernels/reference.py`: `write_kv_reference`, `paged_attention_reference` (multi-query,
  causal over paged cache, fp32), `prefill_attention_sdpa`.
- **Bug found and fixed:** transformers 5.x nests `rope_theta` in `rope_parameters`, and the
  parser had defaulted to 10000. Now handled, and unsupported RoPE scaling raises an error.
- **Evidence (run 2026-12-02, M1 CPU):**
  - `pytest -m "not slow"`: 11 passed. Tiny random Qwen2 models, tied and untied, with
    randomized QKV bias, block_size 4, 6 prompts of length 1-40, 24 greedy tokens: logits
    within 1e-4 and greedy identical. The chunked multi-query path equals prefill.
  - `pytest -m slow` (Qwen2.5-0.5B-Instruct, CPU fp32, 20 fixed prompts, 64-token greedy,
    batched paged decode): `max|dlogit|=7.582e-05`, `greedy_mismatches=[]`, 1 passed (264 s).
  - Not yet run: fp16 on CUDA (Kaggle T4), and the 1.5B model.

### M2 — paged KV cache + Triton kernels
- `engine/kv_cache.py`: `BlockAllocator` (FIFO free list, ref counts, double-free detection),
  `BlockTable` (boundary-only allocation, `fork` with copy-on-write, `truncate` for spec
  rollback, all-or-nothing `OutOfBlocksError`), `copy_blocks`, `bytes_per_block`,
  `profile_num_blocks` (dummy prefill measures peak activations; rest of
  `total*util` goes to blocks).
- `kernels/paged_attention.py`: Triton decode kernel, grid (batch, q_head), GQA mapping,
  online softmax, masked last block, non-power-of-2 head_dim via padded BLOCK_D.
- `kernels/cache_ops.py`: Triton K/V scatter (one launch for K and V, strided input OK).
- `engine/attention.py`: uses Triton on CUDA when available; `MINISERVE_ATTN_BACKEND=reference`
  forces the PyTorch path (used for the ablation).
- `scripts/kaggle_gpu_check.sh` + `docs/KAGGLE.md` + `make kaggle-zip`: one command on Kaggle
  runs all GPU tests and fp16 parity (0.5B and 1.5B) and saves logs to `bench/results/`.
- **Evidence (2026-12-02, Mac CPU):** `pytest -m "not slow"`: 22 passed, 46 skipped (GPU).
  The leak stress test (3 seeds x 1,000 lifecycles, invariants checked after every op) passes,
  and out-of-blocks raises with state unchanged.
- **NOT yet run (needs Kaggle):** the 46 GPU tests (kernel vs reference over 5 head
  configs x 2 block sizes x 4 seeds; cache write; Triton vs reference end-to-end greedy;
  memory profiling) and fp16 HF parity. **The Triton code has never been compiled.**
  Expect possible first-run fixes.

### M3 — sampler, continuous batching, async engine
- `engine/sequence.py`: SamplingParams (validated), Sequence (WAITING/RUNNING/PREEMPTED/
  FINISHED, finish reasons with OpenAI mapping, timing for TTFT).
- `engine/sampler.py`: batched penalty/temperature/top-k/top-p, per-request seeded
  inverse-CDF sampling, `probs()` for spec decode.
- `engine/scheduler.py`: FCFS admission with seq/token/block+watermark budgets, separate
  prefill and decode steps, preempt-newest by recompute, requeue at front.
- `engine/engine.py`: LLMEngine (model runner, CoW copies, detokenization, stop
  strings, stats) + AsyncLLMEngine (worker-thread steps, per-request queues, abort on
  disconnect). `engine/tokenizer.py`: HF tokenizer and chat template only.
- **Bug found by tests:** admission counted new sequences twice against max_num_seqs.
- **Evidence (2026-12-03, Mac CPU):** `pytest -m "not slow"`: 49 passed, 46 skipped (GPU).
  Includes: batched == single-request outputs for greedy and 3 seeded sampling configs;
  outputs unchanged under forced preemption; scheduler stress test (5 seeds x 150
  requests, preemptions > 0, all finish, no leaks); chi-square sampling test; repetition
  penalty == HF's processor; async engine with 6 concurrent streams + a disconnect.
  Manual run: Qwen2.5-0.5B-Instruct via LLMEngine + chat template, 2 prompts, greedy,
  tokens identical to HF and EOS stop (script not kept; the parity test covers the same).

## In progress
- —

## Next (M4)
1. `server/api.py`: FastAPI app, POST /v1/completions and /v1/chat/completions (stream via
   SSE + non-stream), GET /v1/models, /health, /metrics; CLI `python -m miniserve.server.api`.
2. Tests with the tiny model + httpx (CPU): stream/non-stream shapes, disconnect aborts.
3. Quickstart in README; Dockerfile already present (GPU-only, untested on Kaggle).
- **User action whenever convenient:** run `scripts/kaggle_gpu_check.sh` on Kaggle (see
  docs/KAGGLE.md) and share the log. That validates M1 fp16 and M2 kernels.

## Known issues / decisions pending
- 1.5B target + 0.5B draft must be confirmed to fit on T4 16 GB with a useful KV cache.
- vLLM version to be pinned in `bench/requirements-vllm.txt` at M6: must support T4 (sm75)
  and Kaggle's CUDA/torch.
