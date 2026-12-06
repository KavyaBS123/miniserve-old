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
| M4 | OpenAI-compatible FastAPI server (SSE streaming, /metrics), Docker | ✅ done (Docker untested) |
| M5 | Speculative decoding (draft cache, multi-query verify, rejection sampling, rollback) | ✅ done (CPU) |
| M6 | Benchmarks vs vLLM + ablations + profile (GPU required) | 🟡 harness done; ⏳ needs Kaggle run |
| M7 | README, design.md, RESULTS.md, RESUME.md | ✅ done, except GPU numbers (placeholders marked) |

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

### M4 — server
- `server/api.py`: /v1/completions, /v1/chat/completions (SSE + non-stream, usage, chat
  template), /v1/models, /health, /metrics (Prometheus text: queue depth, running, KV
  blocks/utilization, preemptions, tokens/s over 10 s, spec acceptance rate once M5 lands).
  Extensions: top_k, repetition_penalty, ignore_eos. CLI: `python -m miniserve.server.api`.
- Engine: sliding-window tokens/s, spec counters; CPU default cache size (4 x max_model_len).
- **Evidence (2026-12-03, Mac CPU):** `pytest -m "not slow"`: 58 passed, 46 skipped.
  Server tests: SSE format, streamed text == non-stream == engine output, chat role/deltas,
  seeded reproducibility, 400/422 errors, 8 concurrent requests, and a **real uvicorn
  server** where the client hangs up after 3 events: the request is aborted and all
  blocks are freed. Manual smoke test: `python -m miniserve.server.api --model
  Qwen/Qwen2.5-0.5B-Instruct` on CPU answered a chat request correctly, and
  streaming and /metrics worked.
- Dockerfile not built (no Docker or GPU here; Kaggle can't run Docker). Marked untested.

### M5 — speculative decoding
- `engine/spec_decode.py`: `SpecDecoder` (draft model, own allocator and paged cache,
  prefill mirroring, k-step proposal with per-request sampling params), one-pass
  k+1 target verify, `rejection_sample` (vectorized: min(1, p/q), residual, bonus via
  q_{k+1}=0), ragged rollback via `BlockTable.truncate` on both caches.
- Scheduler `num_lookahead_slots` (=k); `_release` frees draft tables too; preemption
  resets draft state. Engine: multi-token `_process_tokens` (max_tokens/stop/eos cut
  inside an accepted run), spec stats in /metrics (acceptance rate, tokens per step).
- Multi-query attention on GPU: `AttentionMetadata.per_token_view()` runs verify and
  draft catch-up through the existing Triton decode kernel, one row per query token.
- `bench/spec_check.py`: real-checkpoint greedy identity + acceptance per k -> JSON.
- **Evidence (2026-12-03, Mac CPU):** `pytest -m "not slow"`: 76 passed, 50 skipped.
  Greedy spec == plain greedy for k in {1,2,4,6} x {identical, perturbed (acceptance
  0.78/0.70/0.59/0.52), unrelated} drafts; with preemption + mixed sampling params; no
  leaks in either allocator; max_tokens exact when a step overshoots; chi-square on
  1st/2nd emitted tokens (k=1,3); acceptance == sum(min(p, q)) within 0.01.
- **NOT yet run:** 4 new GPU tests (Triton multi-query verify; spec on CUDA fp16).

### M6 (part 1) — benchmark harness (numbers still pending a GPU run)
- `bench/workloads.py` (fixed, ShareGPT with documented synthetic fallback, chat prompts),
  `bench/client.py` (shared async OpenAI streaming client; closed loop + Poisson; TTFT/TPOT/
  ITL/E2E percentiles), `bench/servers.py` (server subprocess, nvidia-smi peak memory and
  /metrics KV-usage polling), `bench/vllm_runner.py` + `bench/requirements-vllm.txt`
  (vllm==0.9.2 for T4 V0 fallback), `bench/run_bench.py` (warmup, 3 runs, mean ± std,
  raw JSON + summary.csv, per-level spec acceptance/preemption deltas), `bench/plot.py`,
  `bench/report.py` (RESULTS.md tables from CSV), `bench/profile_engine.py` (torch profiler,
  engine-phase breakdown), `scripts/kaggle_bench.sh` (everything, QUICK=1 smoke mode).
- Engine: ablation flags `--static-batching`, `--reserve-full-context` (BlockTable.reserve),
  `--attn-backend reference`; profiler labels; spec counters in /metrics.
- **Evidence (2026-12-03, Mac CPU):** full pipeline run end to end through the real server CLI
  on a tiny random-weight checkpoint (real Qwen tokenizer) with spec decoding on: 3
  workloads x concurrency {1,4} + Poisson, 2 runs, 0 failures; JSON/CSV/plots/report
  generated. These tiny-model numbers are plumbing checks only and are NOT results
  (not committed). `pytest -m "not slow"`: 78 passed, 50 skipped.

### M5 addendum — real checkpoints
- `python -m bench.spec_check --device cpu --dtype bfloat16 --ks 2 4 6 --num-prompts 4
  --max-tokens 48` (Qwen2.5-1.5B-Instruct + 0.5B draft, Mac CPU): greedy identical for
  all k; acceptance 0.804 / 0.650 / 0.591; tokens per step 2.61 / 3.60 / 4.55; wall-clock
  speedup 0.27-0.34x (CPU, not representative). File:
  `bench/results/spec_check_20261203T202235_75f069b.json` (see its `provenance_note`: code
  == 261e2b8 for every engine file; the hash was recorded at save time; fixed so env is now
  captured at start).

### M7 — docs
- README (pitch, mermaid architecture, features, quickstart, measured correctness table,
  limitations), docs/RESULTS.md (setup, generated-data markers, analysis plan, next
  optimizations; **no numbers until the GPU run**), docs/RESUME.md (bullets with
  measured numbers + marked [TBD] placeholders, 60 s pitch, 15 Q&As), design.md complete.

### First Kaggle GPU run (2026-12-05, `scripts/kaggle_gpu_check.sh` @ 9f91899)
Env: Tesla T4 (driver 580.178.04), Python 3.13.16, torch 2.11.0+cu130, Triton 3.6.0,
transformers 5.20.2. Source: log pasted by the user (file
`bench/results/gpu_check_20261205T130543Z_9f91899.log` stayed on Kaggle).
- **128 passed** (all 50 GPU tests: Triton decode kernel vs reference over 5 head configs x
  2 block sizes x 4 seeds, K/V write incl. strided input, multi-query per-token view,
  Triton vs reference end-to-end greedy, memory profiling, spec decode on CUDA) + CPU suite.
- **fp16 HF parity:** logits within tolerance (0.5B max|dlogit| 5.859e-02, 1.5B 5.127e-02;
  atol 0.15), but greedy diverged on 2/20 prompts per model (0.5B: prompt 6 @ step 20,
  prompt 19 @ 28; 1.5B: prompt 9 @ 25, prompt 16 @ 16), so the test **failed** as written.
- Response: the test now accepts a divergence only if it is a near-tie in both models
  (margins recorded), and the GPU check adds a strict fp32 run on CUDA (must be identical).
  Verified on CPU fp32: 20/20 identical. **Needs a Kaggle rerun.**

### First Kaggle benchmark run (2026-12-05, `QUICK=1 scripts/kaggle_bench.sh` @ f71fc41)
From the log the user pasted; raw JSON / summary.csv / figures are still on Kaggle (not committed).
Quick mode = 1 run per point (spec rows: 3 runs), so no error bars yet.
- MiniServe, fixed 512/512-ish workload: c=1 31.0 tok/s (TPOT p50 32.1 ms); c=16 414.8 tok/s
  (TPOT 35.2 ms). Chat c=16: 437-441 tok/s over 3 runs.
- Triton vs PyTorch reference attention: c=16 414.8 vs 63.1 tok/s (TPOT 35 vs 252 ms).
- Spec decoding (chat, c=1): plain 30.8 tok/s; k=2 23.0, k=4 20.0, k=6 16.6 (all slower).
  Offline spec_check: greedy identical, acceptance 69/56/45 %, speedup 0.92/0.76/0.62x.
- Failed: `mini_contiguous`, `mini_static`, `vllm_eager` (argparse rejected a lone
  `--server-args "--flag"`; fixed with `--server-args=...`), and all vLLM runs (vLLM 0.9.2
  requires Python < 3.13, Kaggle has 3.13; fixed by installing vLLM into a separate
  Python 3.12 venv via uv, `VLLM_PYTHON`).
- Profiler headline "91% GPU busy" was wrong (summed device time over annotation rows and
  aten ops as well as kernels). The torch table's own total is 2.90 s of kernel time in
  13.46 s profiled wall. Fixed to count only kernel events; needs a rerun.

## Definition of Done (as of 2026-12-03)

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Greedy parity with HF on fixed prompt set | ✅ CPU fp32 / 🟡 GPU: logits OK, 2/20 fp16 divergences, near-tie check pending rerun | `test_real_checkpoint_parity`: 0.5B, 20 prompts x 64 tokens, max dlogit 7.6e-5, 0 mismatches. fp16 + 1.5B run in `kaggle_gpu_check.sh` |
| 2 | Triton kernel matches reference; no block leaks | ✅ | `tests/test_kernels.py`: all GPU tests passed on Kaggle T4 (2026-12-05); `test_stress_no_leaks` 3x1,000 lifecycles pass |
| 3 | Continuous batching with preemption; batched == single | ✅ (CPU) | `test_batched_equals_single_request`, `test_preemption_does_not_change_outputs`, scheduler stress test. The GPU variant runs in the Kaggle check (`test_spec_decode_greedy_on_cuda_matches_plain`, Triton vs reference) |
| 4 | Spec decode greedy-identical, distribution-preserving, rollback verified | ✅ (CPU, incl. real 1.5B/0.5B) | `tests/test_spec_decode.py` (17 tests), `spec_check_*.json` |
| 5 | OpenAI-compatible streaming server from one command / Docker | ✅ server / ⏳ Docker | `make serve`; `tests/test_server.py`; manual 0.5B smoke test. Docker image never built |
| 6 | Reproducible benchmark vs vLLM with plots, raw data, ablations | 🟡 harness ✅ / numbers ⏳ | `bench/`, `scripts/kaggle_bench.sh`; pipeline verified on CPU; no GPU numbers |
| 7 | README, design.md, RESULTS.md, RESUME.md with honest limitations | 🟡 | All written; GPU numbers are [TBD] placeholders |
| 8 | CI green on CPU-safe tests | ✅ | GitHub Actions passing since the CI fix (`gh run list`) |

## In progress
- —

## Next (to close items 1, 2, 6, 7)
1. **User:** on Kaggle run `scripts/kaggle_gpu_check.sh`, then `QUICK=1 scripts/kaggle_bench.sh`,
   then the full `scripts/kaggle_bench.sh` (docs/KAGGLE.md). Bring back bench/results/,
   docs/figures/, docs/RESULTS.md, or paste the failures.
2. Then: fix whatever the first Triton compile exposes; write the RESULTS.md analysis from
   the data and profile; fill the [TBD]s in README/RESUME.md from RESULTS.md; tick the DoD.

## Known issues / decisions pending
- 1.5B target + 0.5B draft must be confirmed to fit on T4 16 GB with a useful KV cache.
- vLLM version to be pinned in `bench/requirements-vllm.txt` at M6: must support T4 (sm75)
  and Kaggle's CUDA/torch.
