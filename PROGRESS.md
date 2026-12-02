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
- **Target GPU:** not yet specified by the user (spec placeholder unfilled). Bench
  scripts record hardware automatically, so no numbers depend on this choice.

## Milestone plan

| ID | Milestone | Status |
|----|-----------|--------|
| M0 | Skeleton, packaging, CI, test harness, docs scaffolding | ✅ done |
| M1 | Model (RMSNorm/RoPE/GQA/SwiGLU, safetensors loader) + HF parity tests | ⏭ next |
| M2 | Paged KV cache: BlockAllocator, BlockTable (CoW fork), Triton decode kernel + reference | ☐ |
| M3 | Sampler, scheduler (continuous batching, preemption), sync + async engine | ☐ |
| M4 | OpenAI-compatible FastAPI server (SSE streaming, /metrics), Docker | ☐ |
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

## In progress
- —

## Next (M1)
1. `engine/weights.py`: safetensors loading (single + sharded index), name mapping, tied head.
2. `engine/model.py`: modules + prefill path (SDPA) and a reference decode path over
   the paged cache; RoPE with `rope_theta`.
3. `tests/test_model_parity.py`: tiny random Qwen2 config vs HF `Qwen2ForCausalLM` on CPU
   (fp32, runs in CI); real 0.5B/1.5B parity on 20 prompts + 64-token greedy (`slow`/`gpu`).

## Known issues / decisions pending
- Target GPU unknown → model size choice (1.5B target / 0.5B draft vs fallback) deferred.
- vLLM version to be pinned in `bench/requirements-vllm.txt` at M6, matched to the GPU's CUDA.
