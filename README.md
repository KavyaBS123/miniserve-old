# MiniServe

A small LLM inference and serving engine written from scratch in Python with Triton GPU
kernels. It has a paged KV cache, continuous batching and speculative decoding, and it is
benchmarked against vLLM on Qwen2.5.

> **Status:** work in progress. See [PROGRESS.md](PROGRESS.md). This README gets its
> results table only after the benchmarks in `bench/` have run, and every number in it
> will come from those scripts.

## Quickstart

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
make check                      # ruff + mypy + CPU-safe tests

# One-command OpenAI-compatible server (CUDA if available, else CPU fp32)
make serve MODEL=Qwen/Qwen2.5-0.5B-Instruct
# or: python -m miniserve.server.api --model Qwen/Qwen2.5-1.5B-Instruct --port 8000

curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
curl localhost:8000/metrics
```

Docker (Linux + NVIDIA GPU): `make docker-build && make docker-run`.
Running the GPU tests on a free Kaggle T4: see [docs/KAGGLE.md](docs/KAGGLE.md).
