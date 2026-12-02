# MiniServe

A small LLM inference and serving engine written from scratch in Python with Triton GPU
kernels. It has a paged KV cache, continuous batching and speculative decoding, and it is
benchmarked against vLLM on Qwen2.5.

> **Status:** work in progress. See [PROGRESS.md](PROGRESS.md). This README gets its
> results table only after the benchmarks in `bench/` have run, and every number in it
> will come from those scripts.

## Quickstart (dev, CPU)

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"
make check   # ruff + mypy + CPU-safe tests
```
