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

## Block manager
_(M2)_

## Scheduler state machine
_(M3)_

## Paged-attention kernel
_(M2)_

## Speculative decoding: math and rollback
_(M5)_
