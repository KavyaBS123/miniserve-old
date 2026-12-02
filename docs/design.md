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
_(M2)_

## Scheduler state machine
_(M3)_

## Paged-attention kernel
_(M2)_

## Speculative decoding: math and rollback
_(M5)_
