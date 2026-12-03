# Results: MiniServe vs vLLM

> **Status: not yet measured.** Everything below the "Generated" marker is written by
> `python -m bench.report` from `bench/results/summary.csv`, which
> `scripts/kaggle_bench.sh` produces on a GPU. Until that run happens there are **no numbers
> here**, on purpose. The analysis sections list what each measurement is meant to show,
> and they get written after the data exists.

## Setup

- Hardware: Kaggle Notebook, 1x NVIDIA Tesla T4 (16 GB, compute capability 7.5), fp16.
- Target model: Qwen/Qwen2.5-1.5B-Instruct. Draft model (spec decoding): Qwen/Qwen2.5-0.5B-Instruct.
- Baseline: vLLM pinned in `bench/requirements-vllm.txt` (0.9.2, V0 engine on T4).
- Both servers: fp16, `max_model_len=2048`, `max_num_seqs=64`,
  `gpu_memory_utilization=0.85`, greedy, `ignore_eos=True`, identical token-id prompts.
  vLLM prefix caching is disabled.
- Methodology details: [design.md → Benchmark methodology](design.md#benchmark-methodology).
- Reproduce: `bash scripts/kaggle_bench.sh`, then `python -m bench.plot && python -m bench.report`.

## Figures

Written to `docs/figures/` by `bench/plot.py`:
`throughput_fixed.png`, `throughput_sharegpt.png`, `latency_c16_*.png`,
`ablation_MiniServe_ablations.png`, `spec_speedup.png`.

## Data

<!-- BEGIN GENERATED -->
_No benchmark data yet. Run `scripts/kaggle_bench.sh` on a GPU._
<!-- END GENERATED -->

## Analysis (to be written from the data)

### Where the time goes (profile)
From `bench/results/profile_*.txt`: GPU kernel time as a share of wall time, the split
between engine phases (`miniserve.schedule`, `model_step`, `sample`, `spec_step`), and the
top kernels. Question to answer: at small batch, is decode bound by GPU work or by
CPU and launch overhead?

### Why vLLM is faster (expected causes; each must be confirmed or ruled out by the data)
- **CUDA graphs:** vLLM replays whole decode steps as one graph. Compare
  `vllm` vs `vllm_eager` to size this effect directly.
- **Fused, tuned kernels:** fused RMSNorm+residual, fused rotary, a paged-attention kernel
  that shares KV loads across a GQA group and splits long contexts, and fused sampling.
  MiniServe launches separate PyTorch ops for each.
- **CPU-side overhead:** MiniServe rebuilds input tensors and block tables from Python
  lists every step and re-detokenizes outputs; vLLM's input preparation is more optimized.
- **Scheduler:** vLLM supports chunked prefill (when enabled) and overlaps more work.

### Ablations
- Paged Triton kernel vs PyTorch gather attention (`mini_reference_attn`).
- Paged vs contiguous-style reservation (`mini_contiguous`): expected to limit
  concurrency at high load, since every request reserves `max_model_len` slots.
- Continuous vs static batching (`mini_static`).

### Speculative decoding
Acceptance rate and speedup per k at concurrency 1/4/16/64, and the concurrency at which
spec decoding stops helping (verify cost grows with batch size once decode is no longer
memory-bound).

### Fraction of vLLM throughput reached
Taken from the "Fraction of vLLM throughput reached" table above.

## Next optimizations (concrete)
1. CUDA graphs for decode steps at fixed batch-size buckets (pad to a bucket).
2. A GQA-aware decode kernel: one program per (sequence, KV head) processing all of
   that head's query heads, so each K/V tile is loaded once instead of `group` times.
   Add split-K across context chunks (FlashDecoding) for long contexts at small batch.
3. A tiled multi-query verify kernel that loads each K/V block once for all k+1 queries.
4. Persistent GPU-side block tables and slot mappings updated incrementally instead of
   rebuilt from Python lists each step; incremental detokenization.
5. Chunked prefill mixed with decode, to bound inter-token latency during long prompts.
6. Fused RMSNorm + residual add and fused RoPE + K/V-cache write kernels.
7. Adaptive k for speculative decoding (shrink k as batch size or rejection rate grows).
