"""Profile MiniServe's engine in-process with torch.profiler.

Runs one decode-heavy batch (default: 16 requests x 128 prompt tokens x 128 output
tokens) and writes:
  bench/results/profile_<time>_<git>.txt   top ops by GPU time + engine-phase breakdown
  bench/results/profile_<time>_<git>.trace.json (Chrome trace; gitignored)

  python -m bench.profile_engine --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from bench.workloads import fixed
from miniserve.config import CacheConfig, EngineConfig, SchedulerConfig
from miniserve.engine.engine import LLMEngine
from miniserve.engine.sequence import SamplingParams
from miniserve.utils import env_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--in-len", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument("--out", default="bench/results")
    args = ap.parse_args()
    cuda = torch.cuda.is_available()
    cfg = EngineConfig(
        model=args.model,
        device="cuda" if cuda else "cpu",
        dtype="float16" if cuda else "float32",
        cache=CacheConfig(num_blocks=None if cuda else 512),
        scheduler=SchedulerConfig(max_model_len=1024, max_num_batched_tokens=4096),
    )
    engine = LLMEngine.from_config(cfg)
    reqs = fixed(args.batch, args.in_len, args.out_len, seed=0)
    params = SamplingParams(temperature=0, max_tokens=args.out_len, ignore_eos=True)
    engine.generate([r.prompt_ids for r in fixed(4, 32, 8, seed=1)], params)  # warmup

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    t0 = time.perf_counter()
    with profile(activities=acts, record_shapes=False) as prof:
        engine.generate([r.prompt_ids for r in reqs], params)
        if cuda:
            torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    sort_key = "cuda_time_total" if cuda else "cpu_time_total"
    events = prof.key_averages()
    # key_averages() has two rows per record_function label (a CPU range and a GPU-side
    # range), and both kernels and the aten ops that launch them carry self device time, so
    # summing every row's device time double-counts. Count only real GPU kernel events.
    phases = {
        e.key: e
        for e in events
        if e.key.startswith("miniserve.") and e.device_type == DeviceType.CPU
    }
    gpu_total_us = (
        sum(
            e.device_time_total
            for e in prof.events()
            if e.device_type == DeviceType.CUDA and not e.name.startswith("miniserve.")
        )
        if cuda
        else 0.0
    )
    lines = [
        f"env: {env_info()}",
        f"workload: batch {args.batch}, {args.in_len} in / {args.out_len} out, greedy",
        f"wall time (profiled): {wall:.2f} s, steps: {engine.num_steps}, "
        f"output tok/s: {args.batch * args.out_len / wall:.1f}",
        f"sum of GPU kernel time: {gpu_total_us / 1e6:.2f} s "
        f"({gpu_total_us / 1e6 / wall:.0%} of profiled wall time; the rest is GPU idle = "
        f"CPU/launch overhead, inflated by the profiler's own per-op cost)"
        if cuda
        else "no CUDA: CPU-only profile",
        "",
        "engine phases (CPU wall time inside each labeled region):",
    ]
    for k, e in sorted(phases.items(), key=lambda kv: -kv[1].cpu_time_total):
        lines.append(f"  {k:28s} {e.cpu_time_total / 1e6:8.2f} s  calls={e.count}")
    lines += ["", events.table(sort_by=sort_key, row_limit=30)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.strftime('%Y%m%dT%H%M%S')}_{env_info()['git_hash']}"
    (out / f"profile_{stamp}.txt").write_text("\n".join(lines))
    prof.export_chrome_trace(str(out / f"profile_{stamp}.trace.json"))
    print("\n".join(lines[: 12 + len(phases)]))
    print("saved", out / f"profile_{stamp}.txt")


if __name__ == "__main__":
    main()
