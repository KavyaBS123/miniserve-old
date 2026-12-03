"""Run one server configuration through the benchmark sweep.

  python -m bench.run_bench --server miniserve --tag paged_triton
  python -m bench.run_bench --server vllm --tag vllm
  python -m bench.run_bench --server miniserve --tag spec_k4 --workloads chat \
      --server-args "--draft-model Qwen/Qwen2.5-0.5B-Instruct --num-speculative-tokens 4"

For each workload x load level: warm up (discarded), then `--runs` measured runs.
Writes bench/results/<tag>_<time>_<git>.json (config, env, versions, per-run summaries
and raw per-request data) and appends one row per (workload, load) to
bench/results/summary.csv with mean and std over runs.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import shlex
import statistics
import time
from pathlib import Path
from typing import Any

from bench import workloads
from bench.client import raw, run_closed_loop, run_poisson, summarize
from bench.servers import Poller, ServerProcess, miniserve_cmd
from bench.vllm_runner import installed_version, vllm_cmd
from miniserve.utils import env_info

KEY_METRICS = [
    "output_throughput",
    "request_throughput",
    "ttft_ms_p50",
    "ttft_ms_p99",
    "tpot_ms_p50",
    "tpot_ms_p99",
    "itl_ms_p50",
    "itl_ms_p99",
    "e2e_ms_p50",
    "e2e_ms_p99",
]


def server_counters(base_url: str) -> dict[str, float]:
    """MiniServe's cumulative counters from /metrics (empty for vLLM)."""
    import re

    import httpx

    try:
        text = httpx.get(f"{base_url}/metrics", timeout=5).text
    except Exception:
        return {}
    out = {}
    for key in (
        "spec_proposed_tokens",
        "spec_accepted_tokens",
        "num_preemptions",
        "total_generated_tokens",
    ):
        m = re.search(rf"^miniserve_{key}\s+([0-9.eE+-]+)", text, re.MULTILINE)
        if m:
            out[key] = float(m.group(1))
    return out


EXTRA_METRICS = ["peak_gpu_mem_mib", "peak_kv_usage", "spec_acceptance_rate", "num_preemptions"]


def build_workload(name: str, n: int, args: argparse.Namespace, tokenizer: Any, seed: int):
    if name == "fixed":
        return workloads.fixed(
            n, args.in_len, args.out_len, seed=seed
        ), f"fixed {args.in_len}/{args.out_len}"
    if name == "sharegpt":
        reqs, src = workloads.sharegpt(
            n, tokenizer, args.max_model_len, seed=seed, path=args.sharegpt_path
        )
        if args.max_out:
            for r in reqs:
                r.max_tokens = min(r.max_tokens, args.max_out)
        return reqs, src
    if name == "chat":
        reqs = workloads.chat_prompts(n, tokenizer, seed=seed)
        for r in reqs:
            r.max_tokens = args.out_len
        return reqs, f"chat prompts, {args.out_len} output tokens"
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", choices=["miniserve", "vllm"], required=True)
    ap.add_argument("--tag", required=True, help="name of this configuration (e.g. vllm_eager)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument(
        "--url", default=None, help="use an already-running server instead of launching"
    )
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--workloads", nargs="+", default=["fixed", "sharegpt"])
    ap.add_argument("--concurrency", type=int, nargs="*", default=[1, 4, 16, 64])
    ap.add_argument("--poisson-rates", type=float, nargs="*", default=[])
    ap.add_argument(
        "--requests-per-level", type=int, default=0, help="0 = max(16, 4 x concurrency)"
    )
    ap.add_argument("--poisson-requests", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--in-len", type=int, default=128)
    ap.add_argument("--out-len", type=int, default=128)
    ap.add_argument(
        "--max-out", type=int, default=0, help="cap ShareGPT output lengths (0 = no cap)"
    )
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--server-args", default="", help="extra CLI args for the server")
    ap.add_argument("--sharegpt-path", default=None)
    ap.add_argument("--out", default="bench/results")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from miniserve.engine.tokenizer import Tokenizer

    tokenizer = Tokenizer(AutoTokenizer.from_pretrained(args.model))
    out_dir = Path(args.out)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    env = env_info()
    extra = shlex.split(args.server_args)
    if args.server == "miniserve":
        cmd = miniserve_cmd(
            args.model,
            args.port,
            args.max_model_len,
            args.max_num_seqs,
            args.gpu_memory_utilization,
            extra,
        )
    else:
        cmd = vllm_cmd(
            args.model,
            args.port,
            args.max_model_len,
            args.max_num_seqs,
            args.gpu_memory_utilization,
            extra=extra,
        )
        env["vllm"] = installed_version()

    record: dict[str, Any] = {
        "tag": args.tag,
        "server": args.server,
        "env": env,
        "config": vars(args),
        "server_cmd": cmd,
        "levels": [],
    }

    def bench_all(base_url: str) -> None:
        url = f"{base_url}/v1/completions"
        for wl in args.workloads:
            levels: list[tuple[str, float]] = [("concurrency", c) for c in args.concurrency]
            levels += [("poisson_rate", r) for r in args.poisson_rates]
            for mode, level in levels:
                n = (
                    args.poisson_requests
                    if mode == "poisson_rate"
                    else args.requests_per_level or max(16, 4 * int(level))
                )
                warm, _ = build_workload(wl, args.warmup, args, tokenizer, seed=999)
                if mode == "concurrency":
                    asyncio.run(run_closed_loop(url, args.model, warm, int(level)))
                else:
                    asyncio.run(run_closed_loop(url, args.model, warm, 4))
                runs = []
                for run in range(args.runs):
                    reqs, source = build_workload(wl, n, args, tokenizer, seed=run)
                    before = server_counters(base_url)
                    with Poller(base_url) as poller:
                        if mode == "concurrency":
                            results, dur = asyncio.run(
                                run_closed_loop(url, args.model, reqs, int(level))
                            )
                        else:
                            results, dur = asyncio.run(
                                run_poisson(url, args.model, reqs, level, seed=run)
                            )
                    s = summarize(results, dur) | poller.summary()
                    after = server_counters(base_url)
                    delta = {k: after[k] - before.get(k, 0.0) for k in after}
                    if delta.get("spec_proposed_tokens"):
                        s["spec_acceptance_rate"] = (
                            delta["spec_accepted_tokens"] / delta["spec_proposed_tokens"]
                        )
                    if "num_preemptions" in delta:
                        s["num_preemptions"] = delta["num_preemptions"]
                    runs.append({"summary": s, "raw": raw(results)})
                    print(
                        f"[{args.tag}] {wl} {mode}={level} run {run}: "
                        f"{s['output_throughput']:.1f} tok/s, TTFT p50 {s['ttft_ms_p50']:.0f} ms, "
                        f"TPOT p50 {s['tpot_ms_p50']:.1f} ms, failed {s['num_failed']}",
                        flush=True,
                    )
                agg = {}
                for k in runs[0]["summary"]:
                    vals = [
                        r["summary"][k]
                        for r in runs
                        if isinstance(r["summary"].get(k), (int, float))
                    ]
                    if vals and len(vals) == len(runs):
                        agg[k] = {
                            "mean": statistics.fmean(vals),
                            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                        }
                record["levels"].append(
                    {
                        "workload": wl,
                        "workload_source": source,
                        "mode": mode,
                        "level": level,
                        "num_requests": n,
                        "runs": runs,
                        "agg": agg,
                    }
                )
                _append_csv(out_dir / "summary.csv", args, env, wl, source, mode, level, agg)
                _save(out_dir, args.tag, stamp, env, record)

    if args.url:
        bench_all(args.url)
    else:
        log = out_dir / "logs" / f"{args.tag}_{stamp}.log"
        with ServerProcess(cmd, args.port, log):
            bench_all(f"http://127.0.0.1:{args.port}")
    print("saved", _save(out_dir, args.tag, stamp, env, record))


def _save(out_dir: Path, tag: str, stamp: str, env: dict[str, Any], record: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}_{stamp}_{env['git_hash']}.json"
    path.write_text(json.dumps(record, indent=1))
    return path


def _append_csv(
    path: Path,
    args: argparse.Namespace,
    env: dict[str, Any],
    wl: str,
    source: str,
    mode: str,
    level: float,
    agg: dict[str, dict[str, float]],
) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "tag",
        "server",
        "model",
        "gpu",
        "git_hash",
        "git_dirty",
        "vllm",
        "workload",
        "workload_source",
        "mode",
        "level",
        "runs",
    ]
    for m in KEY_METRICS + EXTRA_METRICS:
        cols += [f"{m}_mean", f"{m}_std"]
    row = {
        "tag": args.tag,
        "server": args.server,
        "model": args.model,
        "gpu": env.get("gpu", "cpu"),
        "git_hash": env["git_hash"],
        "git_dirty": env.get("git_dirty"),
        "vllm": env.get("vllm", ""),
        "workload": wl,
        "workload_source": source,
        "mode": mode,
        "level": level,
        "runs": args.runs,
    }
    for m in KEY_METRICS + EXTRA_METRICS:
        row[f"{m}_mean"] = agg.get(m, {}).get("mean", "")
        row[f"{m}_std"] = agg.get(m, {}).get("std", "")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
