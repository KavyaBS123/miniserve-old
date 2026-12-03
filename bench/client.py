"""One async load generator for both servers, speaking the OpenAI streaming API.

Per request it records:
  TTFT  time to the first streamed chunk
  ITL   gaps between consecutive chunks
  TPOT  (e2e - ttft) / (output_tokens - 1)
  E2E   total request latency
Output token counts come from the server's final `usage` chunk (both servers send it
with stream_options.include_usage), so a chunk that carries several tokens (e.g. from
speculative decoding) is counted correctly.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from bench.workloads import BenchRequest


@dataclass
class RequestResult:
    ok: bool
    prompt_tokens: int
    output_tokens: int = 0
    ttft: float = 0.0
    e2e: float = 0.0
    itl: list[float] = field(default_factory=list)
    error: str = ""

    @property
    def tpot(self) -> float | None:
        if self.output_tokens <= 1:
            return None
        return (self.e2e - self.ttft) / (self.output_tokens - 1)


async def send(client: httpx.AsyncClient, url: str, model: str, req: BenchRequest) -> RequestResult:
    payload = {
        "model": model,
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    res = RequestResult(ok=False, prompt_tokens=len(req.prompt_ids))
    t0 = time.perf_counter()
    last = None
    chunks = 0
    try:
        async with client.stream("POST", url, json=payload) as r:
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code}: {(await r.aread())[:200]!r}"
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    res.output_tokens = obj["usage"]["completion_tokens"]
                if obj.get("choices"):
                    now = time.perf_counter()
                    if last is None:
                        res.ttft = now - t0
                    else:
                        res.itl.append(now - last)
                    last = now
                    chunks += 1
        res.e2e = time.perf_counter() - t0
        res.output_tokens = res.output_tokens or chunks
        res.ok = True
    except Exception as e:  # pragma: no cover - network errors
        res.error = repr(e)
    return res


def _client(concurrency: int) -> httpx.AsyncClient:
    limits = httpx.Limits(
        max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8
    )
    return httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits)


async def run_closed_loop(
    url: str, model: str, reqs: list[BenchRequest], concurrency: int
) -> tuple[list[RequestResult], float]:
    """`concurrency` workers each send their next request as soon as the last finishes."""
    queue: asyncio.Queue[BenchRequest] = asyncio.Queue()
    for r in reqs:
        queue.put_nowait(r)
    results: list[RequestResult] = []

    async with _client(concurrency) as client:

        async def worker() -> None:
            while not queue.empty():
                req = queue.get_nowait()
                results.append(await send(client, url, model, req))

        t0 = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(concurrency)])
        return results, time.perf_counter() - t0


async def run_poisson(
    url: str, model: str, reqs: list[BenchRequest], rate: float, seed: int = 0
) -> tuple[list[RequestResult], float]:
    """Open loop: requests arrive as a Poisson process at `rate` req/s, whatever the latency."""
    rng = random.Random(seed)
    async with _client(len(reqs)) as client:
        t0 = time.perf_counter()
        tasks = []
        t_next = 0.0
        for req in reqs:
            delay = t_next - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(send(client, url, model, req)))
            t_next += rng.expovariate(rate)
        results = await asyncio.gather(*tasks)
        return list(results), time.perf_counter() - t0


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(results: list[RequestResult], duration: float) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    out_toks = sum(r.output_tokens for r in ok)
    in_toks = sum(r.prompt_tokens for r in ok)
    summary: dict[str, Any] = {
        "num_requests": len(results),
        "num_ok": len(ok),
        "num_failed": len(results) - len(ok),
        "duration_s": duration,
        "request_throughput": len(ok) / duration,
        "output_throughput": out_toks / duration,
        "total_token_throughput": (out_toks + in_toks) / duration,
        "total_output_tokens": out_toks,
    }
    series = {
        "ttft_ms": [r.ttft * 1e3 for r in ok],
        "tpot_ms": [t * 1e3 for r in ok if (t := r.tpot) is not None],
        "itl_ms": [x * 1e3 for r in ok for x in r.itl],
        "e2e_ms": [r.e2e * 1e3 for r in ok],
    }
    for name, xs in series.items():
        summary[f"{name}_mean"] = statistics.fmean(xs) if xs else float("nan")
        for p in (50, 95, 99):
            summary[f"{name}_p{p}"] = _pct(xs, p)
    errors = [r.error for r in results if not r.ok][:3]
    if errors:
        summary["sample_errors"] = errors
    return summary


def raw(results: list[RequestResult]) -> list[dict[str, Any]]:
    return [asdict(r) | {"tpot": r.tpot} for r in results]
