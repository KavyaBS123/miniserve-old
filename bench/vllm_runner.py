"""vLLM baseline launcher (vLLM is used ONLY here, never by the engine).

Version pin: see bench/requirements-vllm.txt. 0.9.2 is chosen because the T4 (compute
capability 7.5) is not supported by vLLM's V1 engine; 0.9.x still falls back to the V0
engine there. Later releases removed V0. The installed version is recorded in every
result file.
"""

from __future__ import annotations

import sys

PINNED_VERSION = "0.9.2"


def installed_version() -> str | None:
    try:
        import vllm

        return str(vllm.__version__)
    except Exception:
        return None


def vllm_cmd(
    model: str,
    port: int,
    max_model_len: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    enforce_eager: bool = False,
    extra: list[str] | None = None,
) -> list[str]:
    """Same model, dtype, context length, batch limit and memory share as MiniServe.

    Prefix caching is disabled because MiniServe has none. CUDA graphs stay on by default
    (vLLM's normal configuration); `enforce_eager=True` turns them off to isolate their
    effect.
    """
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
        "--dtype",
        "float16",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--no-enable-prefix-caching",
        "--seed",
        "0",
        "--disable-log-requests",
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    return cmd + (extra or [])
