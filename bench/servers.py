"""Launch a server subprocess and watch GPU memory + KV usage while a benchmark runs."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import TracebackType

import httpx


def miniserve_cmd(
    model: str,
    port: int,
    max_model_len: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    extra: list[str] | None = None,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "miniserve.server.api",
        "--model",
        model,
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max(4096, max_model_len)),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ] + (extra or [])


class ServerProcess:
    def __init__(self, cmd: list[str], port: int, log_path: Path, startup_timeout: float = 900):
        self.cmd, self.port, self.log_path, self.timeout = cmd, port, log_path, startup_timeout
        self.proc: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> ServerProcess:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            self.cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early; see {self.log_path}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(2)
        raise TimeoutError(f"server not healthy after {self.timeout}s; see {self.log_path}")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        time.sleep(3)  # let the GPU memory be released before the next server starts


class Poller:
    """Background sampling of GPU memory (nvidia-smi) and KV-cache usage (/metrics)."""

    _KV_PATTERNS = [
        r"^miniserve_kv_utilization\s+([0-9.eE+-]+)",
        r"^vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
        r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
    ]

    def __init__(self, base_url: str, interval: float = 0.25) -> None:
        self.base_url, self.interval = base_url, interval
        self.gpu_mem_mib: list[float] = []
        self.kv_usage: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._smi = shutil.which("nvidia-smi")

    def __enter__(self) -> Poller:
        self._thread.start()
        return self

    def __exit__(self, *a: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._smi:
                try:
                    out = subprocess.check_output(
                        [
                            self._smi,
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                            "-i",
                            "0",
                        ],
                        timeout=5,
                    )
                    self.gpu_mem_mib.append(float(out.decode().strip().splitlines()[0]))
                except Exception:
                    pass
            try:
                text = httpx.get(f"{self.base_url}/metrics", timeout=2).text
                for pat in self._KV_PATTERNS:
                    m = re.search(pat, text, re.MULTILINE)
                    if m:
                        self.kv_usage.append(float(m.group(1)))
                        break
            except Exception:
                pass
            self._stop.wait(self.interval)

    def summary(self) -> dict[str, float | None]:
        return {
            "peak_gpu_mem_mib": max(self.gpu_mem_mib) if self.gpu_mem_mib else None,
            "peak_kv_usage": max(self.kv_usage) if self.kv_usage else None,
            "mean_kv_usage": sum(self.kv_usage) / len(self.kv_usage) if self.kv_usage else None,
        }
