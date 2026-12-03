"""Small environment helpers shared by the engine, tests and benchmarks."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def has_triton() -> bool:
    return importlib.util.find_spec("triton") is not None


def gpu_kernels_available() -> bool:
    """True when the Triton paged-attention path can run."""
    return has_cuda() and has_triton()


def git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        # Source zips made by `make kaggle-zip` carry the hash in a GIT_HASH file.
        f = Path(__file__).resolve().parent.parent / "GIT_HASH"
        return f.read_text().strip() if f.exists() else "unknown"


def git_dirty() -> bool | None:
    """True if the working tree has uncommitted changes (results may not match git_hash)."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], stderr=subprocess.DEVNULL
        )
        return bool(out.strip())
    except Exception:
        return None


def env_info() -> dict[str, Any]:
    """Hardware + library versions, attached to every benchmark result file."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": has_cuda(),
        "git_hash": git_hash(),
        "git_dirty": git_dirty(),
    }
    if has_cuda():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
        info["gpu_total_mem_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 2**30, 2
        )
    if has_triton():
        import triton

        info["triton"] = triton.__version__
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info
