"""Shared pytest configuration.

Tests marked `@pytest.mark.gpu` are skipped automatically when no CUDA GPU or
Triton install is present (e.g. on CI runners and Apple-silicon laptops), so the
CPU-safe suite always runs green-or-red on its own merits.
"""

from __future__ import annotations

import pytest

from miniserve.utils import gpu_kernels_available


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if gpu_kernels_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs CUDA GPU + Triton (not available on this machine)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
