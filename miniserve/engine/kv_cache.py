"""Paged KV cache storage. (Block allocator / block tables arrive in M2.)"""

from __future__ import annotations

import torch

from miniserve.config import ModelConfig


def allocate_kv_cache(
    cfg: ModelConfig,
    num_blocks: int,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """One tensor for all layers: [num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim]."""
    return torch.zeros(
        (cfg.num_hidden_layers, 2, num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim),
        dtype=dtype,
        device=device,
    )
