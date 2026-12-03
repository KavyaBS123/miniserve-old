"""Paged KV cache: physical storage, a ref-counted block allocator, per-sequence block tables.

Physical layout (one tensor for the whole model):
    [num_layers, 2 (K/V), num_blocks, block_size, num_kv_heads, head_dim]

A sequence never owns contiguous memory; it owns a *block table*, a list of physical
block ids. Logical token position p lives in block_table[p // block_size] at offset
p % block_size. Blocks are allocated only when a sequence crosses a block boundary, so
waste is bounded by block_size - 1 tokens per sequence.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import torch

from miniserve.config import ModelConfig

if TYPE_CHECKING:
    from miniserve.engine.model import TransformerLM


class OutOfBlocksError(RuntimeError):
    """Raised when an allocation cannot be satisfied. State is left unchanged."""


class BlockAllocator:
    """Global free list plus reference counts (refcount > 1 means shared via fork)."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def utilization(self) -> float:
        return self.num_used / self.num_blocks

    def ref_count(self, block: int) -> int:
        return self._ref[block]

    def allocate(self, n: int = 1) -> list[int]:
        if n > len(self._free):
            raise OutOfBlocksError(f"requested {n} blocks, only {len(self._free)} free")
        out = [self._free.popleft() for _ in range(n)]
        for b in out:
            self._ref[b] = 1
        return out

    def incref(self, blocks: list[int]) -> None:
        for b in blocks:
            if self._ref[b] <= 0:
                raise RuntimeError(f"incref on free block {b}")
            self._ref[b] += 1

    def free(self, blocks: list[int]) -> None:
        for b in blocks:
            if self._ref[b] <= 0:
                raise RuntimeError(f"double free of block {b}")
            self._ref[b] -= 1
            if self._ref[b] == 0:
                self._free.append(b)


class BlockTable:
    """One sequence's logical->physical block mapping."""

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        self.allocator = allocator
        self.block_size = block_size
        self.blocks: list[int] = []
        self.num_tokens = 0

    def __len__(self) -> int:
        return len(self.blocks)

    def _blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def _needs_cow(self) -> bool:
        """Appending writes into the partially-filled last block; copy it if shared."""
        return (
            self.num_tokens % self.block_size != 0
            and bool(self.blocks)
            and self.allocator.ref_count(self.blocks[-1]) > 1
        )

    def blocks_needed(self, n_new: int) -> int:
        new = self._blocks_for(self.num_tokens + n_new) - len(self.blocks)
        return new + (1 if n_new > 0 and self._needs_cow() else 0)

    def can_append(self, n_new: int) -> bool:
        return self.blocks_needed(n_new) <= self.allocator.num_free

    def append_tokens(self, n_new: int) -> list[tuple[int, int]]:
        """Reserve cache slots for n_new more tokens.

        Returns copy-on-write pairs (src_block, dst_block) the caller must apply to the
        physical cache *before* writing the new tokens. All-or-nothing: on
        OutOfBlocksError nothing has changed.
        """
        if n_new <= 0:
            return []
        if not self.can_append(n_new):
            raise OutOfBlocksError(
                f"need {self.blocks_needed(n_new)} blocks, {self.allocator.num_free} free"
            )
        copies: list[tuple[int, int]] = []
        if self._needs_cow():
            old = self.blocks[-1]
            (new,) = self.allocator.allocate(1)
            self.allocator.free([old])
            self.blocks[-1] = new
            copies.append((old, new))
        extra = self._blocks_for(self.num_tokens + n_new) - len(self.blocks)
        if extra > 0:
            self.blocks.extend(self.allocator.allocate(extra))
        self.num_tokens += n_new
        return copies

    def reserve(self, num_tokens: int) -> None:
        """Pre-allocate blocks for up to num_tokens without changing num_tokens.

        Used only by the contiguous-cache ablation (reserve max_model_len up front).
        """
        extra = self._blocks_for(num_tokens) - len(self.blocks)
        if extra > 0:
            self.blocks.extend(self.allocator.allocate(extra))

    def fork(self) -> BlockTable:
        """Share all blocks with a new table (copy-on-write on the next divergent append)."""
        child = BlockTable(self.allocator, self.block_size)
        self.allocator.incref(self.blocks)
        child.blocks = list(self.blocks)
        child.num_tokens = self.num_tokens
        return child

    def truncate(self, num_tokens: int) -> None:
        """Roll back to the first num_tokens tokens, freeing whole blocks past that point.

        Used by speculative decoding to discard rejected draft tokens.
        """
        if not 0 <= num_tokens <= self.num_tokens:
            raise ValueError(f"cannot truncate {self.num_tokens} tokens to {num_tokens}")
        keep = self._blocks_for(num_tokens)
        if keep < len(self.blocks):
            self.allocator.free(self.blocks[keep:])
            del self.blocks[keep:]
        self.num_tokens = num_tokens

    def free(self) -> None:
        if self.blocks:
            self.allocator.free(self.blocks)
        self.blocks = []
        self.num_tokens = 0

    def slot(self, pos: int) -> int:
        return self.blocks[pos // self.block_size] * self.block_size + pos % self.block_size


# ----------------------------------------------------------------------------- storage


def allocate_kv_cache(
    cfg: ModelConfig,
    num_blocks: int,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """[num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim]."""
    return torch.zeros(
        (cfg.num_hidden_layers, 2, num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim),
        dtype=dtype,
        device=device,
    )


def bytes_per_block(cfg: ModelConfig, block_size: int, dtype: torch.dtype) -> int:
    elem = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * cfg.head_dim * elem


def num_blocks_for_budget(
    cfg: ModelConfig, block_size: int, dtype: torch.dtype, budget_bytes: int
) -> int:
    return max(0, budget_bytes // bytes_per_block(cfg, block_size, dtype))


def copy_blocks(kv_cache: torch.Tensor, pairs: list[tuple[int, int]]) -> None:
    """Apply copy-on-write pairs across all layers and both K and V."""
    if not pairs:
        return
    src = torch.tensor([s for s, _ in pairs], device=kv_cache.device)
    dst = torch.tensor([d for _, d in pairs], device=kv_cache.device)
    kv_cache[:, :, dst] = kv_cache[:, :, src]


@torch.inference_mode()
def profile_num_blocks(
    model: TransformerLM,
    block_size: int,
    gpu_memory_utilization: float,
    max_num_batched_tokens: int,
) -> int:
    """Size the KV cache from free GPU memory after loading weights (CUDA only).

    Runs one dummy prefill of `max_num_batched_tokens` tokens to measure peak activation
    memory, then gives the remainder of `total * gpu_memory_utilization` to KV blocks.
    The (1 - utilization) slack absorbs the CUDA context and allocator fragmentation,
    which torch's counters do not see.
    """
    from miniserve.engine.attention import build_attention_metadata

    assert torch.cuda.is_available()
    cfg = model.cfg
    dev, dtype = model.device, model.dtype
    max_len = model.max_model_len
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    lens: list[int] = []
    remaining = max_num_batched_tokens
    while remaining > 0:
        lens.append(min(remaining, max_len))
        remaining -= lens[-1]
    tables: list[list[int]] = []
    nb = 0
    for n in lens:
        k = (n + block_size - 1) // block_size
        tables.append(list(range(nb, nb + k)))
        nb += k
    tmp_cache = allocate_kv_cache(cfg, nb, block_size, dtype, dev)
    tmp_bytes = tmp_cache.numel() * tmp_cache.element_size()
    ids = torch.zeros(sum(lens), dtype=torch.long, device=dev)
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])
    meta = build_attention_metadata(lens, lens, tables, block_size, dev)
    hidden = model(ids, pos, tmp_cache, meta)
    model.compute_logits(hidden[-min(len(hidden), 256) :])
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - tmp_bytes
    del tmp_cache, hidden
    torch.cuda.empty_cache()

    total = torch.cuda.get_device_properties(dev).total_memory
    budget = int(total * gpu_memory_utilization) - peak
    n_blocks = num_blocks_for_budget(cfg, block_size, dtype, budget)
    if n_blocks <= 0:
        raise RuntimeError(
            f"no memory left for KV cache: total={total / 2**30:.2f}GiB "
            f"peak={peak / 2**30:.2f}GiB util={gpu_memory_utilization}"
        )
    return n_blocks
