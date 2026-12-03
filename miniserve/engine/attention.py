"""Attention metadata and backend dispatch.

The model consumes a *flattened* batch: all new tokens of all sequences are
concatenated into one [T] tensor (no padding). `AttentionMetadata` says how those
tokens split into sequences and where each one's K/V lives in the paged cache.

Three cases share this one representation:
  * prefill  - every sequence has q_len == context_len (nothing cached yet)
  * decode   - every sequence has q_len == 1
  * general  - anything else (spec-decode verify with q_len = k+1, chunked prefill)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from miniserve.kernels import cache_ops, paged_attention
from miniserve.kernels.reference import (
    paged_attention_reference,
    prefill_attention_sdpa,
    write_kv_reference,
)


@dataclass
class AttentionMetadata:
    q_lens: list[int]
    context_lens: list[int]  # total tokens per seq, including the new ones
    block_tables: torch.Tensor  # [B, max_blocks] int32
    context_lens_t: torch.Tensor  # [B] int32
    slot_mapping: torch.Tensor  # [T] int64
    block_size: int

    @property
    def num_seqs(self) -> int:
        return len(self.q_lens)

    @property
    def is_prefill(self) -> bool:
        return all(q == c for q, c in zip(self.q_lens, self.context_lens, strict=True))

    @property
    def is_decode(self) -> bool:
        return all(q == 1 for q in self.q_lens)

    def per_token_view(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Recast a multi-query batch as T independent single-query rows.

        Query token j of sequence b (absolute position ctx_b - q_b + j) becomes a row with
        that sequence's block table and a causal context length of position + 1. The
        decode kernel can then serve spec-decode verification and chunked prefill without
        a separate multi-query kernel, at the cost of each row re-reading the shared prefix.
        Returns (block_tables [T, max_blocks], context_lens [T]).
        """
        dev = self.block_tables.device
        seq_idx = torch.repeat_interleave(
            torch.arange(self.num_seqs, device=dev), torch.tensor(self.q_lens, device=dev)
        )
        ctx: list[int] = []
        for q, c in zip(self.q_lens, self.context_lens, strict=True):
            ctx.extend(range(c - q + 1, c + 1))
        return self.block_tables[seq_idx], torch.tensor(ctx, dtype=torch.int32, device=dev)

    def last_token_indices(self) -> torch.Tensor:
        """Index (into the flattened batch) of each sequence's last new token."""
        idx = torch.tensor(self.q_lens, device=self.slot_mapping.device).cumsum(0) - 1
        return idx


def build_attention_metadata(
    q_lens: list[int],
    context_lens: list[int],
    block_tables: list[list[int]],
    block_size: int,
    device: torch.device | str,
) -> AttentionMetadata:
    assert len(q_lens) == len(context_lens) == len(block_tables)
    slots: list[int] = []
    for ql, ctx, table in zip(q_lens, context_lens, block_tables, strict=True):
        if ctx > len(table) * block_size:
            raise ValueError(f"context_len {ctx} exceeds block table capacity")
        for pos in range(ctx - ql, ctx):
            slots.append(table[pos // block_size] * block_size + pos % block_size)
    max_blocks = max((len(t) for t in block_tables), default=1) or 1
    bt = torch.zeros((len(block_tables), max_blocks), dtype=torch.int32)
    for i, t in enumerate(block_tables):
        if t:
            bt[i, : len(t)] = torch.tensor(t, dtype=torch.int32)
    return AttentionMetadata(
        q_lens=list(q_lens),
        context_lens=list(context_lens),
        block_tables=bt.to(device),
        context_lens_t=torch.tensor(context_lens, dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
        block_size=block_size,
    )


def _backend() -> str:
    # "auto" (default): Triton on CUDA when available, else PyTorch reference.
    # "reference": force the PyTorch path (ablations / debugging).
    return os.environ.get("MINISERVE_ATTN_BACKEND", "auto")


def use_triton(t: torch.Tensor) -> bool:
    return t.is_cuda and paged_attention.HAS_TRITON and _backend() != "reference"


def write_kv(
    k: torch.Tensor, v: torch.Tensor, kv_cache: torch.Tensor, meta: AttentionMetadata
) -> None:
    """kv_cache: one layer's cache, [2, NB, BS, Hkv, D]."""
    if use_triton(k):
        cache_ops.write_kv_triton(k, v, kv_cache[0], kv_cache[1], meta.slot_mapping)
    else:
        write_kv_reference(k, v, kv_cache[0], kv_cache[1], meta.slot_mapping)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    meta: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Write new K/V into the paged cache, then attend. Returns [T, Hq, D]."""
    write_kv(k, v, kv_cache, meta)
    if meta.is_prefill:
        return prefill_attention_sdpa(q, k, v, meta.q_lens, scale)
    if use_triton(q):
        if meta.is_decode:
            bt, ctx = meta.block_tables, meta.context_lens_t
        else:  # multi-query (spec verify, draft catch-up): one kernel row per query token
            bt, ctx = meta.per_token_view()
        return paged_attention.paged_attention_decode(q, kv_cache[0], kv_cache[1], bt, ctx, scale)
    return paged_attention_reference(
        q, kv_cache[0], kv_cache[1], meta.block_tables, meta.q_lens, meta.context_lens, scale
    )
