"""Pure-PyTorch reference implementations of the cache/attention kernels.

These are the ground truth the Triton kernels are tested against, and the
fallback path on machines without CUDA/Triton. They favor clarity over speed.

Cache layout per layer: k_cache / v_cache are [num_blocks, block_size, num_kv_heads, head_dim].
A token at logical position `p` of a sequence lives in physical block
`block_table[p // block_size]` at offset `p % block_size`; its flat "slot" index is
`block * block_size + offset`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def write_kv_reference(
    k: torch.Tensor,  # [T, Hkv, D]
    v: torch.Tensor,  # [T, Hkv, D]
    k_cache: torch.Tensor,  # [NB, BS, Hkv, D]
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,  # [T] int64
) -> None:
    nb, bs, h, d = k_cache.shape
    k_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, k.to(k_cache.dtype))
    v_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, v.to(v_cache.dtype))


def gather_kv(
    cache: torch.Tensor,  # [NB, BS, Hkv, D]
    block_table: torch.Tensor,  # [max_blocks] int
    context_len: int,
) -> torch.Tensor:
    """Materialize one sequence's first `context_len` cached tokens: [context_len, Hkv, D]."""
    bs = cache.shape[1]
    n_blocks = (context_len + bs - 1) // bs
    blocks = block_table[:n_blocks].long()
    return cache[blocks].reshape(n_blocks * bs, *cache.shape[2:])[:context_len]


def paged_attention_reference(
    q: torch.Tensor,  # [T, Hq, D]  queries of all sequences, concatenated
    k_cache: torch.Tensor,  # [NB, BS, Hkv, D]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks]
    q_lens: list[int],  # new query tokens per sequence (sum == T)
    context_lens: list[int],  # total tokens per sequence INCLUDING the new ones
    scale: float,
) -> torch.Tensor:
    """General multi-query paged attention (decode: q_len=1; spec verify: q_len=k+1).

    Query j of sequence b sits at absolute position context_len - q_len + j and attends
    causally to cached keys [0, that position]. Computed in fp32.
    """
    hq = q.shape[1]
    hkv = k_cache.shape[2]
    group = hq // hkv
    out = torch.empty_like(q)
    start = 0
    for b, (ql, ctx) in enumerate(zip(q_lens, context_lens, strict=True)):
        qb = q[start : start + ql].float()  # [ql, Hq, D]
        kb = gather_kv(k_cache, block_tables[b], ctx).float().repeat_interleave(group, dim=1)
        vb = gather_kv(v_cache, block_tables[b], ctx).float().repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale  # [Hq, ql, ctx]
        q_pos = torch.arange(ctx - ql, ctx, device=q.device)
        k_pos = torch.arange(ctx, device=q.device)
        mask = k_pos[None, :] > q_pos[:, None]  # [ql, ctx]
        scores.masked_fill_(mask[None], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[start : start + ql] = torch.einsum("hqk,khd->qhd", probs, vb).to(q.dtype)
        start += ql
    return out


def prefill_attention_sdpa(
    q: torch.Tensor,  # [T, Hq, D]
    k: torch.Tensor,  # [T, Hkv, D]
    v: torch.Tensor,
    q_lens: list[int],
    scale: float,
) -> torch.Tensor:
    """Causal attention for sequences with no prior cached context, using fresh K/V.

    Per-sequence SDPA call (no padding waste). GQA handled by repeating KV heads.
    """
    group = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    start = 0
    for ql in q_lens:
        sl = slice(start, start + ql)
        qi = q[sl].transpose(0, 1)  # [Hq, L, D]
        ki = k[sl].transpose(0, 1).repeat_interleave(group, dim=0)
        vi = v[sl].transpose(0, 1).repeat_interleave(group, dim=0)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale)
        out[sl] = oi.transpose(0, 1)
        start += ql
    return out
