"""Triton paged-attention decode kernel (one query token per sequence).

Grid: (num_seqs, num_query_heads). Each program
  1. loads its query vector q[b, h, :],
  2. maps the query head to its KV head (GQA: kv_head = h // group),
  3. walks the sequence's block table, loading one [block_size, head_dim] tile of K
     and V per physical block (masking positions >= context_len in the last block),
  4. keeps a running max / running sum / weighted accumulator (online softmax), so it
     never materializes the full [context_len] score vector.

Known tradeoff: with GQA, the `group` query heads sharing a KV head each re-load
that KV tile. A grid over KV heads that processes all `group` queries together would
cut KV traffic by `group`x (vLLM v2 / FlashDecoding-style), as would splitting long
contexts across programs. Both are listed as next optimizations in docs/RESULTS.md.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS / CPU-only CI
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _paged_decode_kernel(
        Q,  # [B, Hq, D]
        K_cache,  # [NB, BS, Hkv, D]
        V_cache,
        Out,  # [B, Hq, D]
        Block_tables,  # [B, max_blocks] int32
        Context_lens,  # [B] int32
        scale,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_ob,
        stride_oh,
        stride_btb,
        GROUP: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        kvh = h // GROUP
        ctx = tl.load(Context_lens + b)

        offs_d = tl.arange(0, BLOCK_D)
        dmask = offs_d < HEAD_DIM
        offs_s = tl.arange(0, BLOCK_SIZE)

        q = tl.load(Q + b * stride_qb + h * stride_qh + offs_d, mask=dmask, other=0.0)
        q = q.to(tl.float32) * scale

        m_i = tl.full([1], float("-inf"), tl.float32)
        l_i = tl.zeros([1], tl.float32)
        acc = tl.zeros([BLOCK_D], tl.float32)

        num_blocks = tl.cdiv(ctx, BLOCK_SIZE)
        for i in range(0, num_blocks):
            blk = tl.load(Block_tables + b * stride_btb + i).to(tl.int64)
            pos = i * BLOCK_SIZE + offs_s
            smask = pos < ctx
            kv_off = (
                blk * stride_kb + offs_s[:, None] * stride_ks + kvh * stride_kh + offs_d[None, :]
            )
            mask2 = smask[:, None] & dmask[None, :]
            k = tl.load(K_cache + kv_off, mask=mask2, other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1)  # [BLOCK_SIZE]
            s = tl.where(smask, s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)  # masked lanes -> exp(-inf) = 0
            v = tl.load(V_cache + kv_off, mask=mask2, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(
            Out + b * stride_ob + h * stride_oh + offs_d,
            out.to(Out.dtype.element_ty),
            mask=dmask,
        )


def paged_attention_decode(
    q: torch.Tensor,  # [B, Hq, D]
    k_cache: torch.Tensor,  # [NB, BS, Hkv, D]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    context_lens: torch.Tensor,  # [B] int32
    scale: float,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available")
    b, hq, d = q.shape
    _, bs, hkv, _ = k_cache.shape
    assert bs & (bs - 1) == 0, "block_size must be a power of two"
    assert k_cache.stride(-1) == 1 and q.stride(-1) == 1
    out = torch.empty_like(q)
    if b == 0:
        return out
    block_tables = block_tables.contiguous()
    _paged_decode_kernel[(b, hq)](
        q,
        k_cache,
        v_cache,
        out,
        block_tables,
        context_lens,
        scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        out.stride(0),
        out.stride(1),
        block_tables.stride(0),
        GROUP=hq // hkv,
        BLOCK_SIZE=bs,
        HEAD_DIM=d,
        BLOCK_D=triton.next_power_of_2(d),
    )
    return out
