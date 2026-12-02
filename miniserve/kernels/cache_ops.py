"""Triton kernel that scatters new K/V vectors into their paged-cache slots.

Grid: (num_tokens, num_kv_heads). One launch writes both K and V for every new
token (vs. two indexed copies in the PyTorch reference).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _write_kv_kernel(
        K,  # [T, Hkv, D]
        V,
        K_cache,  # [NB, BS, Hkv, D]
        V_cache,
        Slots,  # [T] int64
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0)
        h = tl.program_id(1)
        slot = tl.load(Slots + t)
        valid = slot >= 0  # slot -1 marks a padding token: write nothing
        slot = tl.maximum(slot, 0)
        blk = slot // BLOCK_SIZE
        off = slot % BLOCK_SIZE
        offs_d = tl.arange(0, BLOCK_D)
        dmask = (offs_d < HEAD_DIM) & valid
        dst = blk * stride_cb + off * stride_cs + h * stride_ch + offs_d
        k = tl.load(K + t * stride_kt + h * stride_kh + offs_d, mask=dmask)
        v = tl.load(V + t * stride_vt + h * stride_vh + offs_d, mask=dmask)
        tl.store(K_cache + dst, k.to(K_cache.dtype.element_ty), mask=dmask)
        tl.store(V_cache + dst, v.to(V_cache.dtype.element_ty), mask=dmask)


def write_kv_triton(
    k: torch.Tensor,  # [T, Hkv, D]
    v: torch.Tensor,
    k_cache: torch.Tensor,  # [NB, BS, Hkv, D]
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,  # [T] int64
) -> None:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not available")
    t, h, d = k.shape
    if t == 0:
        return
    assert k.stride(-1) == 1 and v.stride(-1) == 1 and k_cache.stride(-1) == 1
    assert k_cache.stride() == v_cache.stride()
    _write_kv_kernel[(t, h)](
        k,
        v,
        k_cache,
        v_cache,
        slot_mapping,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        BLOCK_SIZE=k_cache.shape[1],
        HEAD_DIM=d,
        BLOCK_D=triton.next_power_of_2(d),
    )
