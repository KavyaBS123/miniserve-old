"""M2 (GPU): Triton kernels vs the PyTorch references. Auto-skipped without CUDA+Triton."""

from __future__ import annotations

import random

import pytest
import torch

from miniserve.kernels.reference import paged_attention_reference, write_kv_reference
from tests.helpers import assign_blocks

pytestmark = pytest.mark.gpu

HEAD_CONFIGS = [  # (num_q_heads, num_kv_heads, head_dim)
    (14, 2, 64),  # Qwen2.5-0.5B
    (12, 2, 128),  # Qwen2.5-1.5B
    (8, 8, 64),  # MHA
    (32, 8, 128),
    (4, 1, 80),  # non-power-of-two head_dim
]


def _random_cache(ctx_lens, hkv, d, bs, seed):
    tables, nb = assign_blocks(ctx_lens, bs, seed=seed)
    nb += 3  # spare blocks that must never be read
    k = torch.randn(nb, bs, hkv, d, device="cuda", dtype=torch.float16)
    v = torch.randn(nb, bs, hkv, d, device="cuda", dtype=torch.float16)
    width = max(len(t) for t in tables)
    bt = torch.zeros(len(tables), width, dtype=torch.int32, device="cuda")
    for i, t in enumerate(tables):
        bt[i, : len(t)] = torch.tensor(t, dtype=torch.int32)
    return k, v, bt


@pytest.mark.parametrize("hq,hkv,d", HEAD_CONFIGS)
@pytest.mark.parametrize("bs", [16, 32])
@pytest.mark.parametrize("seed", range(4))
def test_paged_decode_matches_reference(hq, hkv, d, bs, seed):
    from miniserve.kernels.paged_attention import paged_attention_decode

    rng = random.Random(seed)
    batch = rng.choice([1, 3, 8, 33])
    ctx = [rng.choice([1, bs - 1, bs, bs + 1, rng.randint(1, 1500)]) for _ in range(batch)]
    k, v, bt = _random_cache(ctx, hkv, d, bs, seed)
    q = torch.randn(batch, hq, d, device="cuda", dtype=torch.float16)
    scale = d**-0.5
    got = paged_attention_decode(
        q, k, v, bt, torch.tensor(ctx, dtype=torch.int32, device="cuda"), scale
    )
    ref = paged_attention_reference(q, k, v, bt, [1] * batch, ctx, scale)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("hkv,d", [(2, 64), (2, 128), (1, 80)])
def test_write_kv_matches_reference(hkv, d):
    from miniserve.kernels.cache_ops import write_kv_triton

    nb, bs, t = 20, 16, 50
    k = torch.randn(t, hkv, d, device="cuda", dtype=torch.float16)
    v = torch.randn(t, hkv, d, device="cuda", dtype=torch.float16)
    slots = torch.randperm(nb * bs, device="cuda")[:t]
    kc1, vc1 = (torch.zeros(nb, bs, hkv, d, device="cuda", dtype=torch.float16) for _ in "kv")
    kc2, vc2 = kc1.clone(), vc1.clone()
    write_kv_triton(k, v, kc1, vc1, slots)
    write_kv_reference(k, v, kc2, vc2, slots)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2)


def test_write_kv_strided_input():
    """K/V come from a split of the fused QKV output, so rows are strided."""
    from miniserve.kernels.cache_ops import write_kv_triton

    t, hkv, d = 7, 2, 64
    fused = torch.randn(t, 3 * hkv * d, device="cuda", dtype=torch.float16)
    _, k, v = fused.split(hkv * d, dim=-1)
    k, v = k.view(t, hkv, d), v.view(t, hkv, d)
    kc1, vc1 = (torch.zeros(4, 16, hkv, d, device="cuda", dtype=torch.float16) for _ in "kv")
    kc2, vc2 = kc1.clone(), vc1.clone()
    slots = torch.tensor([0, 5, 17, 33, 48, 63, 2], device="cuda")
    write_kv_triton(k, v, kc1, vc1, slots)
    write_kv_reference(k, v, kc2, vc2, slots)
    assert torch.equal(kc1, kc2) and torch.equal(vc1, vc2)


def test_model_triton_path_matches_reference_path(tmp_path, monkeypatch):
    """End-to-end: tiny model greedy decode on CUDA, Triton backend vs reference backend."""
    from miniserve.engine.model import TransformerLM
    from tests.helpers import paged_greedy
    from tests.test_model_parity import _prompts, _tiny_hf

    _tiny_hf(tmp_path, tie=True)
    model = TransformerLM.from_pretrained(tmp_path / "tied", dtype=torch.float16, device="cuda")
    prompts = _prompts(6, 256)
    monkeypatch.setenv("MINISERVE_ATTN_BACKEND", "auto")
    tri, tri_logits = paged_greedy(model, prompts, 32)
    monkeypatch.setenv("MINISERVE_ATTN_BACKEND", "reference")
    ref, ref_logits = paged_greedy(model, prompts, 32)
    torch.testing.assert_close(tri_logits, ref_logits, atol=1e-2, rtol=1e-2)
    assert tri == ref


def test_profile_num_blocks_positive():
    from miniserve.config import ModelConfig
    from miniserve.engine.kv_cache import profile_num_blocks
    from miniserve.engine.model import TransformerLM

    cfg = ModelConfig.from_dict(
        {
            "model_type": "qwen2",
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 512,
        }
    )
    model = TransformerLM(cfg, max_model_len=512).to("cuda", torch.float16).eval()
    model.init_rope()
    n = profile_num_blocks(model, 16, 0.5, 1024)
    assert n > 0
