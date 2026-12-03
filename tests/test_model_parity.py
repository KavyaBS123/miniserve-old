"""M1: MiniServe model vs HF reference.

Tiny random Qwen2 models run on CPU in fp32 (CI). The real-checkpoint test is
`slow` (downloads weights): fp16 on CUDA, fp32 on CPU otherwise.
"""

from __future__ import annotations

import os

import pytest
import torch

from miniserve.config import ModelConfig
from miniserve.engine.attention import build_attention_metadata
from miniserve.engine.kv_cache import allocate_kv_cache
from miniserve.engine.model import TransformerLM
from miniserve.engine.weights import convert_hf_state_dict, iter_safetensors
from tests.helpers import assign_blocks, hf_greedy, paged_greedy

transformers = pytest.importorskip("transformers")


def _tiny_hf(tmp_path, tie: bool, seed: int = 0):
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=160,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie,
        initializer_range=0.2,  # peakier logits -> no near-ties in greedy
    )
    hf = transformers.Qwen2ForCausalLM(cfg).eval()
    # Qwen2 init zeroes biases; randomize them so the QKV-bias path is actually tested.
    with torch.no_grad():
        for layer in hf.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                proj.bias.normal_(0, 0.2)
    path = tmp_path / ("tied" if tie else "untied")
    hf.save_pretrained(path, safe_serialization=True)
    ours = TransformerLM.from_pretrained(path, dtype=torch.float32, device="cpu")
    return hf, ours


def _prompts(n: int, vocab: int, seed: int = 1) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    lens = [1, 5, 16, 17, 33, 40][:n]
    return [torch.randint(0, vocab, (L,), generator=g).tolist() for L in lens]


@pytest.mark.parametrize("tie", [True, False])
def test_tiny_logits_and_greedy_parity(tmp_path, tie):
    hf, ours = _tiny_hf(tmp_path, tie)
    prompts = _prompts(6, 256)
    max_new = 24
    got, our_logits = paged_greedy(ours, prompts, max_new, block_size=4)
    for i, p in enumerate(prompts):
        ref, ref_logits = hf_greedy(hf, p, max_new)
        torch.testing.assert_close(our_logits[i], ref_logits, atol=1e-4, rtol=1e-4)
        assert got[i] == ref, f"prompt {i} diverged"


def test_chunked_multi_query_path_matches_prefill(tmp_path):
    """Prefill a prefix, then feed the rest as one multi-token chunk over the paged cache.

    This exercises the general (q_len>1 with cached context) attention path that
    speculative-decoding verification relies on.
    """
    _, ours = _tiny_hf(tmp_path, tie=True)
    bs = 4
    prompt = _prompts(6, 256)[4]  # length 33
    n = len(prompt)
    tables, nb = assign_blocks([n], bs, seed=3)
    cache = allocate_kv_cache(ours.cfg, nb, bs, ours.dtype, "cpu")
    full = allocate_kv_cache(ours.cfg, nb, bs, ours.dtype, "cpu")

    ids = torch.tensor(prompt)
    meta = build_attention_metadata([n], [n], tables, bs, "cpu")
    h_full = ours(ids, torch.arange(n), full, meta)

    split = 13
    m1 = build_attention_metadata([split], [split], tables, bs, "cpu")
    ours(ids[:split], torch.arange(split), cache, m1)
    m2 = build_attention_metadata([n - split], [n], tables, bs, "cpu")
    assert not m2.is_prefill and not m2.is_decode
    h_chunk = ours(ids[split:], torch.arange(split, n), cache, m2)

    torch.testing.assert_close(h_chunk, h_full[split:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(cache, full, atol=1e-5, rtol=1e-5)


def test_weight_fusion_shapes(tmp_path):
    hf, _ = _tiny_hf(tmp_path, tie=True)
    cfg = ModelConfig.from_dict(hf.config.to_dict())
    sd = convert_hf_state_dict(dict(iter_safetensors(tmp_path / "tied")), cfg)
    qkv = sd["layers.0.self_attn.qkv_proj.weight"]
    assert qkv.shape == ((8 + 2 * 2) * 8, 64)
    assert sd["layers.0.self_attn.qkv_proj.bias"].shape == (96,)
    assert sd["layers.0.mlp.gate_up_proj.weight"].shape == (320, 64)
    assert "lm_head.weight" not in sd


# ---------------------------------------------------------------- real checkpoint

PARITY_MODEL = os.environ.get("MINISERVE_PARITY_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

FIXED_PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean.",
    "def fibonacci(n):",
    "Explain what a hash table is in one sentence.",
    "1, 2, 3, 4, 5,",
    "The quick brown fox",
    "Translate to Spanish: Good morning, how are you?",
    "Q: What is 17 * 23?\nA:",
    "Once upon a time, in a small village,",
    "List three primary colors:",
    "import numpy as np\n\nx = np.",
    "The theory of relativity states that",
    "SELECT name FROM users WHERE",
    "My favorite programming language is",
    "In machine learning, overfitting means",
    "Dear hiring manager,",
    "The largest planet in our solar system is",
    "Here is a recipe for pancakes:\n1.",
    "Why is the sky blue?",
    "<html>\n<head>\n<title>",
]


@pytest.mark.slow
def test_real_checkpoint_parity():
    cuda = torch.cuda.is_available()
    dev, dtype = ("cuda", torch.float16) if cuda else ("cpu", torch.float32)
    # fp32 should match tightly; fp16 tolerance is documented in docs/design.md.
    atol = 0.15 if dtype == torch.float16 else 2e-3
    max_new = 64

    tok = transformers.AutoTokenizer.from_pretrained(PARITY_MODEL)
    hf = transformers.AutoModelForCausalLM.from_pretrained(PARITY_MODEL, torch_dtype=dtype).to(dev)
    hf.eval()
    ours = TransformerLM.from_pretrained(PARITY_MODEL, dtype=dtype, device=dev, max_model_len=1024)

    prompts = [tok(p)["input_ids"] for p in FIXED_PROMPTS]
    got, our_logits = paged_greedy(ours, prompts, max_new)
    worst, mismatches = 0.0, []
    for i, p in enumerate(prompts):
        ref, ref_logits = hf_greedy(hf, p, max_new)
        worst = max(worst, (our_logits[i] - ref_logits).abs().max().item())
        if got[i] != ref:
            first = next(j for j, (a, b) in enumerate(zip(got[i], ref, strict=False)) if a != b)
            mismatches.append((i, first))
    print(
        f"\n[parity] model={PARITY_MODEL} device={dev} dtype={dtype} "
        f"max|dlogit|={worst:.3e} greedy_mismatches={mismatches}"
    )
    assert worst < atol
    assert not mismatches


def test_per_token_view_equals_multi_query_reference():
    """The expansion the Triton path uses for multi-query batches is exact (checked on CPU
    with the reference kernel in single-query mode)."""
    from miniserve.kernels.reference import paged_attention_reference

    torch.manual_seed(0)
    bs, hq, hkv, d = 4, 8, 2, 16
    q_lens, ctx = [3, 1, 5], [10, 7, 5]
    tables, nb = assign_blocks(ctx, bs, seed=5)
    meta = build_attention_metadata(q_lens, ctx, tables, bs, "cpu")
    kc, vc = torch.randn(nb, bs, hkv, d), torch.randn(nb, bs, hkv, d)
    q = torch.randn(sum(q_lens), hq, d)
    multi = paged_attention_reference(q, kc, vc, meta.block_tables, q_lens, ctx, 0.25)
    bt, c = meta.per_token_view()
    single = paged_attention_reference(q, kc, vc, bt, [1] * len(q), c.tolist(), 0.25)
    torch.testing.assert_close(single, multi)
