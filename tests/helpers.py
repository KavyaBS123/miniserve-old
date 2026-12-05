"""Test-only helpers: a minimal greedy runner over the paged cache, and HF references."""

from __future__ import annotations

import random

import torch

from miniserve.engine.attention import build_attention_metadata
from miniserve.engine.kv_cache import allocate_kv_cache
from miniserve.engine.model import TransformerLM


def assign_blocks(
    lengths: list[int], block_size: int, seed: int = 0
) -> tuple[list[list[int]], int]:
    """Give each sequence enough blocks, using shuffled (non-contiguous) block ids."""
    need = [(n + block_size - 1) // block_size for n in lengths]
    ids = list(range(sum(need)))
    random.Random(seed).shuffle(ids)
    tables, i = [], 0
    for n in need:
        tables.append(ids[i : i + n])
        i += n
    return tables, len(ids)


def paged_greedy(
    model: TransformerLM,
    prompts: list[list[int]],
    max_new: int,
    block_size: int = 16,
    topk_out: list | None = None,
    k: int = 5,
) -> tuple[list[list[int]], torch.Tensor]:
    """Batched greedy generation: one prefill step for all prompts, then batched decode.

    Returns (generated token ids per prompt, last-token prefill logits [B, V]).
    If `topk_out` is a list, appends each step's (values [B, k], indices [B, k]) on CPU.
    """
    dev = model.device
    lens = [len(p) for p in prompts]
    tables, nb = assign_blocks([n + max_new for n in lens], block_size)
    cache = allocate_kv_cache(model.cfg, nb, block_size, model.dtype, dev)

    ids = torch.tensor([t for p in prompts for t in p], device=dev)
    pos = torch.cat([torch.arange(n, device=dev) for n in lens])
    meta = build_attention_metadata(lens, lens, tables, block_size, dev)
    h = model(ids, pos, cache, meta)
    logits = model.compute_logits(h[meta.last_token_indices()])
    prefill_logits = logits.clone()
    out: list[list[int]] = [[] for _ in prompts]
    ctx = list(lens)
    for step in range(max_new):
        if topk_out is not None:
            v, ix = logits.topk(k, dim=-1)
            topk_out.append((v.cpu(), ix.cpu()))
        nxt = logits.argmax(-1)
        for i, t in enumerate(nxt.tolist()):
            out[i].append(t)
        if step == max_new - 1:
            break
        ctx = [c + 1 for c in ctx]
        meta = build_attention_metadata([1] * len(prompts), ctx, tables, block_size, dev)
        pos = torch.tensor([c - 1 for c in ctx], device=dev)
        h = model(nxt, pos, cache, meta)
        logits = model.compute_logits(h)
    return out, prefill_logits


@torch.inference_mode()
def hf_greedy(
    hf_model, prompt: list[int], max_new: int, topk_out: list | None = None, k: int = 5
) -> tuple[list[int], torch.Tensor]:
    """Manual greedy loop on the HF model (its own KV cache; no generate()).

    If `topk_out` is a list, appends each step's (values [k], indices [k]) on CPU.
    """
    dev = next(hf_model.parameters()).device
    ids = torch.tensor([prompt], device=dev)
    out = hf_model(input_ids=ids, use_cache=True)
    first_logits = out.logits[0, -1].float()
    past, logits, toks = out.past_key_values, first_logits, []
    for _ in range(max_new):
        if topk_out is not None:
            v, ix = logits.topk(k)
            topk_out.append((v.cpu(), ix.cpu()))
        t = int(logits.argmax())
        toks.append(t)
        out = hf_model(
            input_ids=torch.tensor([[t]], device=dev), past_key_values=past, use_cache=True
        )
        past, logits = out.past_key_values, out.logits[0, -1].float()
    return toks, first_logits


# ----------------------------------------------------------------------------- engine helpers

TINY_CFG = {
    "model_type": "qwen2",
    "vocab_size": 96,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 512,
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
}


def tiny_model(seed: int = 0, **overrides) -> TransformerLM:
    """Random-weight tiny model on CPU (no download), for engine/scheduler tests."""
    from miniserve.config import ModelConfig

    torch.manual_seed(seed)
    cfg = ModelConfig.from_dict({**TINY_CFG, **overrides})
    model = TransformerLM(cfg, max_model_len=512).eval()
    model.init_rope()
    return model


class CharTokenizer:
    """Token id i <-> one character, so stop strings are easy to construct in tests."""

    eos_token_ids: set[int] = set()

    def encode(self, text: str) -> list[int]:
        return [ord(c) - 32 for c in text]

    def decode(self, ids) -> str:
        return "".join(chr(32 + i) for i in ids)

    def apply_chat_template(self, messages) -> str:
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
