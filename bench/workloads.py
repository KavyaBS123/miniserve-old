"""Benchmark workloads. Both servers receive identical token-id prompts.

* fixed:    every request has exactly `in_len` prompt tokens (random ids from the
            ordinary-text vocab range) and generates exactly `out_len` tokens (ignore_eos).
* sharegpt: real conversation lengths. First human turn = prompt, length of the first
            assistant turn = max_tokens, filtered like vLLM's benchmark_serving
            (prompt >= 4 tokens, output >= 4, prompt <= 1024, prompt + output <= max_model_len).
            If the dataset can't be downloaded, falls back to a *documented synthetic*
            distribution (lognormal lengths) and says so in the result file.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SHAREGPT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
# Token ids in this range are ordinary BPE pieces for the Qwen2 vocab (no specials).
_TEXT_VOCAB = (1000, 100000)


@dataclass
class BenchRequest:
    prompt_ids: list[int]
    max_tokens: int


def fixed(n: int, in_len: int = 128, out_len: int = 128, seed: int = 0) -> list[BenchRequest]:
    rng = random.Random(seed)
    return [
        BenchRequest([rng.randrange(*_TEXT_VOCAB) for _ in range(in_len)], out_len)
        for _ in range(n)
    ]


def _synthetic_lengths(n: int, max_model_len: int, rng: random.Random) -> list[tuple[int, int]]:
    """Fallback: lognormal input (median 200) and output (median 150) lengths, clipped."""
    out = []
    while len(out) < n:
        i = int(rng.lognormvariate(math.log(200), 0.8))
        o = int(rng.lognormvariate(math.log(150), 0.8))
        i, o = min(max(i, 4), 1024), min(max(o, 4), 512)
        if i + o <= max_model_len:
            out.append((i, o))
    return out


def sharegpt(
    n: int, tokenizer: Any, max_model_len: int = 2048, seed: int = 0, path: str | None = None
) -> tuple[list[BenchRequest], str]:
    """Returns (requests, source description)."""
    rng = random.Random(seed)
    try:
        if path is None:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(SHAREGPT_REPO, SHAREGPT_FILE, repo_type="dataset")
        data = json.loads(Path(path).read_text())
        rng.shuffle(data)
        reqs: list[BenchRequest] = []
        for conv in data:
            turns = conv.get("conversations", [])
            if len(turns) < 2 or turns[0].get("from") != "human":
                continue
            p_ids = tokenizer.encode(turns[0]["value"])
            o_len = len(tokenizer.encode(turns[1]["value"]))
            if len(p_ids) < 4 or o_len < 4 or len(p_ids) > 1024:
                continue
            if len(p_ids) + o_len > max_model_len:
                continue
            reqs.append(BenchRequest(p_ids, o_len))
            if len(reqs) == n:
                break
        return reqs, f"sharegpt:{SHAREGPT_FILE}"
    except Exception as e:  # dataset unreachable -> documented synthetic distribution
        reqs = [
            BenchRequest([rng.randrange(*_TEXT_VOCAB) for _ in range(i)], o)
            for i, o in _synthetic_lengths(n, max_model_len, rng)
        ]
        return reqs, f"synthetic-lognormal(in median 200, out median 150; {type(e).__name__})"


def chat_prompts(n: int, tokenizer: Any, seed: int = 0) -> list[BenchRequest]:
    """Natural-language chat prompts (for speculative decoding: random-id prompts
    produce unnatural text and would understate draft acceptance)."""
    topics = [
        "Explain how {} works to a beginner.",
        "Write a short story about {}.",
        "What are the pros and cons of {}?",
        "Give step-by-step instructions for {}.",
        "Summarize the history of {} in a paragraph.",
    ]
    things = [
        "a hash table",
        "photosynthesis",
        "remote work",
        "baking bread",
        "the internet",
        "electric cars",
        "a compiler",
        "the stock market",
        "learning a language",
        "vaccines",
        "public transport",
        "a neural network",
        "coffee",
        "the moon landing",
        "recycling",
    ]
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        text = rng.choice(topics).format(rng.choice(things))
        ids = tokenizer.encode(tokenizer.apply_chat_template([{"role": "user", "content": text}]))
        out.append(BenchRequest(ids, 128))
    return out
