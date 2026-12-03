"""Speculative decoding on real checkpoints: greedy identity + acceptance statistics.

For each k: run the same prompts with plain greedy decoding and with spec decoding,
check the outputs are token-identical, and record acceptance rate, mean tokens per
spec step, and wall time. Results go to bench/results/spec_check_<time>_<hash>.json.

  python -m bench.spec_check --model Qwen/Qwen2.5-1.5B-Instruct \
      --draft Qwen/Qwen2.5-0.5B-Instruct --ks 2 4 6 --dtype float16 --device cuda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from miniserve.config import CacheConfig, EngineConfig, SchedulerConfig, SpecDecodeConfig
from miniserve.engine.engine import LLMEngine
from miniserve.engine.model import TransformerLM
from miniserve.engine.sequence import SamplingParams
from miniserve.engine.tokenizer import Tokenizer
from miniserve.utils import env_info

CHAT_PROMPTS = [
    "Explain what a hash table is in two sentences.",
    "Write a Python function that reverses a linked list.",
    "What causes the seasons on Earth?",
    "Give three tips for writing clear technical documentation.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "What is the difference between TCP and UDP?",
    "Write a haiku about debugging code.",
    "List the planets of the solar system in order.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--out", default="bench/results")
    args = ap.parse_args()
    env = env_info()  # captured at start so git_hash matches the code that actually ran
    dtype_name = args.dtype or ("float16" if args.device == "cuda" else "bfloat16")
    dtype = getattr(torch, dtype_name)
    max_len, kmax = 1024, max(args.ks)

    tok = Tokenizer.from_pretrained(args.model)
    target = TransformerLM.from_pretrained(args.model, dtype, args.device, max_len + kmax + 1)
    draft = TransformerLM.from_pretrained(args.draft, dtype, args.device, max_len + kmax + 1)
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}])
        for p in CHAT_PROMPTS[: args.num_prompts]
    ]
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)

    def engine(k: int | None) -> LLMEngine:
        cfg = EngineConfig(
            model=args.model,
            device=args.device,
            dtype=dtype_name,
            cache=CacheConfig(num_blocks=args.num_blocks),
            scheduler=SchedulerConfig(max_model_len=max_len, max_num_batched_tokens=4096),
            spec=SpecDecodeConfig(num_speculative_tokens=k or 1),
        )
        return LLMEngine(target, tok, cfg, draft_model=draft if k else None)

    def timed(eng: LLMEngine):
        if args.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = eng.generate(prompts, params)
        if args.device == "cuda":
            torch.cuda.synchronize()
        return outs, time.perf_counter() - t0

    plain, t_plain = timed(engine(None))
    rows = []
    for k in args.ks:
        eng = engine(k)
        outs, t = timed(eng)
        st = eng.stats()
        identical = [o.output_token_ids for o in outs] == [o.output_token_ids for o in plain]
        rows.append(
            {
                "k": k,
                "greedy_identical": identical,
                "acceptance_rate": st["spec_acceptance_rate"],
                "mean_tokens_per_step": st["spec_mean_tokens_per_step"],
                "wall_s": t,
                "speedup_vs_plain": t_plain / t,
            }
        )
        print(json.dumps(rows[-1]))
    result = {
        "env": env,
        "config": vars(args) | {"dtype": dtype_name},
        "batch_size": len(prompts),
        "plain_wall_s": t_plain,
        "note": "batch of all prompts at once; wall times on CPU are not representative of GPU",
        "results": rows,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"spec_check_{time.strftime('%Y%m%dT%H%M%S')}_{result['env']['git_hash']}.json"
    path.write_text(json.dumps(result, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
