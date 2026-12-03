"""M3 (CPU): LLMEngine and AsyncLLMEngine on a tiny random-weight model."""

from __future__ import annotations

import asyncio
import random

import pytest

from miniserve.config import CacheConfig, EngineConfig, SchedulerConfig
from miniserve.engine.engine import AsyncLLMEngine, LLMEngine
from miniserve.engine.sequence import FinishReason, SamplingParams
from tests.helpers import CharTokenizer, tiny_model


def _engine(num_blocks=256, max_num_seqs=16, block_size=4, model=None) -> LLMEngine:
    cfg = EngineConfig(
        device="cpu",
        dtype="float32",
        cache=CacheConfig(block_size=block_size, num_blocks=num_blocks),
        scheduler=SchedulerConfig(
            max_num_seqs=max_num_seqs, max_num_batched_tokens=512, max_model_len=128, watermark=0.0
        ),
    )
    return LLMEngine(model or tiny_model(), CharTokenizer(), cfg)


def _prompts(n, seed=0):
    rng = random.Random(seed)
    return [[rng.randrange(96) for _ in range(rng.randint(1, 30))] for _ in range(n)]


PARAMS = [
    SamplingParams(temperature=0, max_tokens=20),
    SamplingParams(temperature=0.9, top_p=0.9, seed=11, max_tokens=20),
    SamplingParams(temperature=1.2, top_k=10, repetition_penalty=1.2, seed=12, max_tokens=17),
    SamplingParams(temperature=0.7, seed=13, max_tokens=25),
]


def test_batched_equals_single_request():
    model = tiny_model()
    prompts = _prompts(8)
    params = [PARAMS[i % 4] for i in range(8)]
    batched = _engine(model=model).generate(prompts, params)
    for p, sp, b in zip(prompts, params, batched, strict=True):
        single = _engine(model=model).generate([p], sp)[0]
        assert single.output_token_ids == b.output_token_ids


def test_preemption_does_not_change_outputs():
    model = tiny_model()
    prompts = _prompts(10, seed=1)
    params = [PARAMS[i % 4] for i in range(10)]
    ref = _engine(model=model).generate(prompts, params)
    small = _engine(num_blocks=40, model=model)  # 160 token slots for ~10 x 40 tokens
    got = small.generate(prompts, params)
    assert small.scheduler.num_preemptions > 0
    assert [o.output_token_ids for o in got] == [o.output_token_ids for o in ref]
    assert small.allocator.num_free == small.num_blocks


def test_finish_reasons_and_stop_strings():
    eng = _engine()
    out = eng.generate([[5, 6, 7]], SamplingParams(temperature=0, max_tokens=12))[0]
    assert out.finish_reason == FinishReason.MAX_TOKENS and len(out.output_token_ids) == 12
    # Stop on a token the model is known to produce, then on the text of that token.
    tok = out.output_token_ids[3]
    eng = _engine()
    o2 = eng.generate(
        [[5, 6, 7]], SamplingParams(temperature=0, max_tokens=12, stop_token_ids=[tok])
    )[0]
    assert o2.finish_reason == FinishReason.EOS and o2.output_token_ids[-1] == tok
    stop_str = chr(32 + tok)
    o3 = _engine().generate(
        [[5, 6, 7]], SamplingParams(temperature=0, max_tokens=12, stop=[stop_str])
    )[0]
    assert o3.finish_reason == FinishReason.STOP_STRING and stop_str not in o3.output_text
    assert o3.output_text == out.output_text[: out.output_text.index(stop_str)]


def test_streamed_text_deltas_concatenate():
    eng = _engine()
    eng.add_request("a", [1, 2, 3], SamplingParams(temperature=0, max_tokens=15))
    deltas, final = [], None
    while eng.has_unfinished():
        for o in eng.step():
            deltas.append(o.new_text)
            final = o
    assert final is not None and "".join(deltas) == final.output_text


def test_rejects_bad_requests():
    eng = _engine()
    with pytest.raises(ValueError):
        eng.add_request("x", [1] * 200, SamplingParams())
    with pytest.raises(ValueError):
        eng.add_request("y", [], SamplingParams())


def test_abort_frees_blocks():
    eng = _engine()
    eng.add_request("a", [1] * 20, SamplingParams(max_tokens=50))
    eng.add_request("b", [2] * 20, SamplingParams(max_tokens=50))
    for _ in range(3):
        eng.step()
    eng.abort_request("a")
    assert len(eng.scheduler.running) == 1
    eng.abort_request("b")
    assert eng.allocator.num_free == eng.num_blocks and not eng.has_unfinished()


async def test_async_engine_concurrent_streams_and_disconnect():
    aeng = AsyncLLMEngine(_engine())

    async def consume(prompt, params, stop_after=None):
        toks = []
        async for out in aeng.generate(prompt, params):
            toks.extend(out.new_token_ids)
            if stop_after is not None and len(toks) >= stop_after:
                break  # simulates a client disconnect
        return toks

    prompts = _prompts(6, seed=3)
    results = await asyncio.gather(
        *[consume(p, SamplingParams(temperature=0, max_tokens=20)) for p in prompts[:5]],
        consume(prompts[5], SamplingParams(temperature=0, max_tokens=100), stop_after=3),
    )
    assert all(len(r) == 20 for r in results[:5]) and len(results[5]) == 3
    expected = _engine().generate(prompts[:5], SamplingParams(temperature=0, max_tokens=20))
    assert [r for r in results[:5]] == [o.output_token_ids for o in expected]
    for _ in range(50):  # the abort is applied by the engine loop between steps
        if not aeng.engine.has_unfinished():
            break
        await asyncio.sleep(0.01)
    assert not aeng.engine.has_unfinished()
    assert aeng.engine.allocator.num_free == aeng.engine.num_blocks


async def test_async_engine_reports_bad_request():
    aeng = AsyncLLMEngine(_engine())
    with pytest.raises(ValueError):
        async for _ in aeng.generate([1] * 500, SamplingParams()):
            pass
