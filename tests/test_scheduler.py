"""M3 (CPU): scheduler policy, driven without a model."""

from __future__ import annotations

import random

import pytest
import torch

from miniserve.config import SchedulerConfig
from miniserve.engine.kv_cache import BlockAllocator
from miniserve.engine.scheduler import Scheduler
from miniserve.engine.sequence import FinishReason, SamplingParams, Sequence, SequenceStatus

BS = 4


def _seq(i: int, prompt_len: int, max_tokens: int = 8) -> Sequence:
    return Sequence(
        i, f"r{i}", [1] * prompt_len, SamplingParams(max_tokens=max_tokens), torch.Generator()
    )


def _sched(num_blocks=64, **kw) -> Scheduler:
    cfg = SchedulerConfig(
        **{
            "max_num_seqs": 8,
            "max_num_batched_tokens": 64,
            "max_model_len": 64,
            "watermark": 0.0,
            **kw,
        }
    )
    return Scheduler(cfg, BlockAllocator(num_blocks), BS)


def _fake_step(s: Scheduler):
    """Pretend to run the model: every scheduled seq computes its tokens and samples one."""
    out = s.schedule()
    for seq in out.seqs:
        assert seq.block_table is not None and seq.block_table.num_tokens == len(seq)
        seq.num_computed = len(seq)
        seq.append_token(2)
        if len(seq.output_token_ids) >= seq.params.max_tokens:
            s.finish(seq, FinishReason.MAX_TOKENS)
    return out


def test_fcfs_and_max_num_seqs():
    s = _sched(max_num_seqs=2)
    seqs = [_seq(i, 5) for i in range(4)]
    for q in seqs:
        s.add(q)
    out = s.schedule()
    assert out.is_prefill and [q.request_id for q in out.seqs] == ["r0", "r1"]
    assert [q.request_id for q in s.waiting] == ["r2", "r3"]


def test_token_budget():
    s = _sched(max_num_batched_tokens=64, max_model_len=64)
    for i, n in enumerate([30, 30, 10]):
        s.add(_seq(i, n))
    out = s.schedule()
    assert [q.request_id for q in out.seqs] == ["r0", "r1"]  # 30+30, the 10 would exceed 64
    assert out.num_tokens == 60


def test_watermark_blocks_admission():
    s = _sched(num_blocks=20, watermark=0.25)  # keep 5 blocks free
    s.add(_seq(0, 40))  # needs 10 blocks -> 10 left >= 5 ok
    s.add(_seq(1, 24))  # needs 6 -> 4 left < 5 -> wait
    out = s.schedule()
    assert [q.request_id for q in out.seqs] == ["r0"]


def test_continuous_batching_joins_and_leaves_each_step():
    s = _sched(max_num_seqs=2)
    a, b, c = _seq(0, 3, max_tokens=2), _seq(1, 3, max_tokens=5), _seq(2, 3, max_tokens=2)
    for q in (a, b, c):
        s.add(q)
    assert _fake_step(s).is_prefill  # a, b prefill (+1 token each)
    _fake_step(s)  # decode: a finishes (2 tokens)
    assert a.is_finished and a.block_table is None
    out = _fake_step(s)  # c joins immediately while b is mid-generation
    assert out.is_prefill and out.seqs == [c]
    out = _fake_step(s)
    assert not out.is_prefill and set(out.seqs) == {b, c}


def test_preempts_newest_to_make_room():
    s = _sched(num_blocks=6, max_num_seqs=4, max_model_len=24)
    a, b = _seq(0, 8, max_tokens=20), _seq(1, 8, max_tokens=20)  # 2 blocks each
    s.add(a)
    s.add(b)
    _fake_step(s)  # prefill -> len 9 each, the next token needs a 3rd block each
    late = _seq(2, 3)
    s.add(late)
    assert _fake_step(s).seqs == [late]  # 5 of 6 blocks used
    out = _fake_step(s)  # a takes the last block; b needs one -> evict newest (late)
    assert out.preempted == [late] and out.seqs == [a, b]
    assert late.status == SequenceStatus.PREEMPTED and late.block_table is None
    assert late.num_computed == 0 and list(s.waiting) == [late]
    assert s.allocator.num_used == 6


def test_multiple_preemptions_keep_fcfs_order():
    s = _sched(num_blocks=8, max_num_seqs=4, max_model_len=32)
    seqs = [_seq(i, 8, max_tokens=20) for i in range(4)]  # 2 blocks each -> all 8 used
    for q in seqs:
        s.add(q)
    _fake_step(s)
    out = _fake_step(s)  # each needs a 3rd block: d evicted (frees 2) for a, b; c evicts itself
    assert [q.request_id for q in out.preempted] == ["r3", "r2"]
    assert [q.request_id for q in out.seqs] == ["r0", "r1"]
    assert [q.request_id for q in s.waiting] == ["r2", "r3"]  # older first


def test_preempted_sequence_recomputes_all_tokens():
    s = _sched(num_blocks=4, max_num_seqs=2, max_model_len=16)
    a, b = _seq(0, 7, max_tokens=9), _seq(1, 7, max_tokens=9)  # 7+9 = 16 tokens = 4 blocks
    s.add(a)
    s.add(b)
    while b.status != SequenceStatus.PREEMPTED:
        _fake_step(s)
    n = len(b)
    while not a.is_finished:
        _fake_step(s)
    out = s.schedule()
    assert out.is_prefill and out.seqs == [b] and b.num_uncomputed == n


def test_rejects_configs_that_could_deadlock():
    with pytest.raises(ValueError):
        _sched(max_num_batched_tokens=32, max_model_len=64)
    with pytest.raises(ValueError):
        _sched(num_blocks=8, max_model_len=64)  # 8*4=32 tokens < 64


@pytest.mark.parametrize("seed", range(5))
def test_stress_no_starvation_no_leaks(seed):
    rng = random.Random(seed)
    s = _sched(
        num_blocks=24, max_num_seqs=6, max_model_len=64, max_num_batched_tokens=64, watermark=0.05
    )
    pending = [_seq(i, rng.randint(1, 30), max_tokens=rng.randint(1, 30)) for i in range(150)]
    all_seqs = list(pending)
    steps = 0
    while pending or s.has_unfinished():
        for _ in range(rng.randint(0, 3)):
            if pending:
                s.add(pending.pop(0))
        _fake_step(s)
        steps += 1
        assert steps < 20000, "scheduler made no progress"
    assert all(q.is_finished and q.finish_reason == FinishReason.MAX_TOKENS for q in all_seqs)
    assert all(len(q.output_token_ids) == q.params.max_tokens for q in all_seqs)
    assert s.allocator.num_free == s.allocator.num_blocks
    assert s.num_preemptions > 0  # the cache really was under pressure


def test_static_batching_waits_for_drain():
    s = _sched(max_num_seqs=2, static_batching=True)
    a, b, c = _seq(0, 3, max_tokens=1), _seq(1, 3, max_tokens=4), _seq(2, 3, max_tokens=1)
    for q in (a, b, c):
        s.add(q)
    _fake_step(s)  # a, b prefill; a finishes immediately
    assert a.is_finished
    while not b.is_finished:
        out = _fake_step(s)
        assert c not in out.seqs  # c cannot join until b is done
    assert _fake_step(s).seqs == [c]


def test_reserve_full_context_limits_concurrency():
    s = _sched(num_blocks=40, max_num_seqs=8, max_model_len=64, reserve_full_context=True)
    for i in range(4):
        s.add(_seq(i, 4, max_tokens=60))
    out = s.schedule()  # each reserves 64/4 = 16 blocks -> only 2 fit in 40
    assert len(out.seqs) == 2 and s.allocator.num_used == 32
    for _ in range(59):  # never needs new blocks while decoding
        _fake_step(s)
    assert s.num_preemptions == 0
