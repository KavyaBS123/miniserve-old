"""M2 (CPU): block allocator and block tables."""

from __future__ import annotations

import random

import pytest
import torch

from miniserve.config import ModelConfig
from miniserve.engine.kv_cache import (
    BlockAllocator,
    BlockTable,
    OutOfBlocksError,
    bytes_per_block,
    copy_blocks,
    num_blocks_for_budget,
)
from tests.test_config import QWEN2_LIKE


def test_allocate_free_and_refcounts():
    a = BlockAllocator(4)
    b = a.allocate(3)
    assert a.num_free == 1 and all(a.ref_count(x) == 1 for x in b)
    a.incref([b[0]])
    a.free(b)
    assert a.num_free == 3 and a.ref_count(b[0]) == 1
    a.free([b[0]])
    assert a.num_free == 4
    with pytest.raises(RuntimeError, match="double free"):
        a.free([b[0]])


def test_out_of_blocks_raises_cleanly():
    a = BlockAllocator(2)
    with pytest.raises(OutOfBlocksError):
        a.allocate(3)
    assert a.num_free == 2  # unchanged
    t = BlockTable(a, block_size=4)
    t.append_tokens(8)  # uses both blocks
    with pytest.raises(OutOfBlocksError):
        t.append_tokens(1)
    assert t.num_tokens == 8 and len(t) == 2 and a.num_free == 0  # unchanged


def test_append_allocates_only_at_boundaries():
    a = BlockAllocator(10)
    t = BlockTable(a, block_size=4)
    sizes = []
    for _ in range(9):
        t.append_tokens(1)
        sizes.append(len(t))
    assert sizes == [1, 1, 1, 1, 2, 2, 2, 2, 3]
    assert t.slot(5) == t.blocks[1] * 4 + 1


def test_fork_copy_on_write():
    a = BlockAllocator(10)
    parent = BlockTable(a, block_size=4)
    parent.append_tokens(6)  # 2 blocks, last one half full
    child = parent.fork()
    assert child.blocks == parent.blocks and a.ref_count(parent.blocks[1]) == 2
    shared_last = parent.blocks[1]
    copies = child.append_tokens(1)  # writes into shared partial block -> CoW
    assert len(copies) == 1 and copies[0][0] == shared_last
    assert child.blocks[1] != shared_last and child.blocks[0] == parent.blocks[0]
    assert a.ref_count(shared_last) == 1 and a.ref_count(parent.blocks[0]) == 2
    # Parent can now append into its (no longer shared) last block without copying.
    assert parent.append_tokens(1) == []


def test_fork_at_block_boundary_needs_no_copy():
    a = BlockAllocator(10)
    p = BlockTable(a, 4)
    p.append_tokens(8)
    c = p.fork()
    assert c.append_tokens(1) == []  # goes to a fresh block


def test_truncate_frees_whole_blocks():
    a = BlockAllocator(10)
    t = BlockTable(a, 4)
    t.append_tokens(11)  # 3 blocks
    t.truncate(5)  # needs 2 blocks
    assert len(t) == 2 and t.num_tokens == 5 and a.num_free == 8
    t.truncate(4)
    assert len(t) == 1 and a.num_free == 9
    with pytest.raises(ValueError):
        t.truncate(7)


def test_copy_blocks_applies_to_all_layers():
    cache = torch.arange(2 * 2 * 4 * 2, dtype=torch.float32).view(2, 2, 4, 2)
    copy_blocks(cache, [(1, 3)])
    assert torch.equal(cache[:, :, 3], cache[:, :, 1])


def test_memory_sizing_math():
    cfg = ModelConfig.from_dict(QWEN2_LIKE)  # 2 layers, 2 kv heads, head_dim 8
    per = bytes_per_block(cfg, 16, torch.float16)
    assert per == 2 * 2 * 16 * 2 * 8 * 2
    assert num_blocks_for_budget(cfg, 16, torch.float16, per * 10 + 1) == 10


def _check_invariants(a: BlockAllocator, tables: list[BlockTable]) -> None:
    refs: dict[int, int] = {}
    for t in tables:
        assert len(t) == (t.num_tokens + t.block_size - 1) // t.block_size
        for b in t.blocks:
            refs[b] = refs.get(b, 0) + 1
    for b in range(a.num_blocks):
        assert a.ref_count(b) == refs.get(b, 0), f"block {b} refcount mismatch"
    assert a.num_free == a.num_blocks - len(refs)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stress_no_leaks(seed):
    """1,000 random lifecycles of allocate/append/fork/truncate/free; no leaks at the end."""
    rng = random.Random(seed)
    a = BlockAllocator(64)
    live: list[BlockTable] = []
    lifecycles = 0
    while lifecycles < 1000:
        op = rng.random()
        try:
            if op < 0.25 or not live:
                t = BlockTable(a, block_size=4)
                t.append_tokens(rng.randint(1, 40))
                live.append(t)
            elif op < 0.55:
                rng.choice(live).append_tokens(rng.randint(1, 6))
            elif op < 0.65:
                live.append(rng.choice(live).fork())
            elif op < 0.80:
                t = rng.choice(live)
                t.truncate(rng.randint(0, t.num_tokens))
            else:
                t = live.pop(rng.randrange(len(live)))
                t.free()
                lifecycles += 1
        except OutOfBlocksError:
            # Out of memory: preempt a random sequence, like the scheduler would.
            t = live.pop(rng.randrange(len(live)))
            t.free()
            lifecycles += 1
        _check_invariants(a, live)
    for t in live:
        t.free()
    assert a.num_free == a.num_blocks
    assert all(a.ref_count(b) == 0 for b in range(a.num_blocks))
