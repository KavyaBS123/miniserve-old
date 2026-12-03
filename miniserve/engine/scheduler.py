"""Iteration-level (continuous batching) scheduler.

Every engine step calls `schedule()` once. Finished sequences have already left
`running`, and waiting sequences can join on any step: the batch never has to drain.

Policy (FCFS, separate prefill and decode steps):
  1. If anything is waiting, admit as many as fit, in arrival order, subject to
     max_num_seqs, max_num_batched_tokens, and free blocks minus a watermark.
     If any were admitted, this step is a prefill step for exactly those.
  2. Otherwise run one decode step for every running sequence. Each one needs a
     slot for its next token (plus `num_lookahead_slots` for speculative decoding); if the cache is full, preempt the most recently
     admitted sequence (free its blocks, put it at the *front* of the waiting
     queue to be recomputed) until the rest fit.

Preempting the newest sequence wastes the least finished work, and requeueing at the
front keeps FCFS order, so a preempted request cannot starve.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from miniserve.config import SchedulerConfig
from miniserve.engine.kv_cache import BlockAllocator, BlockTable
from miniserve.engine.sequence import FinishReason, Sequence, SequenceStatus


@dataclass
class SchedulerOutput:
    seqs: list[Sequence]
    is_prefill: bool
    preempted: list[Sequence] = field(default_factory=list)
    blocks_to_copy: list[tuple[int, int]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.seqs

    @property
    def num_tokens(self) -> int:
        return sum(s.num_uncomputed for s in self.seqs)


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, allocator: BlockAllocator, block_size: int) -> None:
        if cfg.max_num_batched_tokens < cfg.max_model_len:
            raise ValueError(
                "max_num_batched_tokens must be >= max_model_len "
                "(no chunked prefill, so a full-length prompt must fit in one step)"
            )
        if allocator.num_blocks * block_size < cfg.max_model_len + cfg.num_lookahead_slots:
            raise ValueError(
                f"KV cache holds {allocator.num_blocks * block_size} tokens, less than "
                f"max_model_len={cfg.max_model_len}"
            )
        self.cfg = cfg
        self.allocator = allocator
        self.block_size = block_size
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in admission order (oldest first)
        self.watermark_blocks = int(cfg.watermark * allocator.num_blocks)
        self.num_preemptions = 0

    # ------------------------------------------------------------------ queue management

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def abort(self, request_id: str) -> Sequence | None:
        for queue in (self.waiting, self.running):
            for seq in list(queue):
                if seq.request_id == request_id:
                    queue.remove(seq)
                    self._release(seq)
                    seq.finish(FinishReason.ABORT)
                    return seq
        return None

    def finish(self, seq: Sequence, reason: FinishReason) -> None:
        """Called by the engine after sampling; frees the sequence's blocks immediately."""
        if seq in self.running:
            self.running.remove(seq)
        self._release(seq)
        seq.finish(reason)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ scheduling

    def schedule(self) -> SchedulerOutput:
        admitted = self._admit()
        if admitted:
            return SchedulerOutput(seqs=admitted, is_prefill=True)
        return self._schedule_decode()

    def _admit(self) -> list[Sequence]:
        admitted: list[Sequence] = []
        if self.cfg.static_batching and self.running:
            return admitted  # static batching: wait for the whole batch to finish
        num_tokens = 0
        free = self.allocator.num_free
        while self.waiting:
            seq = self.waiting[0]
            n = len(seq)  # recompute everything (fresh or preempted)
            reserve = self.cfg.max_model_len if self.cfg.reserve_full_context else n
            need = (reserve + self.block_size - 1) // self.block_size
            if len(self.running) >= self.cfg.max_num_seqs:  # includes those admitted above
                break
            if num_tokens + n > self.cfg.max_num_batched_tokens:
                break
            if free - need < self.watermark_blocks:
                break
            self.waiting.popleft()
            table = BlockTable(self.allocator, self.block_size)
            table.append_tokens(n)
            if self.cfg.reserve_full_context:
                table.reserve(self.cfg.max_model_len + self.cfg.num_lookahead_slots)
            seq.block_table = table
            seq.num_computed = 0
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            admitted.append(seq)
            num_tokens += n
            free -= need
        return admitted

    def _schedule_decode(self) -> SchedulerOutput:
        preempted: list[Sequence] = []
        copies: list[tuple[int, int]] = []
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            assert seq.block_table is not None
            n_new = len(seq) + self.cfg.num_lookahead_slots - seq.block_table.num_tokens
            while not seq.block_table.can_append(n_new):
                victim = self.running.pop()  # most recently admitted
                self._preempt(victim)
                preempted.append(victim)
                if victim is seq:
                    break
            else:
                copies += seq.block_table.append_tokens(n_new)
                i += 1
                continue
            break  # `seq` itself was preempted; it was the last running sequence
        return SchedulerOutput(
            seqs=list(self.running),
            is_prefill=False,
            preempted=preempted,
            blocks_to_copy=copies,
        )

    def _preempt(self, seq: Sequence) -> None:
        self._release(seq)
        seq.status = SequenceStatus.PREEMPTED
        seq.num_computed = 0
        seq.draft_num_computed = 0
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def _release(self, seq: Sequence) -> None:
        if seq.block_table is not None:
            seq.block_table.free()
            seq.block_table = None
        if seq.draft_block_table is not None:
            seq.draft_block_table.free()
            seq.draft_block_table = None
