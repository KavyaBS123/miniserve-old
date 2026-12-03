"""LLMEngine (synchronous step loop) and AsyncLLMEngine (asyncio front end).

One `LLMEngine.step()`:
  scheduler.schedule()  ->  apply copy-on-write block copies  ->  build flattened
  inputs + AttentionMetadata from block tables  ->  model forward  ->  sample  ->
  append tokens, detokenize, check stop conditions, free finished sequences.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from collections.abc import Sequence as Seq
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from miniserve.config import EngineConfig
from miniserve.engine.attention import build_attention_metadata
from miniserve.engine.kv_cache import (
    BlockAllocator,
    allocate_kv_cache,
    copy_blocks,
    profile_num_blocks,
)
from miniserve.engine.model import TransformerLM
from miniserve.engine.sampler import Sampler
from miniserve.engine.scheduler import Scheduler, SchedulerOutput
from miniserve.engine.sequence import FinishReason, SamplingParams, Sequence


class TokenizerLike(Protocol):
    eos_token_ids: set[int]

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Seq[int]) -> str: ...


@dataclass
class RequestOutput:
    request_id: str
    new_token_ids: list[int]
    new_text: str
    output_text: str
    output_token_ids: list[int]
    prompt_len: int
    finished: bool
    finish_reason: FinishReason | None
    arrival_time: float
    first_token_time: float | None


class LLMEngine:
    def __init__(
        self,
        model: TransformerLM,
        tokenizer: TokenizerLike,
        cfg: EngineConfig,
        num_blocks: int | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.block_size = cfg.cache.block_size
        if num_blocks is None:
            num_blocks = cfg.cache.num_blocks
        if num_blocks is None:
            if model.device.type != "cuda":
                # No memory profiling off-GPU: room for 4 full-length sequences.
                num_blocks = -(-4 * cfg.scheduler.max_model_len // self.block_size)
            else:
                num_blocks = profile_num_blocks(
                    model,
                    self.block_size,
                    cfg.cache.gpu_memory_utilization,
                    cfg.scheduler.max_num_batched_tokens,
                )
        self.num_blocks = num_blocks
        self.kv_cache = allocate_kv_cache(
            model.cfg, num_blocks, self.block_size, model.dtype, model.device
        )
        self.allocator = BlockAllocator(num_blocks)
        self.scheduler = Scheduler(cfg.scheduler, self.allocator, self.block_size)
        self.sampler = Sampler()
        self.eos_ids = set(model.cfg.eos_token_ids) | set(tokenizer.eos_token_ids)
        self._seq_ids = itertools.count()
        self._rng = random.Random(cfg.seed)
        self.requests: dict[str, Sequence] = {}
        # Counters for /metrics.
        self.total_generated_tokens = 0
        self.total_prompt_tokens = 0
        self.num_steps = 0
        self._token_events: deque[tuple[float, int]] = deque()  # (time, tokens) per step
        # Speculative decoding counters (filled in by the spec-decode path).
        self.spec_proposed = 0
        self.spec_accepted = 0

    @classmethod
    def from_config(cls, cfg: EngineConfig) -> LLMEngine:
        from miniserve.engine.tokenizer import Tokenizer

        dtype = getattr(torch, cfg.dtype)
        model = TransformerLM.from_pretrained(
            cfg.model, dtype=dtype, device=cfg.device, max_model_len=cfg.scheduler.max_model_len
        )
        return cls(model, Tokenizer.from_pretrained(cfg.model), cfg)

    # ------------------------------------------------------------------ requests

    def add_request(
        self,
        request_id: str,
        prompt: str | list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> Sequence:
        if request_id in self.requests:
            raise ValueError(f"duplicate request id {request_id!r}")
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            raise ValueError("empty prompt")
        max_len = self.cfg.scheduler.max_model_len
        if len(ids) >= max_len:
            raise ValueError(f"prompt has {len(ids)} tokens; max_model_len is {max_len}")
        gen = torch.Generator()
        gen.manual_seed(params.seed if params.seed is not None else self._rng.getrandbits(63))
        seq = Sequence(next(self._seq_ids), request_id, ids, params, gen, arrival_time)
        self.requests[request_id] = seq
        self.scheduler.add(seq)
        return seq

    def abort_request(self, request_id: str) -> None:
        self.scheduler.abort(request_id)
        self.requests.pop(request_id, None)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ------------------------------------------------------------------ step

    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        if sched.is_empty:
            return []
        self.num_steps += 1
        copy_blocks(self.kv_cache, sched.blocks_to_copy)
        logits = self._run_model(sched)
        seqs = sched.seqs
        tokens = self.sampler(
            logits,
            [s.all_token_ids for s in seqs],
            [s.params for s in seqs],
            [s.generator for s in seqs],
        ).tolist()

        self._record_tokens(len(seqs))
        outputs = []
        for seq, tok in zip(seqs, tokens, strict=True):
            if sched.is_prefill:
                self.total_prompt_tokens += seq.num_uncomputed
            seq.num_computed = len(seq)
            self.total_generated_tokens += 1
            outputs.append(self._process_token(seq, tok))
        return outputs

    def _run_model(self, sched: SchedulerOutput) -> torch.Tensor:
        dev = self.model.device
        ids: list[int] = []
        pos: list[int] = []
        q_lens, ctx_lens, tables = [], [], []
        for s in sched.seqs:
            assert s.block_table is not None
            toks = s.all_token_ids
            ids.extend(toks[s.num_computed :])
            pos.extend(range(s.num_computed, len(s)))
            q_lens.append(len(s) - s.num_computed)
            ctx_lens.append(len(s))
            tables.append(s.block_table.blocks)
        meta = build_attention_metadata(q_lens, ctx_lens, tables, self.block_size, dev)
        hidden = self.model(
            torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), self.kv_cache, meta
        )
        return self.model.compute_logits(hidden[meta.last_token_indices()])

    def _process_token(self, seq: Sequence, tok: int) -> RequestOutput:
        seq.append_token(tok)
        p = seq.params
        prev_text = seq.output_text
        reason: FinishReason | None = None

        stop_ids = set(p.stop_token_ids) | (set() if p.ignore_eos else self.eos_ids)
        if tok in stop_ids:
            reason = FinishReason.EOS
        else:
            text = self.tokenizer.decode(seq.output_token_ids)
            # Hold back an incomplete multi-byte character until the next token completes it.
            if not text.endswith("�"):
                seq.output_text = text
            if p.stop:
                tail_from = max(0, len(prev_text) - max(len(s) for s in p.stop))
                hits = [i for s in p.stop if (i := seq.output_text.find(s, tail_from)) != -1]
                if hits:
                    seq.output_text = seq.output_text[: min(hits)]
                    reason = FinishReason.STOP_STRING
        if reason is None and (
            len(seq.output_token_ids) >= p.max_tokens
            or len(seq) >= self.cfg.scheduler.max_model_len
        ):
            reason = FinishReason.MAX_TOKENS

        if reason is not None:
            self.scheduler.finish(seq, reason)
            self.requests.pop(seq.request_id, None)
        new_text = (
            seq.output_text[len(prev_text) :] if seq.output_text.startswith(prev_text) else ""
        )
        return RequestOutput(
            request_id=seq.request_id,
            new_token_ids=[tok],
            new_text=new_text,
            output_text=seq.output_text,
            output_token_ids=list(seq.output_token_ids),
            prompt_len=len(seq.prompt_token_ids),
            finished=reason is not None,
            finish_reason=reason,
            arrival_time=seq.arrival_time,
            first_token_time=seq.first_token_time,
        )

    # ------------------------------------------------------------------ convenience

    def generate(
        self, prompts: Seq[str | list[int]], params: SamplingParams | Seq[SamplingParams]
    ) -> list[RequestOutput]:
        """Offline batch generation. Returns the final output of each prompt, in order."""
        plist = [params] * len(prompts) if isinstance(params, SamplingParams) else list(params)
        rids = [f"gen-{uuid.uuid4().hex}" for _ in prompts]
        for rid, prompt, p in zip(rids, prompts, plist, strict=True):
            self.add_request(rid, prompt, p)
        final: dict[str, RequestOutput] = {}
        while self.has_unfinished():
            for out in self.step():
                if out.finished:
                    final[out.request_id] = out
        return [final[r] for r in rids]

    def _record_tokens(self, n: int, window: float = 10.0) -> None:
        now = time.monotonic()
        self._token_events.append((now, n))
        while self._token_events and self._token_events[0][0] < now - window:
            self._token_events.popleft()

    def generation_throughput(self, window: float = 10.0) -> float:
        """Output tokens/s over the last `window` seconds."""
        now = time.monotonic()
        events = [(t, n) for t, n in list(self._token_events) if t >= now - window]
        if not events:
            return 0.0
        span = max(now - events[0][0], 1e-3)
        return sum(n for _, n in events) / span

    def stats(self) -> dict[str, Any]:
        return {
            "num_waiting": len(self.scheduler.waiting),
            "num_running": len(self.scheduler.running),
            "kv_blocks_total": self.num_blocks,
            "kv_blocks_used": self.allocator.num_used,
            "kv_utilization": self.allocator.utilization(),
            "num_preemptions": self.scheduler.num_preemptions,
            "total_generated_tokens": self.total_generated_tokens,
            "total_prompt_tokens": self.total_prompt_tokens,
            "num_steps": self.num_steps,
            "generation_tokens_per_s": self.generation_throughput(),
            "spec_proposed_tokens": self.spec_proposed,
            "spec_accepted_tokens": self.spec_accepted,
            "spec_acceptance_rate": (
                self.spec_accepted / self.spec_proposed if self.spec_proposed else None
            ),
        }


class AsyncLLMEngine:
    """Runs `LLMEngine.step()` in a worker thread from an asyncio loop.

    New requests and aborts are staged and applied by the loop *between* steps, so
    the engine is only ever touched by one thread at a time, and the event loop stays
    free to accept connections while the GPU works.
    """

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._streams: dict[str, asyncio.Queue[RequestOutput | BaseException]] = {}
        self._pending_adds: list[tuple[str, str | list[int], SamplingParams, float]] = []
        self._pending_aborts: list[str] = []
        self._wakeup: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self.started_at = time.monotonic()

    def _ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self._wakeup = asyncio.Event()
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def generate(
        self,
        prompt: str | list[int],
        params: SamplingParams,
        request_id: str | None = None,
    ) -> AsyncIterator[RequestOutput]:
        self._ensure_started()
        assert self._wakeup is not None
        rid = request_id or uuid.uuid4().hex
        queue: asyncio.Queue[RequestOutput | BaseException] = asyncio.Queue()
        self._streams[rid] = queue
        self._pending_adds.append((rid, prompt, params, time.monotonic()))
        self._wakeup.set()
        finished = False
        try:
            while True:
                item = await queue.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.finished:
                    finished = True
                    return
        finally:
            self._streams.pop(rid, None)
            if not finished:  # client went away (or error): free its blocks
                self._pending_aborts.append(rid)
                self._wakeup.set()

    async def abort(self, request_id: str) -> None:
        self._pending_aborts.append(request_id)
        if self._wakeup is not None:
            self._wakeup.set()

    def _apply_pending(self) -> None:
        adds, self._pending_adds = self._pending_adds, []
        for rid, prompt, params, t in adds:
            try:
                self.engine.add_request(rid, prompt, params, arrival_time=t)
            except ValueError as e:
                if (q := self._streams.get(rid)) is not None:
                    q.put_nowait(e)
        aborts, self._pending_aborts = self._pending_aborts, []
        for rid in aborts:
            self.engine.abort_request(rid)

    async def _run(self) -> None:
        assert self._wakeup is not None
        while True:
            self._apply_pending()
            if not self.engine.has_unfinished():
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            try:
                outputs = await asyncio.to_thread(self.engine.step)
            except Exception as e:  # surface to every waiting client, keep serving
                for rid, stream in list(self._streams.items()):
                    stream.put_nowait(e)
                    self.engine.abort_request(rid)
                continue
            for out in outputs:
                if (q := self._streams.get(out.request_id)) is not None:
                    q.put_nowait(out)

    def stats(self) -> dict[str, Any]:
        return self.engine.stats()
