"""Request/sequence state shared by the scheduler, sampler and engine."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field

import torch

from miniserve.engine.kv_cache import BlockTable


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"  # blocks freed; back in the waiting queue, will recompute
    FINISHED = "finished"


class FinishReason(enum.Enum):
    EOS = "eos"
    MAX_TOKENS = "max_tokens"
    STOP_STRING = "stop_string"
    ABORT = "abort"

    @property
    def openai(self) -> str:
        """OpenAI API finish_reason."""
        return {
            FinishReason.EOS: "stop",
            FinishReason.STOP_STRING: "stop",
            FinishReason.MAX_TOKENS: "length",
            FinishReason.ABORT: "abort",
        }[self]


@dataclass
class SamplingParams:
    temperature: float = 1.0  # 0 => greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 or -1 => disabled
    repetition_penalty: float = 1.0
    max_tokens: int = 16
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < -1:
            raise ValueError("top_k must be -1, 0 (disabled) or positive")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def greedy(self) -> bool:
        return self.temperature < 1e-5


class Sequence:
    def __init__(
        self,
        seq_id: int,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        generator: torch.Generator,
        arrival_time: float | None = None,
    ) -> None:
        self.seq_id = seq_id
        self.request_id = request_id
        self.prompt_token_ids = list(prompt_token_ids)
        self.output_token_ids: list[int] = []
        self.params = params
        self.generator = generator
        self.status = SequenceStatus.WAITING
        self.finish_reason: FinishReason | None = None
        self.block_table: BlockTable | None = None
        # Tokens whose K/V are already in the cache. Invariant after every step:
        # num_computed == len(self) - 1 (the newest sampled token is not cached yet).
        self.num_computed = 0
        self.num_preemptions = 0
        # Speculative decoding: the draft model's own paged cache for this sequence.
        self.draft_block_table: BlockTable | None = None
        self.draft_num_computed = 0
        # Detokenized output (maintained by the engine).
        self.output_text = ""
        self.arrival_time = arrival_time if arrival_time is not None else time.monotonic()
        self.first_token_time: float | None = None
        self.finish_time: float | None = None

    def __len__(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def __repr__(self) -> str:
        return f"Sequence({self.request_id!r}, len={len(self)}, {self.status.name})"

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_uncomputed(self) -> int:
        return len(self) - self.num_computed

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    def append_token(self, token: int) -> None:
        self.output_token_ids.append(token)
        if self.first_token_time is None:
            self.first_token_time = time.monotonic()

    def finish(self, reason: FinishReason) -> None:
        self.status = SequenceStatus.FINISHED
        self.finish_reason = reason
        self.finish_time = time.monotonic()
