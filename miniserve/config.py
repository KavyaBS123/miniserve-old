"""Model and engine configuration.

`ModelConfig` is parsed directly from a HuggingFace `config.json` so the engine
honors the exact architecture knobs (GQA head counts, rope_theta, tied
embeddings, QKV bias) instead of hard-coding them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Architectures whose attention projections carry a bias on Q/K/V (but not O).
_QKV_BIAS_MODEL_TYPES = {"qwen2"}
_SUPPORTED_MODEL_TYPES = {"qwen2", "llama", "mistral"}


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    qkv_bias: bool
    bos_token_id: int | None = None
    eos_token_ids: tuple[int, ...] = ()
    torch_dtype: str = "float16"

    @property
    def num_queries_per_kv(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> ModelConfig:
        model_type = cfg.get("model_type", "llama")
        if model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"Unsupported model_type {model_type!r}; supported: {sorted(_SUPPORTED_MODEL_TYPES)}"
            )
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg.get("num_key_value_heads") or n_heads)
        if n_heads % n_kv != 0:
            raise ValueError(f"num_attention_heads ({n_heads}) not divisible by kv heads ({n_kv})")
        hidden = int(cfg["hidden_size"])
        head_dim = int(cfg.get("head_dim") or hidden // n_heads)

        eos = cfg.get("eos_token_id")
        eos_ids: tuple[int, ...] = ()
        if isinstance(eos, int):
            eos_ids = (eos,)
        elif isinstance(eos, list):
            eos_ids = tuple(int(e) for e in eos)

        rope_theta, rope_type = _parse_rope(cfg)
        if rope_type not in ("default", None):
            raise ValueError(f"RoPE scaling type {rope_type!r} is not supported")

        if "attention_bias" in cfg:
            qkv_bias = bool(cfg["attention_bias"])
        else:
            qkv_bias = model_type in _QKV_BIAS_MODEL_TYPES

        return cls(
            model_type=model_type,
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            max_position_embeddings=int(cfg.get("max_position_embeddings", 4096)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            qkv_bias=qkv_bias,
            bos_token_id=cfg.get("bos_token_id"),
            eos_token_ids=eos_ids,
            torch_dtype=str(cfg.get("torch_dtype", "float16")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _parse_rope(cfg: dict[str, Any]) -> tuple[float, str | None]:
    """Find rope_theta wherever this transformers version put it.

    Hub checkpoints (e.g. Qwen2.5) have a top-level `rope_theta`; configs written by
    transformers>=5 nest it under `rope_parameters` (mirrored in `rope_scaling`).
    Silently defaulting to 10000 here breaks every position > 0, so look everywhere.
    """
    nested = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = cfg.get("rope_theta", nested.get("rope_theta", 10000.0))
    rope_type = nested.get("rope_type", nested.get("type")) if nested else None
    return float(theta), rope_type


@dataclass
class CacheConfig:
    block_size: int = 16
    gpu_memory_utilization: float = 0.85
    # If set, overrides memory-based sizing (useful for tests / CPU).
    num_blocks: int | None = None


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 4096
    max_model_len: int = 2048
    # Fraction of total blocks kept free when admitting new requests, to avoid
    # admitting a request only to preempt it on the next decode step.
    watermark: float = 0.01
    # Extra cache slots reserved per running sequence on decode steps
    # (speculative decoding sets this to k).
    num_lookahead_slots: int = 0
    # Ablation switches (benchmarks only):
    # static_batching: admit new requests only when the running batch has fully drained.
    static_batching: bool = False
    # reserve_full_context: reserve max_model_len slots per request at admission,
    # emulating a contiguous (non-paged) KV cache's memory behavior.
    reserve_full_context: bool = False


@dataclass
class SpecDecodeConfig:
    draft_model: str | None = None
    num_speculative_tokens: int = 4


@dataclass
class EngineConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "float16"
    device: str = "cuda"
    seed: int = 0
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    spec: SpecDecodeConfig = field(default_factory=SpecDecodeConfig)
