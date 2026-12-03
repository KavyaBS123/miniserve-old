"""Thin wrapper over the HF tokenizer (tokenization and chat templates only)."""

from __future__ import annotations

from collections.abc import Sequence as Seq
from typing import Any


class Tokenizer:
    def __init__(self, hf_tokenizer: Any) -> None:
        self.hf = hf_tokenizer
        eos = hf_tokenizer.eos_token_id
        self.eos_token_ids: set[int] = {eos} if eos is not None else set()

    @classmethod
    def from_pretrained(cls, name_or_path: str) -> Tokenizer:
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(name_or_path))

    def encode(self, text: str) -> list[int]:
        return list(self.hf.encode(text, add_special_tokens=False))

    def decode(self, ids: Seq[int]) -> str:
        return str(self.hf.decode(list(ids), skip_special_tokens=True))

    def apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        return str(
            self.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
