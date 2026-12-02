"""Load HuggingFace safetensors checkpoints into MiniServe's own module layout.

Only `safetensors` and `huggingface_hub` (for downloading) are used; no HF model code.
At load time Q/K/V projections are fused into one `qkv_proj` and gate/up into one
`gate_up_proj`, so each layer runs 2 input GEMMs instead of 5.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open

from miniserve.config import ModelConfig

_DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]


def resolve_model_path(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name_or_path, allow_patterns=_DOWNLOAD_PATTERNS))


def iter_safetensors(model_dir: Path) -> Iterator[tuple[str, torch.Tensor]]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as fh:
            for name in fh.keys():  # noqa: SIM118 (safe_open is not a dict)
                yield name, fh.get_tensor(name)


_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")


def convert_hf_state_dict(
    hf_tensors: dict[str, torch.Tensor], cfg: ModelConfig
) -> dict[str, torch.Tensor]:
    """Map HF parameter names to MiniServe names, fusing QKV and gate/up."""
    src = {k.removeprefix("model."): v for k, v in hf_tensors.items()}
    out: dict[str, torch.Tensor] = {
        "embed_tokens.weight": src["embed_tokens.weight"],
        "norm.weight": src["norm.weight"],
    }
    if not cfg.tie_word_embeddings:
        out["lm_head.weight"] = src["lm_head.weight"]

    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        a = p + "self_attn."
        out[p + "input_layernorm.weight"] = src[p + "input_layernorm.weight"]
        out[p + "post_attention_layernorm.weight"] = src[p + "post_attention_layernorm.weight"]
        out[a + "qkv_proj.weight"] = torch.cat(
            [src[a + f"{n}_proj.weight"] for n in ("q", "k", "v")], dim=0
        )
        if cfg.qkv_bias:
            out[a + "qkv_proj.bias"] = torch.cat(
                [src[a + f"{n}_proj.bias"] for n in ("q", "k", "v")], dim=0
            )
        out[a + "o_proj.weight"] = src[a + "o_proj.weight"]
        m = p + "mlp."
        out[m + "gate_up_proj.weight"] = torch.cat(
            [src[m + "gate_proj.weight"], src[m + "up_proj.weight"]], dim=0
        )
        out[m + "down_proj.weight"] = src[m + "down_proj.weight"]
    return out


def load_weights(
    model_dir: Path, cfg: ModelConfig, dtype: torch.dtype, device: torch.device | str
) -> dict[str, torch.Tensor]:
    hf = dict(iter_safetensors(model_dir))
    converted = convert_hf_state_dict(hf, cfg)
    return {k: v.to(device=device, dtype=dtype) for k, v in converted.items()}
