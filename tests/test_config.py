import json

import pytest

from miniserve.config import ModelConfig
from miniserve.utils import env_info

# Synthetic Qwen2-shaped config (small numbers; not a real checkpoint).
QWEN2_LIKE = {
    "model_type": "qwen2",
    "vocab_size": 1000,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "max_position_embeddings": 512,
    "tie_word_embeddings": True,
    "eos_token_id": 7,
    "bos_token_id": 1,
}


def test_qwen2_config_parsing():
    cfg = ModelConfig.from_dict(QWEN2_LIKE)
    assert cfg.head_dim == 8
    assert cfg.num_queries_per_kv == 4
    assert cfg.qkv_bias is True  # implied by qwen2
    assert cfg.tie_word_embeddings is True
    assert cfg.rope_theta == 1e6
    assert cfg.eos_token_ids == (7,)


def test_llama_defaults_and_eos_list(tmp_path):
    d = dict(QWEN2_LIKE, model_type="llama", eos_token_id=[2, 3], tie_word_embeddings=False)
    d.pop("num_key_value_heads")
    p = tmp_path / "config.json"
    p.write_text(json.dumps(d))
    cfg = ModelConfig.from_file(p)
    assert cfg.qkv_bias is False
    assert cfg.num_key_value_heads == cfg.num_attention_heads  # MHA fallback
    assert cfg.eos_token_ids == (2, 3)


def test_explicit_attention_bias_overrides():
    cfg = ModelConfig.from_dict(dict(QWEN2_LIKE, attention_bias=False))
    assert cfg.qkv_bias is False


def test_rejects_bad_configs():
    with pytest.raises(ValueError):
        ModelConfig.from_dict(dict(QWEN2_LIKE, model_type="gpt2"))
    with pytest.raises(ValueError):
        ModelConfig.from_dict(dict(QWEN2_LIKE, num_key_value_heads=3))


def test_env_info_has_required_keys():
    info = env_info()
    for key in ("python", "torch", "cuda_available", "git_hash"):
        assert key in info


def test_rope_theta_nested_transformers5_style():
    d = dict(QWEN2_LIKE)
    d.pop("rope_theta")
    d["rope_parameters"] = {"rope_theta": 1e6, "rope_type": "default"}
    assert ModelConfig.from_dict(d).rope_theta == 1e6


def test_unsupported_rope_scaling_rejected():
    d = dict(QWEN2_LIKE, rope_scaling={"rope_type": "yarn", "factor": 4.0})
    with pytest.raises(ValueError, match="yarn"):
        ModelConfig.from_dict(d)
