"""Configuration for the pi0.5-style policy.

A single YAML file fixes the PaliGemma prefix, the Gemma action expert, the
flow-matching sampler and the LoRA adapter. All fields have defaults so that a
checkpoint recorded with an older revision still loads when fields are added.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExpertConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 18
    num_attention_heads: int = 8
    num_key_value_heads: int = 1
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 8192
    hidden_activation: str = "gelu_pytorch_tanh"


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class Pi05Config:
    vlm_name_or_path: str = "google/paligemma-3b-pt-224"
    action_expert: ExpertConfig = field(default_factory=ExpertConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    action_dim: int = 7
    max_action_dim: int = 32
    state_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48
    image_size: int = 224
    num_flow_steps: int = 10
    discrete_state_input: bool = True
    state_bins: int = 256
    state_token_offset: int = 256
    time_embed_dim: int = 1024
    use_corridor: bool = True
    anchor_count: int = 3
    anchor_weight: float = 0.5
    corridor_radius: float = 0.05
    corridor_weight: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Pi05Config":
        payload = dict(payload or {})
        expert = ExpertConfig(**payload.pop("action_expert", {}))
        lora = LoRAConfig(**payload.pop("lora", {}))
        known = {key: value for key, value in payload.items() if key in cls.__dataclass_fields__}
        return cls(action_expert=expert, lora=lora, **known)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Pi05Config":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})
