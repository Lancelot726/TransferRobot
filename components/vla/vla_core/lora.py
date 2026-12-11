"""Minimal LoRA adapter for linear layers of the prefix and action expert.

The base projection stays frozen; two low-rank factors are added in parallel.
With B initialised to zero the adapted model starts numerically equal to the
base model, which keeps a warm start from PaliGemma stable.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.base(x)
        update = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return output + update.to(output.dtype) * self.scaling

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling


def inject_lora(
    module: nn.Module,
    target_modules: Iterable[str],
    rank: int,
    alpha: int,
    dropout: float = 0.0,
) -> int:
    """Replace matching nn.Linear children in place. Returns the number of layers."""
    targets = set(target_modules)
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            count += 1
        else:
            count += _inject_recursive(child, targets, rank, alpha, dropout)
    return count


def _inject_recursive(
    module: nn.Module,
    targets: set[str],
    rank: int,
    alpha: int,
    dropout: float,
) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            count += 1
        else:
            count += _inject_recursive(child, targets, rank, alpha, dropout)
    return count


def freeze_backbone(policy: nn.Module) -> None:
    """Freeze all parameters except LoRA factors and the action-side modules."""
    trainable_prefixes = (
        "lora_A",
        "lora_B",
        "action_expert",
        "expert_norm",
        "state_proj",
        "state_token_proj",
        "state_bins",
        "action_in_proj",
        "action_out_proj",
        "time_mlp",
    )
    for name, parameter in policy.named_parameters():
        parameter.requires_grad = any(token in name for token in trainable_prefixes)
        if "lora_A" in name or "lora_B" in name:
            parameter.requires_grad = True


def trainable_parameters(policy: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in policy.parameters() if parameter.requires_grad]


def lora_state_dict(policy: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value for key, value in policy.state_dict().items() if "lora_" in key}


def merge_lora(policy: nn.Module) -> None:
    """Fold LoRA factors into the frozen projections for deployment."""
    for module in policy.modules():
        if isinstance(module, LoRALinear):
            module.base.weight.data.add_((module.lora_B @ module.lora_A) * module.scaling)
            module.lora_A.data.zero_()
            module.lora_B.data.zero_()
