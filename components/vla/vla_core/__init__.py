"""pi0.5-style policy package with LoRA adaptation."""

from .config import ExpertConfig, LoRAConfig, Pi05Config

__all__ = ["Pi05Config", "ExpertConfig", "LoRAConfig", "Pi05Policy"]


def __getattr__(name: str):
    if name == "Pi05Policy":
        from .policy import Pi05Policy

        return Pi05Policy
    raise AttributeError(name)
