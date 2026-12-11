from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .config import Config
from .nav_adapter import LiveNavBackend, ReplayNavBackend
from .orchestrator import Orchestrator, SuccessFn
from .schema import NavResult
from .vla_adapter import MockPolicyBackend, ServerPolicyBackend, placeholder_images


def _observation_loader(config: Config) -> Callable[[NavResult], list[Any]] | None:
    directory = config.path_of("handoff.observation_dir")
    if directory is None:
        return None

    def load(nav: NavResult) -> list[Any]:
        candidates: list[Path] = []
        for suffix in ("png", "jpg", "jpeg"):
            candidates.extend(sorted(directory.glob(f"{nav.idx}_*.{suffix}")))
        if not candidates:
            return placeholder_images(
                count=int(config.get("handoff.observation_count", 2)),
                size=int(config.get("handoff.image_size", 224)),
            )
        try:
            import numpy as np
            from PIL import Image
        except ImportError as error:
            raise RuntimeError("loading observation_dir requires pillow and numpy") from error
        return [np.asarray(Image.open(path).convert("RGB")) for path in candidates]

    return load


def build_nav_backend(config: Config, idx: str | None = None) -> Any:
    mode = str(config.get("navigation.mode", "replay")).lower()
    if mode == "replay":
        results_file = config.path_of("navigation.results_file")
        if results_file is None:
            raise RuntimeError("navigation.results_file is required in replay mode")
        return ReplayNavBackend(results_file, idx=idx)
    if mode == "live":
        return LiveNavBackend(config, idx=idx)
    raise ValueError(f"unsupported navigation.mode: {mode}")


def build_manip_backend(config: Config) -> Any:
    mode = str(config.get("manipulation.mode", "mock")).lower()
    if mode == "mock":
        return MockPolicyBackend(
            chunk_size=int(config.get("manipulation.action_chunk", 8)),
            action_dim=int(config.get("manipulation.action_dim", 7)),
            max_steps=int(config.get("manipulation.max_steps", 8)),
        )
    if mode == "server":
        root = config.path_of("paths.vla_root")
        if root is None:
            raise RuntimeError("paths.vla_root is required in server mode")
        return ServerPolicyBackend(
            repo_root=root,
            host=str(config.get("manipulation.host", "127.0.0.1")),
            port=int(config.get("manipulation.port", 10093)),
            max_steps=int(config.get("manipulation.max_steps", 60)),
            num_ddim_steps=int(config.get("manipulation.num_ddim_steps", 10)),
            use_ddim=bool(config.get("manipulation.use_ddim", True)),
        )
    raise ValueError(f"unsupported manipulation.mode: {mode}")


def build_orchestrator(
    config: Config,
    idx: str | None = None,
    logger: Any = None,
    success_fn: SuccessFn | None = None,
) -> Orchestrator:
    return Orchestrator(
        nav_backend=build_nav_backend(config, idx=idx),
        manip_backend=build_manip_backend(config),
        config=config,
        logger=logger,
        observation_provider=_observation_loader(config),
        success_fn=success_fn,
    )
