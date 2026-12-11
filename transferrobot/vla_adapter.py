from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable

from .schema import Handoff, ManipulationResult

SuccessFn = Callable[[Handoff, list[list[float]]], bool]


def placeholder_images(count: int = 2, size: int = 224) -> list[Any]:
    try:
        import numpy as np
    except ImportError:
        return [[[0] * size for _ in range(size)] for _ in range(count)]
    return [np.zeros((size, size, 3), dtype=np.uint8) for _ in range(count)]


class MockPolicyBackend:
    def __init__(self, chunk_size: int = 8, action_dim: int = 7, max_steps: int = 8):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.max_steps = max_steps

    def run(
        self, handoff: Handoff, success_fn: SuccessFn | None = None
    ) -> ManipulationResult:
        steps = max(1, min(self.chunk_size, self.max_steps))
        actions: list[list[float]] = []
        for index in range(steps):
            phase = (index + 1) / steps
            action = [0.0] * self.action_dim
            action[0] = 0.01 * math.cos(phase * math.pi)
            action[1] = 0.01 * math.sin(phase * math.pi)
            action[2] = 0.02 * phase
            action[6] = 1.0 if index >= steps - 2 else 0.0
            actions.append(action)
        success = bool(handoff.manipulation_instruction.strip()) and actions[-1][6] > 0.5
        return ManipulationResult(
            success=success,
            steps=steps,
            chunks=1,
            actions=actions,
            reason="mock backend: success is scripted, not a benchmark result",
            verified=False,
            backend="mock",
        )


class ServerPolicyBackend:
    def __init__(
        self,
        repo_root: str | Path,
        host: str = "127.0.0.1",
        port: int = 10093,
        max_steps: int = 60,
        num_ddim_steps: int = 10,
        use_ddim: bool = True,
    ):
        self.repo_root = Path(repo_root)
        self.host = host
        self.port = port
        self.max_steps = max_steps
        self.num_ddim_steps = num_ddim_steps
        self.use_ddim = use_ddim
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        root = str(self.repo_root.resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            from deployment.model_server.tools.websocket_policy_client import (
                WebsocketClientPolicy,
            )
        except ImportError as error:
            raise RuntimeError(
                "websocket client unavailable; install websockets and msgpack, "
                "and verify paths.vla_root"
            ) from error
        self._client = WebsocketClientPolicy(host=self.host, port=self.port)
        return self._client

    def run(self, handoff: Handoff, success_fn: SuccessFn | None = None) -> ManipulationResult:
        images = handoff.images or placeholder_images()
        query = {
            "examples": [
                {"image": images, "lang": handoff.manipulation_instruction}
            ],
            "do_sample": False,
            "use_ddim": self.use_ddim,
            "num_ddim_steps": self.num_ddim_steps,
        }
        client = self._get_client()
        response = client.predict_action(query)
        try:
            chunk = response["data"]["normalized_actions"][0]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"unexpected policy response: {response}") from error
        actions = [
            [float(value) for value in row]
            for row in list(chunk)[: self.max_steps]
        ]
        verified = success_fn is not None
        success = bool(success_fn(handoff, actions)) if success_fn else None
        return ManipulationResult(
            success=success,
            steps=len(actions),
            chunks=1,
            actions=actions,
            reason="" if verified else "success requires an external environment check",
            verified=verified,
            backend="policy_server",
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
