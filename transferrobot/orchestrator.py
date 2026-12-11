from __future__ import annotations

import time
from typing import Any, Callable

from .config import Config
from .logging_utils import EventLogger, utc_now
from .schema import EpisodeResult, Handoff, NavResult
from .vla_adapter import placeholder_images

ObservationProvider = Callable[[NavResult], list[Any]]
SuccessFn = Callable[[Handoff, list[list[float]]], bool]


class Orchestrator:
    def __init__(
        self,
        nav_backend: Any,
        manip_backend: Any,
        config: Config,
        logger: EventLogger | None = None,
        observation_provider: ObservationProvider | None = None,
        success_fn: SuccessFn | None = None,
    ):
        self.nav_backend = nav_backend
        self.manip_backend = manip_backend
        self.config = config
        self.logger = logger
        self.success_fn = success_fn
        self.observation_provider = observation_provider or self._default_observations

    def _default_observations(self, nav: NavResult) -> list[Any]:
        count = int(self.config.get("handoff.observation_count", 2))
        size = int(self.config.get("handoff.image_size", 224))
        return placeholder_images(count=count, size=size)

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.logger is not None:
            self.logger.emit(event, payload)

    def run(
        self,
        instruction: str | None = None,
        idx: str | None = None,
        manipulation_instruction: str | None = None,
    ) -> EpisodeResult:
        started_at = utc_now()
        episode_id = f"{idx or 'adhoc'}-{int(time.time() * 1000)}"
        self._emit(
            "episode_start",
            {"episode_id": episode_id, "idx": idx, "instruction": instruction},
        )
        nav = self.nav_backend.navigate(instruction=instruction, idx=idx)
        self._emit("nav_end", {"episode_id": episode_id, "nav": nav})
        strict = bool(self.config.get("pipeline.strict_success", True))
        if strict and not nav.arrived:
            result = EpisodeResult(
                episode_id=episode_id,
                nav_idx=nav.idx,
                nav=nav,
                handoff=None,
                manipulation=None,
                end_to_end_success=False,
                status="nav_failed",
                reason="navigation did not reach the destination",
                started_at=started_at,
                ended_at=utc_now(),
            )
            self._emit("episode_end", {"episode_id": episode_id, "result": result})
            return result
        template = str(
            self.config.get(
                "handoff.manipulation_instruction_template", "{instruction}"
            )
        )
        text = (
            manipulation_instruction
            or nav.manipulation_hint
            or template.format(instruction=nav.instruction)
        )
        handoff = Handoff(
            episode_id=episode_id,
            nav_idx=nav.idx,
            navigation_instruction=nav.instruction,
            manipulation_instruction=text,
            destination=nav.destination,
            heading=nav.heading,
            images=self.observation_provider(nav),
            metadata={
                "nav_source": nav.source,
                "agent_actions": nav.actions,
                "pano_path": nav.pano_path,
            },
        )
        self._emit("handoff", {"episode_id": episode_id, "handoff": handoff})
        retries = int(self.config.get("pipeline.max_manip_retries", 0))
        attempts = 0
        manipulation = None
        while True:
            manipulation = self.manip_backend.run(handoff, success_fn=self.success_fn)
            self._emit(
                "manipulation_end",
                {
                    "episode_id": episode_id,
                    "attempt": attempts + 1,
                    "manipulation": manipulation,
                },
            )
            if manipulation.success is True or attempts >= retries:
                break
            attempts += 1
        if not nav.arrived:
            status = "nav_failed"
            end_to_end = False
            reason = "navigation did not reach the destination"
        elif manipulation.success is None or not manipulation.verified:
            status = "manipulation_unverified"
            end_to_end = None
            reason = manipulation.reason
        elif manipulation.success:
            status = "completed"
            end_to_end = True
            reason = ""
        else:
            status = "manipulation_failed"
            end_to_end = False
            reason = manipulation.reason or "manipulation failed"
        result = EpisodeResult(
            episode_id=episode_id,
            nav_idx=nav.idx,
            nav=nav,
            handoff=handoff,
            manipulation=manipulation,
            end_to_end_success=end_to_end,
            status=status,
            reason=reason,
            started_at=started_at,
            ended_at=utc_now(),
        )
        self._emit("episode_end", {"episode_id": episode_id, "result": result})
        return result
