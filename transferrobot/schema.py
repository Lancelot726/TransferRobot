from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class NavResult:
    idx: str
    instruction: str
    destination: str
    heading: Optional[float]
    actions: list[str]
    pano_path: list[str]
    arrived: bool
    tc: float
    spd: float
    kpa: float
    ndtw: float
    source: str = "replay"
    manipulation_hint: str = ""


@dataclass
class Handoff:
    episode_id: str
    nav_idx: str
    navigation_instruction: str
    manipulation_instruction: str
    destination: str
    heading: Optional[float]
    images: list[Any] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManipulationResult:
    success: Optional[bool]
    steps: int
    chunks: int
    actions: list[list[float]]
    reason: str = ""
    verified: bool = True
    backend: str = ""


@dataclass
class EpisodeResult:
    episode_id: str
    nav_idx: str
    nav: NavResult
    handoff: Optional[Handoff]
    manipulation: Optional[ManipulationResult]
    end_to_end_success: Optional[bool]
    status: str
    reason: str
    started_at: str
    ended_at: str
