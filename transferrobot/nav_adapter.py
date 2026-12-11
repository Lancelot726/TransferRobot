from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Config
from .schema import NavResult


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _instance_to_nav(instance: dict[str, Any], source: str) -> NavResult:
    gold_path = list(instance.get("gold_pano_path") or [])
    agent_path = list(instance.get("agent_pano_path") or [])
    metrics = instance.get("metrics") or {}
    target = gold_path[-1] if gold_path else ""
    arrived = bool(_to_float(metrics.get("tc", 0.0)) >= 1.0)
    if not metrics and agent_path and target:
        arrived = agent_path[-1] == target
    states = instance.get("agent_states") or []
    heading = None
    if states and isinstance(states[-1], (list, tuple)) and len(states[-1]) >= 2:
        heading = _to_float(states[-1][1])
    return NavResult(
        idx=str(instance.get("idx", instance.get("id", ""))),
        instruction=str(instance.get("navigation_text", "")),
        destination=target,
        heading=heading,
        actions=[str(item) for item in (instance.get("agent_actions") or [])],
        pano_path=[str(item) for item in agent_path],
        arrived=arrived,
        tc=_to_float(metrics.get("tc", 1.0 if arrived else 0.0)),
        spd=_to_float(metrics.get("spd", 0.0)),
        kpa=_to_float(metrics.get("kpa", 0.0)),
        ndtw=_to_float(metrics.get("nDTW", metrics.get("ndtw", 0.0))),
        source=source,
        manipulation_hint=str(instance.get("manipulation_instruction", "")),
    )


def load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data.get("instances"), dict):
        raise ValueError(f"invalid navigation results file: missing instances mapping in {path}")
    return data


class ReplayNavBackend:
    def __init__(self, results_file: str | Path, idx: str | None = None):
        self.results_file = Path(results_file)
        self.idx = idx
        self.aggregate_metrics: dict[str, Any] = {}

    def navigate(self, instruction: str | None = None, idx: str | None = None) -> NavResult:
        data = load_results(self.results_file)
        self.aggregate_metrics = dict(data.get("metrics") or {})
        instances = data["instances"]
        key = idx or self.idx
        chosen = None
        if key is not None:
            chosen = instances.get(str(key))
            if chosen is None:
                raise KeyError(f"navigation idx not found in {self.results_file}: {key}")
        elif instruction:
            for candidate in instances.values():
                if str(candidate.get("navigation_text", "")) == instruction:
                    chosen = candidate
                    break
            if chosen is None:
                for candidate in instances.values():
                    if instruction in str(candidate.get("navigation_text", "")):
                        chosen = candidate
                        break
        if chosen is None:
            chosen = next(iter(instances.values()))
        return _instance_to_nav(chosen, source="replay")


class LiveNavBackend:
    def __init__(self, config: Config, idx: str | None = None):
        self.config = config
        self.idx = idx
        self.last_command: list[str] = []
        self.last_results_file: Path | None = None

    def _results_dir(self) -> Path:
        nav = self.config.data.get("navigation", {})
        output_dir = self.config.path_of("navigation.output_dir") or self.config.resolve("runs/nav")
        return (
            output_dir
            / f"{nav['dataset_name']}_{nav['scenario']}"
            / str(nav["model_name"])
        )

    def _locate_results(
        self, stdout: str, root: Path, before: set[Path]
    ) -> Path:
        marker = "wrote results to:"
        for line in reversed(stdout.splitlines()):
            if marker in line:
                raw = line.split(marker, 1)[1].strip().strip('"').strip("'")
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = (root / candidate).resolve()
                if candidate.is_file():
                    return candidate
        nav = self.config.data.get("navigation", {})
        candidates = sorted(
            self._results_dir().glob(f"*_{nav['split']}.json"),
            key=lambda item: item.stat().st_mtime,
        )
        fresh = [item for item in candidates if item.resolve() not in before]
        if fresh:
            return fresh[-1]
        if candidates:
            return candidates[-1]
        raise RuntimeError(f"navigation results not found under {self._results_dir()}")

    def _command(self) -> list[str]:
        nav = self.config.data.get("navigation", {})
        key_env = str(nav.get("api_key_env", "DASHSCOPE_API_KEY"))
        api_key = os.environ.get(key_env, str(nav.get("api_key", "")))
        if not api_key:
            raise RuntimeError(f"missing API key: set environment variable {key_env}")
        root = self.config.path_of("paths.nav_root")
        if root is None:
            raise RuntimeError("paths.nav_root is not configured")
        output_dir = self.config.path_of("navigation.output_dir") or self.config.resolve("runs/nav")
        command = [
            str(nav.get("python", sys.executable)),
            "run_multi_agent.py",
            "--datasets_dir",
            str(self.config.resolve(nav.get("datasets_dir", "datasets"))),
            "--dataset_name",
            str(nav["dataset_name"]),
            "--split",
            str(nav["split"]),
            "--scenario",
            str(nav["scenario"]),
            "--image",
            str(nav["image"]),
            "--visual_model_path",
            str(nav["visual_model_path"]),
            "--model_name",
            str(nav["model_name"]),
            "--api_key",
            api_key,
            "--num_instances",
            str(nav.get("num_instances", 1)),
            "--max_steps",
            str(nav.get("max_steps", 50)),
            "--output_dir",
            str(output_dir),
            "--seed",
            str(nav.get("seed", 1)),
        ]
        api_base = str(nav.get("api_base") or os.environ.get("DASHSCOPE_BASE_URL", ""))
        if api_base:
            command.extend(["--api_base", api_base])
        for key, flag in (("map_dir", "--map_dir"), ("image_dir", "--image_dir")):
            value = nav.get(key)
            if value:
                command.extend([flag, str(self.config.resolve(value))])
        command.extend([str(item) for item in (nav.get("extra_args") or [])])
        return command

    def navigate(self, instruction: str | None = None, idx: str | None = None) -> NavResult:
        root = self.config.path_of("paths.nav_root")
        self.last_command = self._command()
        split = str(self.config.get("navigation.split", "dev"))
        results_dir = self._results_dir()
        before = (
            {item.resolve() for item in results_dir.glob(f"*_{split}.json")}
            if results_dir.exists()
            else set()
        )
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(root), environment.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        completed = subprocess.run(
            self.last_command,
            cwd=str(root),
            env=environment,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "")[-2000:]
            raise RuntimeError(f"navigation live run failed ({completed.returncode}):\n{tail}")
        self.last_results_file = self._locate_results(
            completed.stdout or "", root, before
        )
        replay = ReplayNavBackend(self.last_results_file, idx=idx or self.idx)
        return replay.navigate(instruction=instruction, idx=idx)
