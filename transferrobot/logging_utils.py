from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sanitize(value: Any) -> Any:
    if is_dataclass(value):
        return sanitize(asdict(value))
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "array": True,
            "shape": list(shape),
            "dtype": str(getattr(value, "dtype", "")),
        }
    return repr(value)


class EventLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        record = {"event": event, "ts": utc_now()}
        record.update(sanitize(payload))
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(sanitize(payload), handle, ensure_ascii=False, indent=2)
