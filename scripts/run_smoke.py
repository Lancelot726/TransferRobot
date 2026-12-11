from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transferrobot.config import load_config
from transferrobot.factory import build_orchestrator
from transferrobot.logging_utils import EventLogger, write_json
from transferrobot.metrics import summarize


def main() -> int:
    parser = argparse.ArgumentParser(description="offline smoke test for TransferRobot")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    parser.add_argument("--idx", default="1")
    parser.add_argument("--results-file", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    config.data["navigation"]["mode"] = "replay"
    config.data["manipulation"]["mode"] = "mock"
    if args.results_file:
        config.data["navigation"]["results_file"] = str(Path(args.results_file).resolve())

    base = Path(args.out).resolve() if args.out else config.resolve("runs/smoke")
    run_dir = base / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with EventLogger(run_dir / "events.jsonl") as logger:
        orchestrator = build_orchestrator(config, idx=args.idx, logger=logger)
        episode = orchestrator.run(idx=args.idx)

    record = asdict(episode)
    summary = summarize([record])
    write_json(run_dir / "episode.json", record)
    write_json(run_dir / "summary.json", summary)
    output = {
        "run_dir": str(run_dir),
        "status": episode.status,
        "nav_arrived": episode.nav.arrived,
        "manipulation_success": (
            episode.manipulation.success if episode.manipulation else None
        ),
        "verified": episode.manipulation.verified if episode.manipulation else None,
        "end_to_end_success": episode.end_to_end_success,
    }
    print(json.dumps(output, ensure_ascii=False))
    passed = episode.nav.arrived and episode.status in {
        "completed",
        "manipulation_unverified",
    }
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
