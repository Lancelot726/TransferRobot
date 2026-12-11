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
    parser = argparse.ArgumentParser(description="run the TransferRobot pipeline")
    parser.add_argument("--config", default=str(ROOT / "configs" / "pipeline.yaml"))
    parser.add_argument("--idx", default=None)
    parser.add_argument("--instruction", default=None)
    parser.add_argument("--manipulation-instruction", default=None)
    parser.add_argument("--nav-mode", choices=["replay", "live"], default=None)
    parser.add_argument("--manip-mode", choices=["mock", "server"], default=None)
    parser.add_argument("--results-file", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-strict", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.nav_mode:
        config.data["navigation"]["mode"] = args.nav_mode
    if args.manip_mode:
        config.data["manipulation"]["mode"] = args.manip_mode
    if args.results_file:
        config.data["navigation"]["results_file"] = str(Path(args.results_file).resolve())
    if args.no_strict:
        config.data["pipeline"]["strict_success"] = False

    base = Path(args.out).resolve() if args.out else config.resolve("runs/pipeline")
    run_dir = base / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with EventLogger(run_dir / "events.jsonl") as logger:
        orchestrator = build_orchestrator(
            config,
            idx=args.idx,
            logger=logger,
            success_fn=None,
        )
        episode = orchestrator.run(
            instruction=args.instruction,
            idx=args.idx,
            manipulation_instruction=args.manipulation_instruction,
        )

    record = asdict(episode)
    summary = summarize([record])
    write_json(run_dir / "episode.json", record)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if episode.status == "manipulation_unverified":
        print("提示：服务端仅返回动作，操作成败需由外部环境判定。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
