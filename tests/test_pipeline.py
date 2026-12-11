from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transferrobot.config import load_config
from transferrobot.metrics import summarize
from transferrobot.nav_adapter import ReplayNavBackend
from transferrobot.orchestrator import Orchestrator
from transferrobot.schema import ManipulationResult
from transferrobot.vla_adapter import MockPolicyBackend


class _VerifiedBackend:
    def run(self, handoff, success_fn=None):
        actions = [[0.0] * 7 for _ in range(4)]
        success = bool(success_fn(handoff, actions)) if success_fn else False
        return ManipulationResult(
            success=success,
            steps=len(actions),
            chunks=1,
            actions=actions,
            verified=True,
            backend="test",
        )


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(ROOT / "configs" / "pipeline.yaml")
        self.results = ROOT / "examples" / "replay" / "sample_nav_result.json"
        self.manipulation = MockPolicyBackend(chunk_size=8, action_dim=7, max_steps=8)

    def _run(self, idx: str):
        orchestrator = Orchestrator(
            nav_backend=ReplayNavBackend(self.results, idx=idx),
            manip_backend=self.manipulation,
            config=self.config,
        )
        return orchestrator.run(idx=idx)

    def test_arrived_episode_is_unverified_by_mock(self) -> None:
        episode = self._run("1")
        self.assertTrue(episode.nav.arrived)
        self.assertEqual(episode.status, "manipulation_unverified")
        self.assertIsNone(episode.end_to_end_success)
        self.assertFalse(episode.manipulation.verified)
        self.assertIsNotNone(episode.handoff)
        self.assertEqual(episode.handoff.destination, "pano-d")
        self.assertEqual(len(episode.manipulation.actions), 8)
        self.assertEqual(episode.manipulation.actions[-1][6], 1.0)

    def test_verified_success_completes(self) -> None:
        orchestrator = Orchestrator(
            nav_backend=ReplayNavBackend(self.results, idx="1"),
            manip_backend=_VerifiedBackend(),
            config=self.config,
            success_fn=lambda handoff, actions: bool(actions),
        )
        episode = orchestrator.run(idx="1")
        self.assertEqual(episode.status, "completed")
        self.assertTrue(episode.end_to_end_success)
        self.assertTrue(episode.manipulation.verified)

    def test_navigation_failure_blocks_manipulation(self) -> None:
        episode = self._run("2")
        self.assertFalse(episode.nav.arrived)
        self.assertEqual(episode.status, "nav_failed")
        self.assertFalse(episode.end_to_end_success)
        self.assertIsNone(episode.handoff)
        self.assertIsNone(episode.manipulation)

    def test_metrics_with_mixed_episodes(self) -> None:
        records = [asdict(self._run("1")), asdict(self._run("2"))]
        summary = summarize(records)
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["navigation"]["tc"], 50.0)
        self.assertEqual(summary["manipulation"]["unverified"], 1)
        self.assertIsNone(summary["end_to_end_success_rate"])
        self.assertEqual(summary["end_to_end_evaluated"], 1)
        self.assertEqual(summary["status_breakdown"]["manipulation_unverified"], 1)
        self.assertEqual(summary["status_breakdown"]["nav_failed"], 1)


if __name__ == "__main__":
    unittest.main()
