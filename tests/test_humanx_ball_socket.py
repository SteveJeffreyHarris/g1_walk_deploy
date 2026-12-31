from __future__ import annotations

import importlib.util
import json
import socket
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("humanx_run_real", REPO / "scripts/humanx/run_real.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

from ball_perception import Calibration, HumanXAdapterConfig, HumanXBallObservationAdapter, SE3  # noqa: E402
from ball_perception.types import BallState, TrackStatus  # noqa: E402


class HumanXBallSocketTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "ball.sock")
        self.reader = runner.BallSocketReader(self.path)
        self.sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    def tearDown(self) -> None:
        self.sender.close()
        self.reader.close()
        self.tmp.cleanup()

    def _send(self, payload: dict) -> None:
        self.sender.sendto(json.dumps(payload).encode(), self.path)
        time.sleep(0.02)

    def test_valid_position(self) -> None:
        self._send({"valid": True, "local_curr_ball_position": [1.0, 2.0, 3.0]})
        latest = self.reader.latest()
        self.assertIsNotNone(latest)
        pos, timestamp = latest
        np.testing.assert_allclose(pos, [1.0, 2.0, 3.0])
        self.assertLessEqual(time.monotonic() - timestamp, 0.2)

    def test_invalid_payloads(self) -> None:
        for payload in (
            {"valid": False, "local_curr_ball_position": [1.0, 2.0, 3.0]},
            {"valid": True, "local_curr_ball_position": [1.0, float("nan"), 3.0]},
            {"valid": True, "local_curr_ball_position": [1.0, 2.0]},
        ):
            self._send(payload)
            self.assertIsNone(self.reader.latest())

    def test_adapter_message_contract(self) -> None:
        from ball_perception.calibration import CameraIntrinsics

        camera = CameraIntrinsics(640, 480, 600.0, 600.0, 320.0, 240.0)
        calibration = Calibration(camera, camera, SE3.identity(), SE3.identity())
        now = time.monotonic()
        state = BallState(
            timestamp=now,
            frame_id="camera",
            track_id=1,
            status=TrackStatus.CONFIRMED,
            position=np.array([1.0, 2.0, 3.0]),
            velocity=np.array([0.1, 0.0, 0.0]),
            covariance=np.zeros((6, 6)),
            radius_m=0.12,
            confidence=0.9,
            latency_ms=10.0,
        )
        adapter = HumanXBallObservationAdapter(calibration, HumanXAdapterConfig(prediction_horizon_s=0.0))
        obs = adapter.observe(state, SE3.identity(), now=now)
        self.assertTrue(obs.valid)
        payload = obs.as_dict()
        self.assertEqual(payload["reason"], "ok")
        self.assertEqual(payload["local_curr_ball_position"], [1.0, 2.0, 3.0])
        self.assertIn("timestamp", payload)
        self.assertIn("source_timestamp", payload)


if __name__ == "__main__":
    unittest.main()
