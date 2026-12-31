from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("humanx_run_real", REPO / "scripts/humanx/run_real.py")
real = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(real)


class FakeBallReader:
    def __init__(self, samples):
        self.samples = list(samples)

    def latest(self):
        return self.samples.pop(0) if self.samples else None


def test_real_runner_estimates_world_ball_velocity():
    runner = object.__new__(real.HumanXRealRunner)
    runner.args = SimpleNamespace(scripted_ball=False, ball_max_age=0.5)
    runner.base_pos = np.array([1.0, 2.0, 3.0])
    runner.base_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
    runner.prev_ball_world = None
    runner.prev_ball_t = 0.0
    runner.last_ball_local = None
    runner.last_ball_world = None
    runner.last_ball_vel = None
    now = time.monotonic()
    runner.ball_reader = FakeBallReader(
        [
            (np.array([1.0, 0.0, 0.0]), now - 0.10),
            (np.array([1.1, 0.0, 0.0]), now - 0.05),
        ]
    )
    first = runner._ball_state()
    second = runner._ball_state()
    assert first is not None and second is not None
    np.testing.assert_allclose(first[1], [2.0, 2.0, 3.0])
    np.testing.assert_allclose(second[1], [2.1, 2.0, 3.0])
    np.testing.assert_allclose(second[2], [2.0, 0.0, 0.0], atol=1e-6)
