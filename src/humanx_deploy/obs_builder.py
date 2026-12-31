from __future__ import annotations

from collections import deque

import numpy as np

from .math_utils import projected_gravity


class HumanXObsBuilder:
    FIELD_DIMS = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "actions": 29,
        "dof_pos": 29,
        "dof_vel": 29,
        "local_curr_ball_position": 3,
    }

    def __init__(self, history_length: int = 4):
        if history_length != 4:
            raise ValueError("HumanX model_13900 requires history_length=4")
        self.history_length = history_length
        self.history: deque[np.ndarray] = deque(maxlen=history_length)

    def reset(self) -> None:
        self.history.clear()

    def _frame(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quat_wxyz: np.ndarray,
        last_action: np.ndarray,
        ball_pos: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(gyro, dtype=np.float64) * 0.25,
                projected_gravity(quat_wxyz),
                np.asarray(last_action, dtype=np.float64),
                np.asarray(q, dtype=np.float64),
                np.asarray(dq, dtype=np.float64) * 0.05,
                np.asarray(ball_pos, dtype=np.float64),
            ]
        )

    def build(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quat_wxyz: np.ndarray,
        last_action: np.ndarray,
        target_q: np.ndarray,
        ball_pos: np.ndarray,
        reference_command: np.ndarray,
    ) -> np.ndarray:
        frame = self._frame(q, dq, gyro, quat_wxyz, last_action, ball_pos)
        if not self.history:
            self.history.extend([frame.copy() for _ in range(self.history_length)])
        else:
            self.history.append(frame)
        if frame.shape != (96,):
            raise ValueError(f"invalid HumanX history frame shape: {frame.shape}")
        hist_stack = np.stack(self.history, axis=0)
        hist_parts = []
        offset = 0
        for name in ("base_ang_vel", "projected_gravity", "actions", "dof_pos", "dof_vel", "local_curr_ball_position"):
            dim = self.FIELD_DIMS[name]
            hist_parts.append(hist_stack[:, offset : offset + dim].reshape(-1))
            offset += dim
        hist = np.concatenate(hist_parts)
        current = np.concatenate(
            [
                np.asarray(gyro, dtype=np.float64) * 0.25,
                projected_gravity(quat_wxyz),
                np.asarray(q, dtype=np.float64),
                np.asarray(dq, dtype=np.float64) * 0.05,
                np.asarray(last_action, dtype=np.float64),
                np.asarray(target_q, dtype=np.float64) - np.asarray(q, dtype=np.float64),
                np.asarray(ball_pos, dtype=np.float64),
                np.asarray(reference_command, dtype=np.float64),
            ]
        )
        obs = np.concatenate([current, hist]).astype(np.float32)
        if obs.shape != (572,):
            raise ValueError(f"invalid HumanX observation shape: {obs.shape}")
        return obs
