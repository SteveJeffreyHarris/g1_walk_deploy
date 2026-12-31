from __future__ import annotations

import numpy as np

from .math_utils import projected_gravity


class HumanXObsBuilder:
    """Build the exact model_13900 actor observation.

    Training concatenates actor fields alphabetically and stores history
    newest-first with zero initialization.  Keep this order stable.
    """

    FIELD_DIMS = {
        "actions": 29,
        "base_ang_vel": 3,
        "dof_pos": 29,
        "dof_vel": 29,
        "local_curr_ball_position": 3,
        "projected_gravity": 3,
    }
    HISTORY_FIELD_ORDER = (
        "actions",
        "base_ang_vel",
        "dof_pos",
        "dof_vel",
        "local_curr_ball_position",
        "projected_gravity",
    )

    def __init__(self, default_q: np.ndarray, history_length: int = 4):
        if history_length != 4:
            raise ValueError("HumanX model_13900 requires history_length=4")
        self.default_q = np.asarray(default_q, dtype=np.float64).reshape(29)
        self.history_length = history_length
        self.history = np.zeros((history_length, 96), dtype=np.float64)

    def reset(self) -> None:
        self.history.fill(0.0)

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
                np.asarray(last_action, dtype=np.float64),
                np.asarray(gyro, dtype=np.float64) * 0.25,
                np.asarray(q, dtype=np.float64) - self.default_q,
                np.asarray(dq, dtype=np.float64) * 0.05,
                np.asarray(ball_pos, dtype=np.float64),
                projected_gravity(quat_wxyz),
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
        if frame.shape != (96,):
            raise ValueError(f"invalid HumanX history frame shape: {frame.shape}")
        hist_parts = []
        offset = 0
        for name in self.HISTORY_FIELD_ORDER:
            dim = self.FIELD_DIMS[name]
            hist_parts.append(self.history[:, offset : offset + dim].reshape(-1))
            offset += dim
        history = np.concatenate(hist_parts)
        current = np.concatenate(
            [
                np.asarray(last_action, dtype=np.float64),
                np.asarray(gyro, dtype=np.float64) * 0.25,
                np.asarray(q, dtype=np.float64) - self.default_q,
                np.asarray(dq, dtype=np.float64) * 0.05,
                history,
                np.asarray(ball_pos, dtype=np.float64),
                np.asarray(target_q, dtype=np.float64) - np.asarray(q, dtype=np.float64),
                projected_gravity(quat_wxyz),
                np.asarray(reference_command, dtype=np.float64),
            ]
        )
        obs = current.astype(np.float32)
        if obs.shape != (572,):
            raise ValueError(f"invalid HumanX observation shape: {obs.shape}")
        self.history = np.concatenate([frame[None], self.history[:-1]], axis=0)
        return obs
