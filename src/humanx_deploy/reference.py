from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import HumanXConfig
from .math_utils import world_to_heading_local
from .urdf_fk import URDFForwardKinematics


class CatchReference:
    def __init__(self, config: HumanXConfig):
        self.config = config
        with np.load(config.reference_path) as data:
            self.root_pos = np.asarray(data["root_trans_offset"], dtype=np.float64)
            self.root_quat_xyzw = np.asarray(data["root_rot"], dtype=np.float64)
            self.dof = np.asarray(data["dof"], dtype=np.float64).reshape(len(self.root_pos), config.num_joints)
            self.contact = np.asarray(data["contact"], dtype=np.float64).reshape(-1)
            self.obj_pos = np.asarray(data["obj_pos"], dtype=np.float64)
            self.fps = float(data["fps"])
        self.dt = 1.0 / self.fps
        self.num_frames = len(self.root_pos)
        self.duration = (self.num_frames - 1) * self.dt
        self.fk = URDFForwardKinematics(config.urdf_path)
        self.hand_world = self._precompute_hands()

    def _precompute_hands(self) -> np.ndarray:
        hands = np.zeros((self.num_frames, 2, 3), dtype=np.float64)
        for frame in range(self.num_frames):
            transforms = self.fk.compute(
                self.root_pos[frame],
                self.root_quat_xyzw[frame],
                self.dof[frame],
                self.config.joint_names,
            )
            for i, wrist_name in enumerate(("left_wrist_yaw_link", "right_wrist_yaw_link")):
                T = transforms[wrist_name]
                hands[frame, i] = (T @ np.array([0.165, 0.0, 0.0, 1.0]))[:3]
        return hands

    def _frame_blend(self, t: float) -> tuple[int, int, float]:
        t = float(np.clip(t, 0.0, self.duration))
        x = t / self.dt
        i0 = min(int(np.floor(x)), self.num_frames - 1)
        i1 = min(i0 + 1, self.num_frames - 1)
        return i0, i1, x - i0

    def sample_hands(self, t: float) -> np.ndarray:
        i0, i1, blend = self._frame_blend(t)
        return (1.0 - blend) * self.hand_world[i0] + blend * self.hand_world[i1]

    def sample_ball(self, t: float) -> np.ndarray:
        i0, i1, blend = self._frame_blend(t)
        return (1.0 - blend) * self.obj_pos[i0] + blend * self.obj_pos[i1]

    def sample_dof(self, t: float) -> np.ndarray:
        i0, i1, blend = self._frame_blend(t)
        return (1.0 - blend) * self.dof[i0] + blend * self.dof[i1]

    def sample_root_pos(self, t: float) -> np.ndarray:
        i0, i1, blend = self._frame_blend(t)
        return (1.0 - blend) * self.root_pos[i0] + blend * self.root_pos[i1]

    def sample_root_quat_xyzw(self, t: float) -> np.ndarray:
        i0, i1, blend = self._frame_blend(t)
        quat = (1.0 - blend) * self.root_quat_xyzw[i0] + blend * self.root_quat_xyzw[i1]
        return quat / np.linalg.norm(quat)

    def stand_command(self, root_pos: np.ndarray | None = None, root_quat_wxyz: np.ndarray | None = None) -> np.ndarray:
        root_pos = self.root_pos[0] if root_pos is None else np.asarray(root_pos, dtype=np.float64)
        root_quat_xyzw = self.root_quat_xyzw[0] if root_quat_wxyz is None else np.asarray(root_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
        transforms = self.fk.compute(
            root_pos,
            root_quat_xyzw,
            self.config.default_q,
            self.config.joint_names,
        )
        hands = []
        for wrist_name in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            hands.append((transforms[wrist_name] @ np.array([0.165, 0.0, 0.0, 1.0]))[:3])
        local = world_to_heading_local(np.asarray(hands), root_pos, root_quat_xyzw[[3, 0, 1, 2]])
        positions = np.repeat(local.reshape(1, -1), len(self.config.future_steps), axis=0).reshape(-1)
        contacts = np.zeros(len(self.config.future_steps), dtype=np.float64)
        return np.concatenate([positions, contacts])

    def command(self, motion_time: float, root_pos: np.ndarray, root_quat_wxyz: np.ndarray) -> np.ndarray:
        future_times = [motion_time + step * self.config.control_dt for step in self.config.future_steps]
        hands = np.stack([self.sample_hands(t) for t in future_times], axis=0)
        local = world_to_heading_local(hands, root_pos, root_quat_wxyz)
        contacts = []
        for t in future_times:
            i0, _, _ = self._frame_blend(t)
            contacts.append(1.0 if self.contact[i0] > 0.5 else 0.0)
        return np.concatenate([local.reshape(-1), np.asarray(contacts, dtype=np.float64)])

    def ball_local(self, motion_time: float, root_pos: np.ndarray, root_quat_wxyz: np.ndarray) -> np.ndarray:
        return world_to_heading_local(self.sample_ball(motion_time), root_pos, root_quat_wxyz)


class DynamicCatchClock:
    """Synchronise reference time to the ball's estimated time-to-catch."""

    def __init__(self, reference: CatchReference, catch_radius: float = 0.25, gravity: float = 9.81):
        self.reference = reference
        self.catch_radius = float(catch_radius)
        self.gravity = np.array([0.0, 0.0, -float(gravity)], dtype=np.float64)
        self.catch_center = reference.sample_hands(reference.config.contact_time).mean(axis=0)

    def time_to_catch(self, ball_pos: np.ndarray, ball_vel: np.ndarray, max_time: float = 3.0) -> float:
        ball_pos = np.asarray(ball_pos, dtype=np.float64)
        ball_vel = np.asarray(ball_vel, dtype=np.float64)
        if np.linalg.norm(ball_vel) < 1e-4:
            return float("inf")
        step = 0.002
        times = np.arange(0.0, max_time + step, step)
        pred = ball_pos[None] + times[:, None] * ball_vel[None] + 0.5 * times[:, None] ** 2 * self.gravity[None]
        distances = np.linalg.norm(pred - self.catch_center[None], axis=1)
        idx = int(np.argmin(distances))
        if distances[idx] > self.catch_radius:
            return float("inf")
        lo = max(0.0, float(times[idx]) - step)
        hi = min(max_time, float(times[idx]) + step)
        fine = np.linspace(lo, hi, 101)
        pred = ball_pos[None] + fine[:, None] * ball_vel[None] + 0.5 * fine[:, None] ** 2 * self.gravity[None]
        distances = np.linalg.norm(pred - self.catch_center[None], axis=1)
        return float(fine[int(np.argmin(distances))])

    def reference_time(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> float:
        ttc = self.time_to_catch(ball_pos, ball_vel)
        if not np.isfinite(ttc):
            return 0.0
        return float(np.clip(self.reference.config.contact_time - ttc, 0.0, self.reference.duration))
