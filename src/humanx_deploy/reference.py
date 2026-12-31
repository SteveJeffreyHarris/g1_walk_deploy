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
