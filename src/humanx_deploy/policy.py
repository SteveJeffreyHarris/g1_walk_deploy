from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import HumanXConfig
from .math_utils import projected_gravity
from .obs_builder import HumanXObsBuilder
from .reference import CatchReference


class HumanXOnnxPolicy:
    def __init__(self, path: str | Path, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = self.sess.get_inputs()
        outputs = self.sess.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "actor_obs" or list(inputs[0].shape) != [1, 572]:
            raise ValueError(f"unexpected HumanX ONNX inputs: {[(x.name, x.shape) for x in inputs]}")
        if len(outputs) != 1 or outputs[0].name != "action" or list(outputs[0].shape) != [1, 29]:
            raise ValueError(f"unexpected HumanX ONNX outputs: {[(x.name, x.shape) for x in outputs]}")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, 572)
        return self.sess.run(["action"], {"actor_obs": x})[0][0].astype(np.float64)


@dataclass
class HumanXStepResult:
    action: np.ndarray
    target_q: np.ndarray
    obs: np.ndarray
    reference_command: np.ndarray
    abort: str | None = None


class HumanXRuntime:
    def __init__(self, config: HumanXConfig, policy: HumanXOnnxPolicy | None = None):
        self.config = config
        self.policy = policy or HumanXOnnxPolicy(config.policy_path)
        self.reference = CatchReference(config)
        self.obs_builder = HumanXObsBuilder()
        self.last_action = np.zeros(config.num_joints, dtype=np.float64)
        self.max_abs_action = 100.0
        self.max_vel_frac = 0.8
        self.max_tilt_rad = np.radians(60.0)

    def reset(self, initial_target_q: np.ndarray | None = None) -> None:
        self.obs_builder.reset()
        if initial_target_q is None:
            self.last_action.fill(0.0)
        else:
            target = np.asarray(initial_target_q, dtype=np.float64).reshape(self.config.num_joints)
            self.last_action = (target - self.config.default_q) / self.config.action_scale

    def step(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quat_wxyz: np.ndarray,
        root_pos: np.ndarray,
        motion_time: float,
        ball_pos_local: np.ndarray | None = None,
        reference_command: np.ndarray | None = None,
        previous_target_q: np.ndarray | None = None,
    ) -> HumanXStepResult:
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        gyro = np.asarray(gyro, dtype=np.float64)
        quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64)
        root_pos = np.asarray(root_pos, dtype=np.float64)
        if ball_pos_local is None:
            ball_pos_local = self.reference.ball_local(motion_time, root_pos, quat_wxyz)
        if reference_command is None:
            reference_command = self.reference.command(motion_time, root_pos, quat_wxyz)
        if previous_target_q is None:
            previous_target = self.config.default_q + self.config.action_scale * self.last_action
        else:
            previous_target = np.asarray(previous_target_q, dtype=np.float64).reshape(self.config.num_joints)
        obs = self.obs_builder.build(q, dq, gyro, quat_wxyz, self.last_action, previous_target, ball_pos_local, reference_command)
        action = self.policy(obs)
        abort = self._check(q, dq, gyro, quat_wxyz, action)
        if not np.all(np.isfinite(action)):
            abort = abort or "non-finite action"
            action = np.zeros(self.config.num_joints, dtype=np.float64)
        target_q = self.config.default_q + self.config.action_scale * action
        target_q = np.clip(target_q, self.config.pos_lower, self.config.pos_upper)
        self.last_action = action.copy()
        return HumanXStepResult(action=action, target_q=target_q, obs=obs, reference_command=reference_command, abort=abort)

    def _check(self, q, dq, gyro, quat_wxyz, action) -> str | None:
        if not all(np.all(np.isfinite(x)) for x in (q, dq, gyro, quat_wxyz, action)):
            return "non-finite state or action"
        if abs(np.linalg.norm(quat_wxyz) - 1.0) > 0.05:
            return "bad IMU quaternion norm"
        gravity = projected_gravity(quat_wxyz / np.linalg.norm(quat_wxyz))
        tilt = float(np.arccos(np.clip(-gravity[2], -1.0, 1.0)))
        if tilt > self.max_tilt_rad:
            return f"pelvis tilt {np.degrees(tilt):.1f} deg"
        if np.max(np.abs(action)) > self.max_abs_action:
            return f"action magnitude {np.max(np.abs(action)):.1f}"
        over = np.abs(dq) > self.max_vel_frac * self.config.vel_limit
        if np.any(over):
            j = int(np.argmax(np.abs(dq) / self.config.vel_limit))
            return f"joint velocity {self.config.joint_names[j]} {dq[j]:.1f} rad/s"
        return None
