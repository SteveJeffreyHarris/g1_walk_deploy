from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HumanXConfig:
    bundle_dir: Path
    joint_names: tuple[str, ...]
    default_q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    action_scale: np.ndarray
    effort_limit: np.ndarray
    pos_lower: np.ndarray
    pos_upper: np.ndarray
    vel_limit: np.ndarray
    control_dt: float
    policy_path: Path
    reference_path: Path
    urdf_path: Path
    hand_type: str
    future_steps: tuple[int, ...]
    body_names: tuple[str, ...]
    contact_time: float
    left_thumb_0: float
    right_thumb_0: float

    @classmethod
    def load(cls, bundle_dir: str | Path, config_name: str = "deploy_config.json") -> "HumanXConfig":
        bundle_dir = Path(bundle_dir).resolve()
        data = json.loads((bundle_dir / config_name).read_text(encoding="utf-8"))
        joints = data["joints"]
        policy = data["policy"]
        reference = data["reference"]
        hand = data["hand"]
        timing = data["timing"]
        if policy["input_shape"] != [1, 572] or policy["output_shape"] != [1, 29]:
            raise ValueError(f"unexpected HumanX policy contract: {policy}")
        if len(joints["dof_names"]) != 29:
            raise ValueError("HumanX deployment requires exactly 29 body joints")
        return cls(
            bundle_dir=bundle_dir,
            joint_names=tuple(joints["dof_names"]),
            default_q=np.asarray(joints["default_q"], dtype=np.float64),
            kp=np.asarray(joints["kp"], dtype=np.float64),
            kd=np.asarray(joints["kd"], dtype=np.float64),
            action_scale=np.asarray(joints["action_scale"], dtype=np.float64),
            effort_limit=np.asarray(joints["effort_limit"], dtype=np.float64),
            pos_lower=np.asarray(joints["pos_lower_limit"], dtype=np.float64),
            pos_upper=np.asarray(joints["pos_upper_limit"], dtype=np.float64),
            vel_limit=np.asarray(joints["vel_limit"], dtype=np.float64),
            control_dt=1.0 / float(timing["policy_hz"]),
            policy_path=bundle_dir / policy["onnx"],
            reference_path=bundle_dir / reference.get("motion_file_npz", reference["motion_file"]),
            urdf_path=bundle_dir / data["robot"]["urdf"],
            hand_type=str(data["robot"].get("hand_type", hand.get("type", "unknown"))),
            future_steps=tuple(int(x) for x in reference["future_steps"]),
            body_names=tuple(reference["body_names"]),
            contact_time=float(reference["contact_time"]),
            left_thumb_0=float(hand.get("left_thumb_0", 0.0)),
            right_thumb_0=float(hand.get("right_thumb_0", 0.0)),
        )

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)
