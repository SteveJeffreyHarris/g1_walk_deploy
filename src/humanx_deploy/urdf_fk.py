from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .math_utils import axis_angle_matrix, quat_xyzw_to_matrix


class URDFForwardKinematics:
    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        self.child_joints: dict[str, list[tuple[str, ET.Element]]] = {}
        self.joint_by_name: dict[str, ET.Element] = {}
        for joint in root.findall("joint"):
            name = joint.get("name")
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            self.child_joints.setdefault(parent, []).append((child, joint))
            self.joint_by_name[name] = joint

    @staticmethod
    def _origin(joint: ET.Element) -> np.ndarray:
        origin = joint.find("origin")
        T = np.eye(4)
        if origin is not None:
            T[:3, 3] = [float(x) for x in origin.get("xyz", "0 0 0").split()]
            rpy = [float(x) for x in origin.get("rpy", "0 0 0").split()]
            roll, pitch, yaw = rpy
            Rx = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), roll)
            Ry = axis_angle_matrix(np.array([0.0, 1.0, 0.0]), pitch)
            Rz = axis_angle_matrix(np.array([0.0, 0.0, 1.0]), yaw)
            T[:3, :3] = Rz @ Ry @ Rx
        return T

    def compute(
        self,
        root_pos: np.ndarray,
        root_quat_xyzw: np.ndarray,
        joint_positions: dict[str, float] | np.ndarray,
        joint_names: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        if isinstance(joint_positions, np.ndarray):
            if joint_names is None:
                raise ValueError("joint_names are required when joint_positions is an array")
            q_map = {name: float(joint_positions[i]) for i, name in enumerate(joint_names)}
        else:
            q_map = {str(k): float(v) for k, v in joint_positions.items()}
        root_T = np.eye(4)
        root_T[:3, 3] = np.asarray(root_pos, dtype=np.float64)
        root_T[:3, :3] = quat_xyzw_to_matrix(root_quat_xyzw)
        out: dict[str, np.ndarray] = {}
        stack: list[tuple[str, np.ndarray]] = [("pelvis", root_T)]
        while stack:
            parent_name, parent_T = stack.pop()
            for child_name, joint in self.child_joints.get(parent_name, []):
                T = parent_T @ self._origin(joint)
                if joint.get("type") == "revolute":
                    axis = np.array([float(x) for x in joint.find("axis").get("xyz").split()])
                    T[:3, :3] = T[:3, :3] @ axis_angle_matrix(axis, q_map.get(joint.get("name"), 0.0))
                out[child_name] = T
                stack.append((child_name, T))
        return out
