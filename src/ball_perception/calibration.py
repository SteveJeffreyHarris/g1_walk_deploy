"""Camera intrinsics, rigid transforms, and calibration-file handling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    depth_scale: float = 0.001

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width and height must be positive")
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("camera focal lengths must be positive")
        if self.depth_scale <= 0.0:
            raise ValueError("depth_scale must be positive")

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def deproject(self, u: float, v: float, depth_m: float) -> np.ndarray:
        if not np.isfinite(depth_m) or depth_m <= 0.0:
            raise ValueError("depth_m must be finite and positive")
        x = (float(u) - self.ppx) * float(depth_m) / self.fx
        y = (float(v) - self.ppy) * float(depth_m) / self.fy
        return np.array([x, y, float(depth_m)], dtype=np.float64)

    def project(self, point_camera: np.ndarray) -> tuple[float, float]:
        p = np.asarray(point_camera, dtype=np.float64).reshape(3)
        if p[2] <= 0.0:
            raise ValueError("point must be in front of the camera")
        return (
            float(self.fx * p[0] / p[2] + self.ppx),
            float(self.fy * p[1] / p[2] + self.ppy),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "ppx": self.ppx,
            "ppy": self.ppy,
            "depth_scale": self.depth_scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            ppx=float(data["ppx"]),
            ppy=float(data["ppy"]),
            depth_scale=float(data.get("depth_scale", 0.001)),
        )


@dataclass
class SE3:
    """Rigid transform mapping points from ``child`` to ``parent``."""

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.asarray(self.translation, dtype=np.float64).reshape(3)
        if not np.isfinite(self.rotation).all() or not np.isfinite(self.translation).all():
            raise ValueError("SE3 contains non-finite values")
        if not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5):
            raise ValueError("SE3 rotation is not orthonormal")
        if not np.isclose(np.linalg.det(self.rotation), 1.0, atol=1e-5):
            raise ValueError("SE3 rotation determinant is not +1")

    @classmethod
    def identity(cls) -> "SE3":
        return cls(np.eye(3), np.zeros(3))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "SE3":
        m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        return cls(m[:3, :3], m[:3, 3])

    @property
    def matrix(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.translation
        return m

    def inverse(self) -> "SE3":
        r_inv = self.rotation.T
        t_inv = -r_inv @ self.translation
        return SE3(r_inv, t_inv)

    def __matmul__(self, other: "SE3") -> "SE3":
        return SE3(self.rotation @ other.rotation, self.rotation @ other.translation + self.translation)

    def transform(self, point_child: np.ndarray) -> np.ndarray:
        p = np.asarray(point_child, dtype=np.float64).reshape(3)
        return self.rotation @ p + self.translation

    def transform_many(self, points_child: np.ndarray) -> np.ndarray:
        points = np.asarray(points_child, dtype=np.float64).reshape(-1, 3)
        return points @ self.rotation.T + self.translation

    def to_dict(self) -> dict[str, Any]:
        return {"rotation": self.rotation.tolist(), "translation": self.translation.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SE3":
        return cls(np.asarray(data["rotation"], dtype=np.float64), np.asarray(data["translation"], dtype=np.float64))


@dataclass
class Calibration:
    color_intrinsics: CameraIntrinsics
    depth_intrinsics: CameraIntrinsics
    T_world_camera: SE3
    T_world_base: SE3 | None = None
    T_color_depth: SE3 | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def camera_to_world(self, point_camera: np.ndarray) -> np.ndarray:
        return self.T_world_camera.transform(point_camera)

    def world_to_base(self, point_world: np.ndarray) -> np.ndarray:
        if self.T_world_base is None:
            raise ValueError("T_world_base is not set")
        return self.T_world_base.inverse().transform(point_world)

    def world_to_heading_local(self, point_world: np.ndarray) -> np.ndarray:
        if self.T_world_base is None:
            raise ValueError("T_world_base is not set")
        p_world = np.asarray(point_world, dtype=np.float64).reshape(3)
        yaw = math.atan2(self.T_world_base.rotation[1, 0], self.T_world_base.rotation[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        r_heading = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return r_heading.T @ (p_world - self.T_world_base.translation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "color_intrinsics": self.color_intrinsics.to_dict(),
            "depth_intrinsics": self.depth_intrinsics.to_dict(),
            "T_world_camera": self.T_world_camera.to_dict(),
            "T_world_base": None if self.T_world_base is None else self.T_world_base.to_dict(),
            "T_color_depth": None if self.T_color_depth is None else self.T_color_depth.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        base = data.get("T_world_base")
        color_depth = data.get("T_color_depth")
        return cls(
            color_intrinsics=CameraIntrinsics.from_dict(data["color_intrinsics"]),
            depth_intrinsics=CameraIntrinsics.from_dict(data["depth_intrinsics"]),
            T_world_camera=SE3.from_dict(data["T_world_camera"]),
            T_world_base=None if base is None else SE3.from_dict(base),
            T_color_depth=None if color_depth is None else SE3.from_dict(color_depth),
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
