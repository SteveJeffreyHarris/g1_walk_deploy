"""Data types shared by the D435 ball-perception node and its consumers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class TrackStatus(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


@dataclass
class Detection:
    """A 2-D ball detection in the aligned color image."""

    u: float
    v: float
    radius_px: float
    area_px: float
    confidence: float
    bbox: tuple[int, int, int, int] = field(default_factory=lambda: (0, 0, 0, 0))


@dataclass
class BallState:
    """Timestamped ball state in the camera optical frame.

    ``timestamp`` is host ``time.monotonic()`` seconds.  ``device_timestamp_ms``
    keeps the original RealSense timestamp for offline synchronization.
    """

    timestamp: float
    frame_id: str
    track_id: int
    status: TrackStatus
    position: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray
    radius_m: float
    confidence: float
    latency_ms: float
    pixel: tuple[float, float] | None = None
    depth_m: float | None = None
    device_timestamp_ms: float | None = None

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.covariance = np.asarray(self.covariance, dtype=np.float64).reshape(6, 6)
        if not isinstance(self.status, TrackStatus):
            self.status = TrackStatus(self.status)

    @property
    def valid(self) -> bool:
        return (
            self.status == TrackStatus.CONFIRMED
            and np.isfinite(self.position).all()
            and np.isfinite(self.velocity).all()
            and np.isfinite(self.covariance).all()
            and self.confidence >= 0.0
        )

    def predicted_position(self, target_timestamp: float) -> np.ndarray:
        dt = float(target_timestamp) - float(self.timestamp)
        if dt < 0.0:
            return self.position.copy()
        return self.position + self.velocity * dt

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": float(self.timestamp),
            "frame_id": self.frame_id,
            "track_id": int(self.track_id),
            "status": self.status.value,
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "covariance": self.covariance.tolist(),
            "radius_m": float(self.radius_m),
            "confidence": float(self.confidence),
            "latency_ms": float(self.latency_ms),
            "pixel": None if self.pixel is None else [float(self.pixel[0]), float(self.pixel[1])],
            "depth_m": None if self.depth_m is None else float(self.depth_m),
            "device_timestamp_ms": None if self.device_timestamp_ms is None else float(self.device_timestamp_ms),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BallState":
        pixel = data.get("pixel")
        depth_m = data.get("depth_m")
        device_timestamp_ms = data.get("device_timestamp_ms")
        return cls(
            timestamp=float(data["timestamp"]),
            frame_id=str(data["frame_id"]),
            track_id=int(data["track_id"]),
            status=TrackStatus(data["status"]),
            position=np.asarray(data["position"], dtype=np.float64),
            velocity=np.asarray(data["velocity"], dtype=np.float64),
            covariance=np.asarray(data["covariance"], dtype=np.float64),
            radius_m=float(data["radius_m"]),
            confidence=float(data["confidence"]),
            latency_ms=float(data["latency_ms"]),
            pixel=None if pixel is None else (float(pixel[0]), float(pixel[1])),
            depth_m=None if depth_m is None else float(depth_m),
            device_timestamp_ms=None if device_timestamp_ms is None else float(device_timestamp_ms),
        )
