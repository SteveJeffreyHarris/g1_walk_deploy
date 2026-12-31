"""Adapter from camera-frame BallState to HumanX student observations."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .calibration import Calibration, SE3
from .types import BallState, TrackStatus


class BasePoseProvider(Protocol):
    def current(self) -> SE3 | None:
        """Return T_world_base for the current control tick."""


@dataclass
class FixedBasePoseProvider:
    T_world_base: SE3

    def current(self) -> SE3:
        return self.T_world_base


@dataclass
class HumanXBallObservation:
    timestamp: float
    local_position: np.ndarray
    local_velocity: np.ndarray
    valid: bool
    reason: str
    confidence: float
    source_timestamp: float | None = None

    def __post_init__(self) -> None:
        self.local_position = np.asarray(self.local_position, dtype=np.float64).reshape(3)
        self.local_velocity = np.asarray(self.local_velocity, dtype=np.float64).reshape(3)

    def as_dict(self) -> dict:
        return {
            "timestamp": float(self.timestamp),
            "local_curr_ball_position": self.local_position.tolist(),
            "local_curr_ball_velocity": self.local_velocity.tolist(),
            "valid": bool(self.valid),
            "reason": self.reason,
            "confidence": float(self.confidence),
            "source_timestamp": self.source_timestamp,
        }


@dataclass
class HumanXAdapterConfig:
    max_age_s: float = 0.15
    min_confidence: float = 0.35
    prediction_horizon_s: float = 0.05
    max_speed_mps: float = 35.0
    require_confirmed: bool = True

    def __post_init__(self) -> None:
        if self.max_age_s <= 0.0 or self.prediction_horizon_s < 0.0:
            raise ValueError("invalid HumanX adapter timing")
        if not 0.0 <= self.min_confidence <= 1.0 or self.max_speed_mps <= 0.0:
            raise ValueError("invalid HumanX adapter limits")


class HumanXBallObservationAdapter:
    def __init__(self, calibration: Calibration, config: HumanXAdapterConfig | None = None) -> None:
        self.calibration = calibration
        self.config = config or HumanXAdapterConfig()

    @staticmethod
    def _heading_rotation(T_world_base: SE3) -> np.ndarray:
        yaw = math.atan2(T_world_base.rotation[1, 0], T_world_base.rotation[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def observe(
        self,
        state: BallState | None,
        base_pose: BasePoseProvider | SE3 | None,
        now: float | None = None,
    ) -> HumanXBallObservation:
        now = time.monotonic() if now is None else float(now)
        if state is None:
            return HumanXBallObservation(now, np.zeros(3), np.zeros(3), False, "no_state", 0.0)
        age = now - state.timestamp
        if age > self.config.max_age_s or age < -0.05:
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "stale_or_future_state",
                0.0,
                state.timestamp,
            )
        if self.config.require_confirmed and state.status != TrackStatus.CONFIRMED:
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "track_not_confirmed",
                float(state.confidence),
                state.timestamp,
            )
        if state.confidence < self.config.min_confidence:
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "low_confidence",
                float(state.confidence),
                state.timestamp,
            )
        if not np.isfinite(state.position).all() or not np.isfinite(state.velocity).all():
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "non_finite_state",
                float(state.confidence),
                state.timestamp,
            )

        T_world_base = base_pose.current() if hasattr(base_pose, "current") else base_pose
        if T_world_base is None:
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "base_pose_unavailable",
                float(state.confidence),
                state.timestamp,
            )

        target_timestamp = now + self.config.prediction_horizon_s
        p_camera = state.predicted_position(target_timestamp)
        p_world = self.calibration.T_world_camera.transform(p_camera)
        r_heading = self._heading_rotation(T_world_base)
        p_local = r_heading.T @ (p_world - T_world_base.translation)
        v_local = r_heading.T @ self.calibration.T_world_camera.rotation @ state.velocity
        speed = float(np.linalg.norm(v_local))
        if not np.isfinite(p_local).all() or not np.isfinite(v_local).all() or speed > self.config.max_speed_mps:
            return HumanXBallObservation(
                now,
                np.zeros(3),
                np.zeros(3),
                False,
                "invalid_local_state",
                float(state.confidence),
                state.timestamp,
            )

        return HumanXBallObservation(
            timestamp=now,
            local_position=p_local,
            local_velocity=v_local,
            valid=True,
            reason="ok",
            confidence=float(state.confidence),
            source_timestamp=state.timestamp,
        )
