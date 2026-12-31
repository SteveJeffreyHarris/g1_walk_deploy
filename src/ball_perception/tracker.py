"""Single-ball Kalman tracking with confidence and stale-state handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import BallState, TrackStatus


@dataclass
class BallTrackerConfig:
    process_accel_std: float = 2.0
    measurement_std_m: float = 0.025
    gate_chi2: float = 18.0
    tentative_hits: int = 2
    lost_timeout_s: float = 0.35
    max_speed_mps: float = 35.0
    initial_covariance_pos: float = 0.04
    initial_covariance_vel: float = 1.0

    def __post_init__(self) -> None:
        if self.process_accel_std <= 0.0 or self.measurement_std_m <= 0.0:
            raise ValueError("tracker noise values must be positive")
        if self.gate_chi2 <= 0.0 or self.lost_timeout_s <= 0.0 or self.max_speed_mps <= 0.0:
            raise ValueError("invalid tracker limits")
        if self.tentative_hits < 1:
            raise ValueError("tentative_hits must be >= 1")


class KalmanBallTracker:
    """Constant-velocity 6-D Kalman filter for one ball.

    State order is ``[x, y, z, vx, vy, vz]`` in the camera optical frame.
    The first version deliberately favors stability over a full ballistic model;
    the student can be trained with the resulting noise and dropouts.
    """

    def __init__(self, config: BallTrackerConfig | None = None, track_id: int = 1) -> None:
        self.config = config or BallTrackerConfig()
        self.track_id = track_id
        self.timestamp: float | None = None
        self.last_measurement_timestamp: float | None = None
        self.last_measurement_position: np.ndarray | None = None
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.zeros((6, 6), dtype=np.float64)
        self.status = TrackStatus.LOST
        self.hits = 0
        self.misses = 0
        self.confidence = 0.0
        self.radius_m = 0.0
        self.pixel: tuple[float, float] | None = None
        self.depth_m: float | None = None
        self.device_timestamp_ms: float | None = None

    def _reset(self, timestamp: float, position: np.ndarray) -> None:
        self.timestamp = float(timestamp)
        self.last_measurement_timestamp = float(timestamp)
        self.last_measurement_position = np.asarray(position, dtype=np.float64).reshape(3).copy()
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = self.last_measurement_position
        self.P = np.zeros((6, 6), dtype=np.float64)
        self.P[:3, :3] = np.eye(3) * self.config.initial_covariance_pos**2
        self.P[3:, 3:] = np.eye(3) * self.config.initial_covariance_vel**2
        self.hits = 1
        self.misses = 0
        self.status = (
            TrackStatus.CONFIRMED
            if self.hits >= self.config.tentative_hits
            else TrackStatus.TENTATIVE
        )

    def _predict_to(self, timestamp: float) -> None:
        if self.timestamp is None:
            return
        dt = max(0.0, float(timestamp) - float(self.timestamp))
        f = np.eye(6, dtype=np.float64)
        f[0, 3] = f[1, 4] = f[2, 5] = dt
        q = np.zeros((6, 6), dtype=np.float64)
        q_accel = self.config.process_accel_std**2
        q[:3, :3] = np.eye(3) * (0.5 * q_accel * dt * dt)
        q[:3, 3:] = np.eye(3) * (q_accel * dt)
        q[3:, :3] = np.eye(3) * (q_accel * dt)
        q[3:, 3:] = np.eye(3) * q_accel
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q
        self.timestamp = float(timestamp)
        speed = float(np.linalg.norm(self.x[3:]))
        if speed > self.config.max_speed_mps:
            self.x[3:] *= self.config.max_speed_mps / speed

    def update(
        self,
        timestamp: float,
        position: np.ndarray,
        confidence: float,
        radius_m: float,
        pixel: tuple[float, float] | None = None,
        depth_m: float | None = None,
        device_timestamp_ms: float | None = None,
    ) -> BallState:
        measurement = np.asarray(position, dtype=np.float64).reshape(3)
        if not np.isfinite(measurement).all() or not np.isfinite(timestamp):
            raise ValueError("measurement and timestamp must be finite")

        accepted = False
        if self.timestamp is None or self.status == TrackStatus.LOST:
            self._reset(timestamp, measurement)
            accepted = True
        else:
            if self.hits == 1 and self.last_measurement_position is not None and self.last_measurement_timestamp is not None:
                dt = float(timestamp) - float(self.last_measurement_timestamp)
                if dt > 1e-6:
                    self.x[3:] = (measurement - self.last_measurement_position) / dt
            self._predict_to(timestamp)
            h = np.zeros((3, 6), dtype=np.float64)
            h[:, :3] = np.eye(3)
            innovation = measurement - h @ self.x
            measurement_std = self.config.measurement_std_m / max(float(confidence), 0.15)
            r = np.eye(3) * measurement_std**2
            s = h @ self.P @ h.T + r
            try:
                mahalanobis = float(innovation @ np.linalg.solve(s, innovation))
            except np.linalg.LinAlgError:
                mahalanobis = float("inf")
            if mahalanobis > self.config.gate_chi2:
                self.misses += 1
                if self.timestamp - float(self.last_measurement_timestamp) > self.config.lost_timeout_s:
                    self.status = TrackStatus.LOST
            else:
                k = self.P @ h.T @ np.linalg.inv(s)
                self.x = self.x + k @ innovation
                self.P = (np.eye(6) - k @ h) @ self.P
                self.P = 0.5 * (self.P + self.P.T)
                self.hits += 1
                self.misses = 0
                self.last_measurement_timestamp = float(timestamp)
                self.last_measurement_position = measurement.copy()
                self.status = (
                    TrackStatus.CONFIRMED
                    if self.hits >= self.config.tentative_hits
                    else TrackStatus.TENTATIVE
                )
                accepted = True

        if accepted:
            self.confidence = float(np.clip(confidence, 0.0, 1.0))
            self.radius_m = float(radius_m)
            self.pixel = pixel
            self.depth_m = depth_m
            self.device_timestamp_ms = device_timestamp_ms
        return self.state_at(timestamp, frame_id="camera_color_optical_frame", latency_ms=0.0)

    def predict(self, timestamp: float) -> BallState:
        if self.timestamp is None:
            return BallState(
                timestamp=float(timestamp),
                frame_id="camera_color_optical_frame",
                track_id=self.track_id,
                status=TrackStatus.LOST,
                position=np.zeros(3),
                velocity=np.zeros(3),
                covariance=np.eye(6),
                radius_m=0.0,
                confidence=0.0,
                latency_ms=0.0,
            )
        self._predict_to(timestamp)
        if self.timestamp - float(self.last_measurement_timestamp) > self.config.lost_timeout_s:
            self.status = TrackStatus.LOST
        return self.state_at(timestamp, frame_id="camera_color_optical_frame", latency_ms=0.0)

    def state_at(self, timestamp: float, frame_id: str, latency_ms: float) -> BallState:
        if self.timestamp is None:
            return self.predict(timestamp)
        dt = max(0.0, float(timestamp) - float(self.timestamp))
        f = np.eye(6, dtype=np.float64)
        f[0, 3] = f[1, 4] = f[2, 5] = dt
        x = f @ self.x
        p = f @ self.P @ f.T
        return BallState(
            timestamp=float(timestamp),
            frame_id=frame_id,
            track_id=self.track_id,
            status=self.status,
            position=x[:3].copy(),
            velocity=x[3:].copy(),
            covariance=p,
            radius_m=self.radius_m,
            confidence=self.confidence,
            latency_ms=float(latency_ms),
            pixel=self.pixel,
            depth_m=self.depth_m,
            device_timestamp_ms=self.device_timestamp_ms,
        )
