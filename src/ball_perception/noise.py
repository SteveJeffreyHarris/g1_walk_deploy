"""D435-like observation-noise model for HumanX student training."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class D435NoiseConfig:
    sample_rate_hz: float = 60.0
    latency_mean_ms: float = 35.0
    latency_std_ms: float = 10.0
    latency_max_ms: float = 100.0
    position_std_m: float = 0.02
    velocity_std_mps: float = 0.15
    dropout_prob: float = 0.03
    dropout_duration_mean_s: float = 0.08
    base_position_std_m: float = 0.01
    base_yaw_std_deg: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if self.latency_mean_ms < 0.0 or self.latency_std_ms < 0.0 or self.latency_max_ms < 0.0:
            raise ValueError("latency values must be non-negative")
        if self.position_std_m < 0.0 or self.velocity_std_mps < 0.0:
            raise ValueError("noise standard deviations must be non-negative")
        if not 0.0 <= self.dropout_prob <= 1.0 or self.dropout_duration_mean_s <= 0.0:
            raise ValueError("invalid dropout configuration")
        if self.base_position_std_m < 0.0 or self.base_yaw_std_deg < 0.0:
            raise ValueError("base calibration noise must be non-negative")

    @classmethod
    def basketball(cls) -> "D435NoiseConfig":
        return cls(sample_rate_hz=30.0, latency_mean_ms=40.0, position_std_m=0.025, dropout_prob=0.02)

    @classmethod
    def pingpong(cls) -> "D435NoiseConfig":
        return cls(sample_rate_hz=30.0, latency_mean_ms=40.0, position_std_m=0.02, dropout_prob=0.04)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "D435NoiseConfig":
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "D435NoiseConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class NoisyBallObservation:
    timestamp: float
    position: np.ndarray
    velocity: np.ndarray
    valid: bool
    latency_ms: float
    base_position: np.ndarray
    base_yaw_rad: float

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.base_position = np.asarray(self.base_position, dtype=np.float64).reshape(3)


class D435NoiseModel:
    def __init__(self, config: D435NoiseConfig | None = None) -> None:
        self.config = config or D435NoiseConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._dropout_until = float("-inf")

    def observe(
        self,
        timestamp: float,
        true_position: np.ndarray,
        true_velocity: np.ndarray,
        base_position: np.ndarray,
        base_yaw_rad: float,
    ) -> NoisyBallObservation:
        p = np.asarray(true_position, dtype=np.float64).reshape(3)
        v = np.asarray(true_velocity, dtype=np.float64).reshape(3)
        base_p = np.asarray(base_position, dtype=np.float64).reshape(3)
        latency_ms = float(
            np.clip(
                self._rng.normal(self.config.latency_mean_ms, self.config.latency_std_ms),
                0.0,
                self.config.latency_max_ms,
            )
        )
        delayed_position = p - v * (latency_ms / 1000.0)
        delayed_position = delayed_position + self._rng.normal(0.0, self.config.position_std_m, size=3)
        noisy_velocity = v + self._rng.normal(0.0, self.config.velocity_std_mps, size=3)
        noisy_base = base_p + self._rng.normal(0.0, self.config.base_position_std_m, size=3)
        noisy_yaw = base_yaw_rad + np.deg2rad(self._rng.normal(0.0, self.config.base_yaw_std_deg))

        valid = True
        if timestamp >= self._dropout_until and self._rng.random() < self.config.dropout_prob:
            duration = max(1.0 / self.config.sample_rate_hz, self._rng.exponential(self.config.dropout_duration_mean_s))
            self._dropout_until = timestamp + duration
        if timestamp < self._dropout_until:
            valid = False

        return NoisyBallObservation(
            timestamp=float(timestamp),
            position=delayed_position,
            velocity=noisy_velocity,
            valid=valid,
            latency_ms=latency_ms,
            base_position=noisy_base,
            base_yaw_rad=float(noisy_yaw),
        )
