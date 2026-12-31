"""Depth-based 3-D ball localization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraIntrinsics
from .types import Detection


@dataclass
class DepthLocalizerConfig:
    min_depth_m: float = 0.25
    max_depth_m: float = 3.5
    roi_scale: float = 1.6
    min_valid_pixels: int = 3
    center_fraction: float = 0.55
    max_depth_spread_ratio: float = 0.45
    correct_radius: bool = True
    known_radius_m: float | None = None
    max_depth_radius_ratio: float = 1.3

    def __post_init__(self) -> None:
        if self.min_depth_m <= 0.0 or self.max_depth_m <= self.min_depth_m:
            raise ValueError("invalid depth range")
        if self.roi_scale < 1.0:
            raise ValueError("roi_scale must be >= 1")
        if not 0.0 < self.center_fraction <= 1.0:
            raise ValueError("center_fraction must be in (0, 1]")
        if self.max_depth_spread_ratio <= 0.0:
            raise ValueError("max_depth_spread_ratio must be positive")
        if self.known_radius_m is not None and self.known_radius_m <= 0.0:
            raise ValueError("known_radius_m must be positive")
        if self.max_depth_radius_ratio < 1.0:
            raise ValueError("max_depth_radius_ratio must be >= 1")


@dataclass
class LocalizedBall:
    position: np.ndarray
    radius_m: float
    depth_m: float
    confidence: float
    pixel: tuple[float, float]
    depth_source: str = "depth"


class DepthLocalizer:
    def __init__(self, intrinsics: CameraIntrinsics, config: DepthLocalizerConfig | None = None) -> None:
        self.intrinsics = intrinsics
        self.config = config or DepthLocalizerConfig()

    def _monocular(self, detection: Detection) -> LocalizedBall | None:
        if self.config.known_radius_m is None:
            return None
        depth = float(self.intrinsics.fx * self.config.known_radius_m / max(detection.radius_px, 1.0))
        depth = float(np.clip(depth, self.config.min_depth_m, self.config.max_depth_m))
        position = self.intrinsics.deproject(detection.u, detection.v, depth)
        if self.config.correct_radius:
            position[2] += self.config.known_radius_m
        return LocalizedBall(
            position=position,
            radius_m=float(self.config.known_radius_m),
            depth_m=depth,
            confidence=float(np.clip(detection.confidence * 0.75, 0.0, 1.0)),
            pixel=(float(detection.u), float(detection.v)),
            depth_source="monocular_radius",
        )

    def localize(self, detection: Detection, depth_aligned: np.ndarray | None) -> LocalizedBall | None:
        if depth_aligned is None or depth_aligned.size == 0:
            return self._monocular(detection)
        if depth_aligned.ndim != 2:
            raise ValueError("depth_aligned must be a 2-D array")

        height, width = depth_aligned.shape[:2]
        radius = max(detection.radius_px, 1.0)
        x0 = max(0, int(detection.u - radius * self.config.roi_scale))
        y0 = max(0, int(detection.v - radius * self.config.roi_scale))
        x1 = min(width, int(detection.u + radius * self.config.roi_scale) + 1)
        y1 = min(height, int(detection.v + radius * self.config.roi_scale) + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        patch = depth_aligned[y0:y1, x0:x1].astype(np.float64)
        if np.issubdtype(depth_aligned.dtype, np.integer):
            patch *= float(self.intrinsics.depth_scale)
        valid = np.isfinite(patch) & (patch >= self.config.min_depth_m) & (patch <= self.config.max_depth_m)
        if int(valid.sum()) < self.config.min_valid_pixels:
            return self._monocular(detection)

        yy, xx = np.mgrid[y0:y1, x0:x1]
        center_distance = np.hypot(xx - detection.u, yy - detection.v)
        center_mask = valid & (center_distance <= radius * self.config.center_fraction)
        if int(center_mask.sum()) >= self.config.min_valid_pixels:
            samples = patch[center_mask]
        else:
            samples = patch[valid]

        depth = float(np.median(samples))
        if not np.isfinite(depth) or depth <= 0.0:
            return None

        p10, p90 = np.percentile(samples, [10.0, 90.0])
        spread = float(p90 - p10)
        spread_ratio = spread / max(depth, 1e-6)
        spread_score = float(np.clip(1.0 - spread_ratio / self.config.max_depth_spread_ratio, 0.0, 1.0))
        valid_ratio = float(samples.size / max(int(valid.sum()), 1))
        confidence = float(np.clip(detection.confidence * (0.55 + 0.45 * valid_ratio) * spread_score, 0.0, 1.0))
        if confidence <= 0.0:
            return self._monocular(detection)

        radius_m = float(radius * depth / self.intrinsics.fx)
        if self.config.known_radius_m is not None:
            radius_ratio = radius_m / self.config.known_radius_m
            if radius_ratio > self.config.max_depth_radius_ratio or radius_ratio < 1.0 / self.config.max_depth_radius_ratio:
                return self._monocular(detection)
        position = self.intrinsics.deproject(detection.u, detection.v, depth)
        if self.config.correct_radius:
            position[2] += radius_m

        return LocalizedBall(
            position=position,
            radius_m=radius_m,
            depth_m=depth,
            confidence=confidence,
            pixel=(float(detection.u), float(detection.v)),
        )


def draw_localization(
    image: np.ndarray,
    detection: Detection | None,
    localized: LocalizedBall | None,
    label: str | None = None,
) -> np.ndarray:
    """Draw detection/localization overlays without mutating the input image."""

    output = image.copy()
    if detection is not None:
        x, y, w, h = detection.bbox
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.circle(output, (int(detection.u), int(detection.v)), max(1, int(detection.radius_px)), (0, 255, 0), 1)
    if localized is not None:
        text = label or f"z={localized.depth_m:.3f}m r={localized.radius_m:.3f}m"
        cv2.putText(output, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return output
