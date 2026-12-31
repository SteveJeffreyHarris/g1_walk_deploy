"""Hough-circle basketball detector for low-texture/color-ambiguous scenes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Detection


@dataclass
class HoughBallDetectorConfig:
    dp: float = 1.2
    min_dist_px: float = 100.0
    param1: float = 70.0
    param2: float = 35.0
    min_radius_px: float = 25.0
    max_radius_px: float = 100.0
    min_v_px: float = 80.0
    radius_scale: float = 1.15
    max_detections: int = 4

    def __post_init__(self) -> None:
        if self.dp <= 0.0 or self.min_dist_px <= 0.0:
            raise ValueError("invalid Hough geometry")
        if self.min_radius_px <= 0.0 or self.max_radius_px < self.min_radius_px:
            raise ValueError("invalid Hough radius range")
        if self.radius_scale <= 0.0:
            raise ValueError("radius_scale must be positive")


class HoughBallDetector:
    def __init__(self, config: HoughBallDetectorConfig | None = None) -> None:
        self.config = config or HoughBallDetectorConfig()

    def detect(self, color_bgr: np.ndarray) -> list[Detection]:
        if color_bgr is None or color_bgr.size == 0:
            return []
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=self.config.dp,
            minDist=self.config.min_dist_px,
            param1=self.config.param1,
            param2=self.config.param2,
            minRadius=int(self.config.min_radius_px),
            maxRadius=int(self.config.max_radius_px),
        )
        if circles is None:
            return []
        detections: list[Detection] = []
        height, width = gray.shape[:2]
        for u, v, radius in circles[0]:
            if v < self.config.min_v_px or v > height or u < 0 or u > width:
                continue
            radius_scaled = float(radius) * self.config.radius_scale
            if radius_scaled > self.config.max_radius_px * 1.5:
                continue
            bbox = (
                int(max(0, u - radius_scaled)),
                int(max(0, v - radius_scaled)),
                int(min(width, u + radius_scaled) - max(0, u - radius_scaled)),
                int(min(height, v + radius_scaled) - max(0, v - radius_scaled)),
            )
            detections.append(
                Detection(
                    u=float(u),
                    v=float(v),
                    radius_px=radius_scaled,
                    area_px=float(np.pi * radius_scaled * radius_scaled),
                    confidence=0.75,
                    bbox=bbox,
                )
            )
        detections.sort(key=lambda d: d.radius_px, reverse=True)
        return detections[: self.config.max_detections]
