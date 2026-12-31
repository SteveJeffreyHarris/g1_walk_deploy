"""Color-based ball detectors for basketball and table-tennis profiles."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Detection


@dataclass
class BallDetectorConfig:
    sport: str = "basketball"
    hsv_ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
        ((0, 70, 35), (28, 255, 255)),
        ((165, 70, 35), (179, 255, 255)),
    )
    min_area_px: float = 40.0
    max_area_fraction: float = 0.25
    min_radius_px: float = 3.0
    max_radius_px: float = 400.0
    min_circularity: float = 0.55
    min_extent: float = 0.55
    morph_kernel: int = 5
    blur_kernel: int = 5
    max_detections: int = 8

    def __post_init__(self) -> None:
        if self.sport not in {"basketball", "pingpong"}:
            raise ValueError("sport must be 'basketball' or 'pingpong'")
        if self.morph_kernel <= 0 or self.blur_kernel <= 0:
            raise ValueError("kernel sizes must be positive")

    @classmethod
    def basketball(cls) -> "BallDetectorConfig":
        return cls(
            sport="basketball",
            hsv_ranges=(
                ((0, 30, 15), (32, 255, 255)),
                ((160, 30, 15), (179, 255, 255)),
            ),
            min_area_px=300.0,
            min_radius_px=8.0,
            min_circularity=0.38,
            min_extent=0.38,
        )

    @classmethod
    def pingpong(cls) -> "BallDetectorConfig":
        return cls(
            sport="pingpong",
            hsv_ranges=(
                ((0, 0, 175), (179, 75, 255)),
                ((0, 80, 60), (25, 255, 255)),
            ),
            min_area_px=12.0,
            min_radius_px=2.0,
            max_radius_px=80.0,
            min_circularity=0.50,
            min_extent=0.55,
            morph_kernel=3,
            blur_kernel=3,
        )

    def to_dict(self) -> dict:
        return {
            "sport": self.sport,
            "hsv_ranges": [[list(lo), list(hi)] for lo, hi in self.hsv_ranges],
            "min_area_px": self.min_area_px,
            "max_area_fraction": self.max_area_fraction,
            "min_radius_px": self.min_radius_px,
            "max_radius_px": self.max_radius_px,
            "min_circularity": self.min_circularity,
            "min_extent": self.min_extent,
            "morph_kernel": self.morph_kernel,
            "blur_kernel": self.blur_kernel,
            "max_detections": self.max_detections,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BallDetectorConfig":
        values = dict(data)
        if "hsv_ranges" in values:
            values["hsv_ranges"] = tuple((tuple(lo), tuple(hi)) for lo, hi in values["hsv_ranges"])
        return cls(**values)


class HsvBallDetector:
    def __init__(self, config: BallDetectorConfig | None = None) -> None:
        self.config = config or BallDetectorConfig.basketball()
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel, self.config.morph_kernel),
        )

    def detect(
        self,
        color_bgr: np.ndarray,
        roi: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        if color_bgr is None or color_bgr.size == 0:
            return []
        if color_bgr.ndim != 3 or color_bgr.shape[2] != 3:
            raise ValueError("color_bgr must be an HxWx3 BGR image")

        height, width = color_bgr.shape[:2]
        x0, y0, x1, y1 = self._clip_roi(roi, width, height)
        image = color_bgr[y0:y1, x0:x1]
        if image.size == 0:
            return []

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if self.config.blur_kernel > 1:
            hsv = cv2.GaussianBlur(hsv, (self.config.blur_kernel, self.config.blur_kernel), 0)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self.config.hsv_ranges:
            mask |= cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        max_area = float(width * height) * self.config.max_area_fraction
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.config.min_area_px or area > max_area:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 1e-6:
                continue
            circularity = 4.0 * math_pi * area / (perimeter * perimeter)
            if circularity < self.config.min_circularity:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < self.config.min_radius_px or radius > self.config.max_radius_px:
                continue
            circle_area = math_pi * radius * radius
            if circle_area <= 1e-6:
                continue
            extent = area / circle_area
            if extent < self.config.min_extent:
                continue

            bx, by, bw, bh = cv2.boundingRect(contour)
            confidence = float(np.clip(0.65 * circularity + 0.35 * extent, 0.0, 1.0))
            detections.append(
                Detection(
                    u=float(cx + x0),
                    v=float(cy + y0),
                    radius_px=float(radius),
                    area_px=area,
                    confidence=confidence,
                    bbox=(int(bx + x0), int(by + y0), int(bw), int(bh)),
                )
            )

        detections.sort(key=lambda d: (d.confidence, d.area_px), reverse=True)
        return detections[: self.config.max_detections]

    @staticmethod
    def _clip_roi(roi: tuple[int, int, int, int] | None, width: int, height: int) -> tuple[int, int, int, int]:
        if roi is None:
            return 0, 0, width, height
        x0, y0, x1, y1 = (int(v) for v in roi)
        return max(0, x0), max(0, y0), min(width, x1), min(height, y1)


math_pi = float(np.pi)
