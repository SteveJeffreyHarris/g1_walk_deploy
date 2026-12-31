"""Depth-based basketball detection above a marker-defined ground plane."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraIntrinsics, SE3
from .types import Detection


@dataclass
class GroundPlaneBallDetectorConfig:
    min_height_m: float = 0.035
    max_height_m: float = 0.60
    min_area_px: float = 120.0
    max_area_fraction: float = 0.20
    min_circularity: float = 0.25
    min_extent: float = 0.25
    morph_kernel: int = 5
    detection_width: int = 640
    workspace_x_m: tuple[float, float] = (-2.0, 2.0)
    workspace_y_m: tuple[float, float] = (-1.0, 2.0)

    def __post_init__(self) -> None:
        if self.min_height_m < 0.0 or self.max_height_m <= self.min_height_m:
            raise ValueError("invalid height range")
        if self.min_area_px <= 0.0 or self.detection_width <= 0:
            raise ValueError("invalid area/detection width")
        if self.morph_kernel <= 0:
            raise ValueError("morph_kernel must be positive")


class GroundPlaneBallDetector:
    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        config: GroundPlaneBallDetectorConfig | None = None,
    ) -> None:
        self.intrinsics = intrinsics
        self.config = config or GroundPlaneBallDetectorConfig()

    def detect(self, depth_aligned: np.ndarray, T_world_camera: SE3) -> list[Detection]:
        if depth_aligned is None or depth_aligned.size == 0:
            return []
        height, width = depth_aligned.shape[:2]
        scale = self.config.detection_width / float(width)
        detection_height = max(1, int(round(height * scale)))
        depth = cv2.resize(depth_aligned, (self.config.detection_width, detection_height), interpolation=cv2.INTER_NEAREST)
        depth_m = depth.astype(np.float32)
        if np.issubdtype(depth_aligned.dtype, np.integer):
            depth_m *= float(self.intrinsics.depth_scale)

        fx = self.intrinsics.fx * scale
        fy = self.intrinsics.fy * scale
        ppx = self.intrinsics.ppx * scale
        ppy = self.intrinsics.ppy * scale
        yy, xx = np.mgrid[0:detection_height, 0:self.config.detection_width].astype(np.float32)
        valid = np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 5.0)
        x_camera = (xx - ppx) * depth_m / fx
        y_camera = (yy - ppy) * depth_m / fy
        z_camera = depth_m
        r = T_world_camera.rotation
        t = T_world_camera.translation
        x_world = r[0, 0] * x_camera + r[0, 1] * y_camera + r[0, 2] * z_camera + t[0]
        y_world = r[1, 0] * x_camera + r[1, 1] * y_camera + r[1, 2] * z_camera + t[1]
        z_world = r[2, 0] * x_camera + r[2, 1] * y_camera + r[2, 2] * z_camera + t[2]

        mask = (
            valid
            & (z_world >= self.config.min_height_m)
            & (z_world <= self.config.max_height_m)
            & (x_world >= self.config.workspace_x_m[0])
            & (x_world <= self.config.workspace_x_m[1])
            & (y_world >= self.config.workspace_y_m[0])
            & (y_world <= self.config.workspace_y_m[1])
        ).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.morph_kernel, self.config.morph_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        max_area = float(self.config.detection_width * detection_height) * self.config.max_area_fraction
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.config.min_area_px or area > max_area:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 1e-6:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < self.config.min_circularity:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            extent = area / float(bw * bh)
            if extent < self.config.min_extent:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0.0:
                continue
            u = moments["m10"] / moments["m00"] / scale
            v = moments["m01"] / moments["m00"] / scale
            radius = 0.5 * max(bw, bh) / scale
            confidence = float(np.clip(0.55 + 0.45 * circularity, 0.0, 1.0))
            detections.append(
                Detection(
                    u=float(u),
                    v=float(v),
                    radius_px=float(radius),
                    area_px=area / (scale * scale),
                    confidence=confidence,
                    bbox=(int(bx / scale), int(by / scale), int(bw / scale), int(bh / scale)),
                )
            )
        detections.sort(key=lambda d: (d.confidence, d.area_px), reverse=True)
        return detections
