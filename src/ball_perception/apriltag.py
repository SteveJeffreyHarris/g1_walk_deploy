"""AprilTag detection and two-tag ground-frame estimation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraIntrinsics, SE3


@dataclass
class AprilTagDetectorConfig:
    dictionary_name: str = "DICT_APRILTAG_36h11"
    tag_size_m: float = 0.04
    min_marker_perimeter_rate: float = 0.02
    max_marker_perimeter_rate: float = 4.0
    corner_refinement: bool = True
    depth_patch_radius: int = 2

    def __post_init__(self) -> None:
        if self.tag_size_m <= 0.0:
            raise ValueError("tag_size_m must be positive")
        if self.depth_patch_radius < 0:
            raise ValueError("depth_patch_radius must be non-negative")


@dataclass
class AprilTagDetection:
    tag_id: int
    center_camera: np.ndarray
    corners_camera: np.ndarray
    rotation_camera_marker: np.ndarray
    center_depth_m: float | None
    reprojection_error_px: float
    confidence: float

    def __post_init__(self) -> None:
        self.center_camera = np.asarray(self.center_camera, dtype=np.float64).reshape(3)
        self.corners_camera = np.asarray(self.corners_camera, dtype=np.float64).reshape(4, 3)
        self.rotation_camera_marker = np.asarray(self.rotation_camera_marker, dtype=np.float64).reshape(3, 3)


class AprilTagGroundDetector:
    def __init__(
        self,
        color_intrinsics: CameraIntrinsics,
        depth_intrinsics: CameraIntrinsics,
        config: AprilTagDetectorConfig | None = None,
    ) -> None:
        self.color_intrinsics = color_intrinsics
        self.depth_intrinsics = depth_intrinsics
        self.config = config or AprilTagDetectorConfig()
        if not hasattr(cv2.aruco, self.config.dictionary_name):
            raise ValueError(f"unknown OpenCV ArUco dictionary: {self.config.dictionary_name}")
        self._dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.config.dictionary_name))
        params = cv2.aruco.DetectorParameters()
        params.minMarkerPerimeterRate = self.config.min_marker_perimeter_rate
        params.maxMarkerPerimeterRate = self.config.max_marker_perimeter_rate
        if self.config.corner_refinement:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, params)

    def _depth_at(self, depth_aligned: np.ndarray, u: float, v: float) -> float | None:
        if depth_aligned is None or depth_aligned.size == 0:
            return None
        height, width = depth_aligned.shape[:2]
        radius = self.config.depth_patch_radius
        x0, x1 = max(0, int(u) - radius), min(width, int(u) + radius + 1)
        y0, y1 = max(0, int(v) - radius), min(height, int(v) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        patch = depth_aligned[y0:y1, x0:x1].astype(np.float64)
        if np.issubdtype(depth_aligned.dtype, np.integer):
            patch *= self.depth_intrinsics.depth_scale
        valid = patch[np.isfinite(patch) & (patch > 0.1) & (patch < 5.0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def detect(self, color_bgr: np.ndarray, depth_aligned: np.ndarray | None = None) -> list[AprilTagDetection]:
        if color_bgr is None or color_bgr.size == 0:
            return []
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _rejected = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []

        half = self.config.tag_size_m / 2.0
        object_points = np.array(
            [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
            dtype=np.float64,
        )
        detections: list[AprilTagDetection] = []
        for marker_corners, marker_id in zip(corners, ids.reshape(-1)):
            image_points = np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.color_intrinsics.matrix,
                None,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if not ok or not np.isfinite(tvec).all():
                continue
            rotation, _ = cv2.Rodrigues(rvec)
            center = np.asarray(tvec, dtype=np.float64).reshape(3)
            corners_camera = (rotation @ object_points.T).T + center
            projected, _ = cv2.projectPoints(object_points, rvec, tvec, self.color_intrinsics.matrix, None)
            reprojection = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - image_points) ** 2, axis=1))))
            center_pixel = image_points.mean(axis=0)
            depth_m = self._depth_at(depth_aligned, float(center_pixel[0]), float(center_pixel[1])) if depth_aligned is not None else None
            perimeter = float(cv2.arcLength(image_points.astype(np.float32), True))
            size_score = float(np.clip((perimeter - 8.0) / 80.0, 0.0, 1.0))
            error_score = float(np.clip(1.0 - reprojection / 3.0, 0.0, 1.0))
            confidence = float(np.clip(0.55 * size_score + 0.45 * error_score, 0.0, 1.0))
            detections.append(
                AprilTagDetection(
                    tag_id=int(marker_id),
                    center_camera=center,
                    corners_camera=corners_camera,
                    rotation_camera_marker=rotation,
                    center_depth_m=depth_m,
                    reprojection_error_px=reprojection,
                    confidence=confidence,
                )
            )
        detections.sort(key=lambda d: d.tag_id)
        return detections

    @staticmethod
    def ground_transform(tag0: AprilTagDetection, tag1: AprilTagDetection) -> SE3:
        p0 = tag0.center_camera
        p1 = tag1.center_camera
        if np.linalg.norm(p1 - p0) < 1e-6:
            raise ValueError("AprilTag centers coincide")

        n0 = tag0.rotation_camera_marker[:, 2]
        n1 = tag1.rotation_camera_marker[:, 2]
        if np.dot(n0, -p0) < 0.0:
            n0 = -n0
        if np.dot(n1, -p1) < 0.0:
            n1 = -n1
        if np.dot(n0, n1) < 0.8:
            raise ValueError("AprilTag surface normals disagree; tags may not be on one plane")
        normal = n0 + n1
        normal /= np.linalg.norm(normal)

        x_axis = p1 - p0
        x_axis = x_axis - normal * np.dot(x_axis, normal)
        if np.linalg.norm(x_axis) < 1e-6:
            raise ValueError("AprilTag center line is parallel to the ground normal")
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(normal, x_axis)
        y_axis /= np.linalg.norm(y_axis)
        rotation = np.vstack((x_axis, y_axis, normal))
        translation = -rotation @ p0
        return SE3(rotation, translation)


def draw_tag_overlay(
    image: np.ndarray,
    color_intrinsics: CameraIntrinsics,
    detections: list[AprilTagDetection],
) -> np.ndarray:
    output = image.copy()
    for detection in detections:
        corners = np.array([color_intrinsics.project(p) for p in detection.corners_camera], dtype=np.int32)
        cv2.polylines(output, [corners], True, (0, 255, 0), 2)
        center = color_intrinsics.project(detection.center_camera)
        cv2.circle(output, (int(center[0]), int(center[1])), 4, (0, 0, 255), -1)
        label = f"id={detection.tag_id} z={detection.center_camera[2]:.3f}m"
        cv2.putText(output, label, (int(center[0]) + 6, int(center[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return output
