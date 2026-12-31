"""Real-time ball and robot localization in a marker-defined ground frame."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .apriltag import AprilTagDetection, AprilTagDetectorConfig, AprilTagGroundDetector
from .calibration import SE3
from .camera import D435CameraConfig, FrameBundle, RealSenseD435Camera
from .detector import BallDetectorConfig, HsvBallDetector
from .hough_detector import HoughBallDetector
from .localizer import DepthLocalizer, DepthLocalizerConfig
from .tracker import BallTrackerConfig, KalmanBallTracker
from .types import Detection, TrackStatus


@dataclass
class FieldState:
    timestamp: float
    ball_camera: np.ndarray
    ball_world: np.ndarray
    ball_velocity_world: np.ndarray
    ball_valid: bool
    world_valid: bool
    base_position_world: np.ndarray
    base_rotation_world: np.ndarray
    T_world_camera: np.ndarray
    tag_ids: list[int]
    confidence: float
    latency_ms: float
    world_age_ms: float
    pixel: tuple[float, float] | None = None
    depth_m: float | None = None

    def __post_init__(self) -> None:
        self.ball_camera = np.asarray(self.ball_camera, dtype=np.float64).reshape(3)
        self.ball_world = np.asarray(self.ball_world, dtype=np.float64).reshape(3)
        self.ball_velocity_world = np.asarray(self.ball_velocity_world, dtype=np.float64).reshape(3)
        self.base_position_world = np.asarray(self.base_position_world, dtype=np.float64).reshape(3)
        self.base_rotation_world = np.asarray(self.base_rotation_world, dtype=np.float64).reshape(3, 3)
        self.T_world_camera = np.asarray(self.T_world_camera, dtype=np.float64).reshape(4, 4)

    def to_dict(self) -> dict:
        return {
            "timestamp": float(self.timestamp),
            "ball_camera": self.ball_camera.tolist(),
            "ball_world": self.ball_world.tolist(),
            "ball_velocity_world": self.ball_velocity_world.tolist(),
            "ball_valid": bool(self.ball_valid),
            "world_valid": bool(self.world_valid),
            "base_position_world": self.base_position_world.tolist(),
            "base_rotation_world": self.base_rotation_world.tolist(),
            "T_world_camera": self.T_world_camera.tolist(),
            "tag_ids": list(self.tag_ids),
            "confidence": float(self.confidence),
            "latency_ms": float(self.latency_ms),
            "world_age_ms": float(self.world_age_ms),
            "pixel": None if self.pixel is None else [float(self.pixel[0]), float(self.pixel[1])],
            "depth_m": None if self.depth_m is None else float(self.depth_m),
        }


@dataclass
class FieldLocalizationConfig:
    tag0_id: int = 0
    tag1_id: int = 1
    robot_tag_id: int | None = None
    T_marker_base: SE3 | None = None
    max_world_age_s: float = 0.75
    camera: D435CameraConfig = field(
        default_factory=lambda: D435CameraConfig(
            color_width=640,
            color_height=480,
            color_fps=30,
            depth_width=640,
            depth_height=480,
            depth_fps=30,
            color_auto_exposure=False,
            color_exposure_us=200,
        )
    )
    detector: BallDetectorConfig = field(default_factory=BallDetectorConfig.basketball)
    apriltag: AprilTagDetectorConfig = field(
        default_factory=lambda: AprilTagDetectorConfig(
            dictionary_name="DICT_6X6_50",
            tag_size_m=0.08,
            min_marker_perimeter_rate=0.005,
        )
    )
    localizer: DepthLocalizerConfig = field(
        default_factory=lambda: DepthLocalizerConfig(known_radius_m=0.12, max_depth_radius_ratio=1.3)
    )
    tracker: BallTrackerConfig = field(default_factory=BallTrackerConfig)


class FieldLocalizationNode:
    def __init__(self, config: FieldLocalizationConfig | None = None, camera: RealSenseD435Camera | None = None) -> None:
        self.config = config or FieldLocalizationConfig()
        self.camera = camera or RealSenseD435Camera(self.config.camera)
        self.ball_detector = HoughBallDetector()
        self.color_detector = HsvBallDetector(self.config.detector)
        self.tracker = KalmanBallTracker(self.config.tracker)
        self.tag_detector: AprilTagGroundDetector | None = None
        self.localizer: DepthLocalizer | None = None
        self.T_world_camera: SE3 | None = None
        self.T_world_base: SE3 | None = None
        self.world_timestamp: float | None = None
        self.base_timestamp: float | None = None
        self.last_frame: FrameBundle | None = None
        self.last_ball_detection: Detection | None = None
        self.last_tag_detections: list[AprilTagDetection] = []
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self.camera.start()
        if self.camera.color_intrinsics is None:
            raise RuntimeError("color intrinsics unavailable")
        if self.camera.depth_intrinsics is None:
            raise RuntimeError("field localization requires depth")
        self.tag_detector = AprilTagGroundDetector(
            self.camera.color_intrinsics,
            self.camera.depth_intrinsics,
            self.config.apriltag,
        )
        self.localizer = DepthLocalizer(self.camera.color_intrinsics, self.config.localizer)
        self._running = True

    @staticmethod
    def _detection_to_camera_pose(detection: AprilTagDetection) -> SE3:
        return SE3(detection.rotation_camera_marker, detection.center_camera)

    def _update_ground_frame(self, detections: list[AprilTagDetection], timestamp: float) -> None:
        by_id = {d.tag_id: d for d in detections}
        tag0 = by_id.get(self.config.tag0_id)
        tag1 = by_id.get(self.config.tag1_id)
        if tag0 is not None and tag1 is not None:
            self.T_world_camera = self.tag_detector.ground_transform(tag0, tag1)
            self.world_timestamp = float(timestamp)

        if self.config.robot_tag_id is not None and self.T_world_camera is not None:
            robot_marker = by_id.get(self.config.robot_tag_id)
            if robot_marker is not None:
                T_camera_marker = self._detection_to_camera_pose(robot_marker)
                T_world_marker = self.T_world_camera @ T_camera_marker
                if self.config.T_marker_base is not None:
                    self.T_world_base = T_world_marker @ self.config.T_marker_base
                else:
                    self.T_world_base = T_world_marker
                self.base_timestamp = float(timestamp)

    def _select_ball_detection(self, detections: list[Detection]) -> Detection | None:
        if not detections:
            return None
        if self.tracker.pixel is None or self.tracker.status == TrackStatus.LOST:
            return detections[0]
        predicted = np.asarray(self.tracker.pixel, dtype=np.float64)
        return min(detections, key=lambda d: (d.u - predicted[0]) ** 2 + (d.v - predicted[1]) ** 2)

    def step(self) -> FieldState:
        if not self._running:
            raise RuntimeError("field localization node is not running")
        frame = self.camera.read()
        if frame is None:
            raise RuntimeError("camera frame timeout")
        self.last_frame = frame

        self.last_tag_detections = self.tag_detector.detect(frame.color_bgr, frame.depth_aligned)
        self._update_ground_frame(self.last_tag_detections, frame.timestamp)

        ball_detections = self.ball_detector.detect(frame.color_bgr)
        if not ball_detections:
            ball_detections = self.color_detector.detect(frame.color_bgr)
        self.last_ball_detection = self._select_ball_detection(ball_detections)
        localized = None
        if self.last_ball_detection is not None:
            localized = self.localizer.localize(self.last_ball_detection, frame.depth_aligned)

        if localized is not None:
            ball_state = self.tracker.update(
                timestamp=frame.timestamp,
                position=localized.position,
                confidence=localized.confidence,
                radius_m=localized.radius_m,
                pixel=localized.pixel,
                depth_m=localized.depth_m,
                device_timestamp_ms=frame.device_timestamp_ms,
            )
        else:
            ball_state = self.tracker.predict(frame.timestamp)

        ball_valid = (
            ball_state.status == TrackStatus.CONFIRMED
            and ball_state.confidence >= 0.2
            and np.isfinite(ball_state.position).all()
        )
        world_valid = self.T_world_camera is not None
        world_age_ms = float("inf")
        if world_valid:
            world_age_ms = max(0.0, (frame.timestamp - float(self.world_timestamp)) * 1000.0)
            world_valid = world_age_ms <= self.config.max_world_age_s * 1000.0
            ball_world = self.T_world_camera.transform(ball_state.position)
            velocity_world = self.T_world_camera.rotation @ ball_state.velocity
            T_world_camera = self.T_world_camera.matrix
        else:
            ball_world = np.full(3, np.nan)
            velocity_world = np.full(3, np.nan)
            T_world_camera = np.full((4, 4), np.nan)

        base_position = np.full(3, np.nan)
        base_rotation = np.full((3, 3), np.nan)
        if self.T_world_base is not None:
            base_age_ms = max(0.0, (frame.timestamp - float(self.base_timestamp)) * 1000.0)
            if base_age_ms <= self.config.max_world_age_s * 1000.0:
                base_position = self.T_world_base.translation
                base_rotation = self.T_world_base.rotation

        return FieldState(
            timestamp=frame.timestamp,
            ball_camera=ball_state.position,
            ball_world=ball_world,
            ball_velocity_world=velocity_world,
            ball_valid=ball_valid,
            world_valid=world_valid,
            base_position_world=base_position,
            base_rotation_world=base_rotation,
            T_world_camera=T_world_camera,
            tag_ids=sorted(d.tag_id for d in self.last_tag_detections),
            confidence=ball_state.confidence,
            latency_ms=max(0.0, (time.monotonic() - frame.timestamp) * 1000.0),
            world_age_ms=world_age_ms,
            pixel=ball_state.pixel,
            depth_m=ball_state.depth_m,
        )

    def stop(self) -> None:
        if self._running:
            self.camera.stop()
        self._running = False

    def __enter__(self) -> "FieldLocalizationNode":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
