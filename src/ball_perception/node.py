"""D435 ball-perception node orchestration."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibration import Calibration, CameraIntrinsics, SE3
from .camera import D435CameraConfig, FrameBundle, RealSenseD435Camera
from .detector import BallDetectorConfig, HsvBallDetector
from .humanx import HumanXBallObservationAdapter, HumanXAdapterConfig
from .localizer import DepthLocalizer, DepthLocalizerConfig, draw_localization
from .tracker import BallTrackerConfig, KalmanBallTracker
from .transport import BallStatePublisher
from .types import BallState, Detection, TrackStatus


@dataclass
class BallPerceptionConfig:
    calibration_path: str | None = None
    socket_path: str = "/tmp/g1_ball_state.sock"
    frame_id: str = "camera_color_optical_frame"
    camera: D435CameraConfig = field(default_factory=D435CameraConfig)
    detector: BallDetectorConfig = field(default_factory=BallDetectorConfig.basketball)
    localizer: DepthLocalizerConfig = field(default_factory=DepthLocalizerConfig)
    tracker: BallTrackerConfig = field(default_factory=BallTrackerConfig)
    humanx: HumanXAdapterConfig = field(default_factory=HumanXAdapterConfig)
    use_tracking_roi: bool = True
    tracking_roi_margin_px: int = 140
    display: bool = False
    publish: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "BallPerceptionConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        camera = dict(data.get("camera", {}))
        detector = dict(data.get("detector", {}))
        localizer = dict(data.get("localizer", {}))
        tracker = dict(data.get("tracker", {}))
        humanx = dict(data.get("humanx", {}))
        return cls(
            calibration_path=data.get("calibration_path"),
            socket_path=data.get("socket_path", "/tmp/g1_ball_state.sock"),
            frame_id=data.get("frame_id", "camera_color_optical_frame"),
            camera=D435CameraConfig(**camera),
            detector=BallDetectorConfig.from_dict(detector),
            localizer=DepthLocalizerConfig(**localizer),
            tracker=BallTrackerConfig(**tracker),
            humanx=HumanXAdapterConfig(**humanx),
            use_tracking_roi=bool(data.get("use_tracking_roi", True)),
            tracking_roi_margin_px=int(data.get("tracking_roi_margin_px", 140)),
            display=bool(data.get("display", False)),
            publish=bool(data.get("publish", True)),
        )

    def to_json(self, path: str | Path) -> None:
        data: dict[str, Any] = {
            "calibration_path": self.calibration_path,
            "socket_path": self.socket_path,
            "frame_id": self.frame_id,
            "camera": self.camera.__dict__,
            "detector": self.detector.to_dict(),
            "localizer": self.localizer.__dict__,
            "tracker": self.tracker.__dict__,
            "humanx": self.humanx.__dict__,
            "use_tracking_roi": self.use_tracking_roi,
            "tracking_roi_margin_px": self.tracking_roi_margin_px,
            "display": self.display,
            "publish": self.publish,
        }
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class BallPerceptionNode:
    def __init__(
        self,
        config: BallPerceptionConfig | None = None,
        calibration: Calibration | None = None,
        camera: Any = None,
    ) -> None:
        self.config = config or BallPerceptionConfig()
        self.calibration = calibration
        if self.calibration is None and self.config.calibration_path:
            self.calibration = Calibration.load(self.config.calibration_path)
        if self.calibration is None:
            raise ValueError("calibration is required, or set calibration_path")

        self.camera = camera or RealSenseD435Camera(self.config.camera)
        self.detector = HsvBallDetector(self.config.detector)
        depth_intrinsics = getattr(self.camera, "depth_intrinsics", None) or self.calibration.depth_intrinsics
        self.localizer = DepthLocalizer(depth_intrinsics, self.config.localizer)
        self.tracker = KalmanBallTracker(self.config.tracker)
        self.humanx_adapter = HumanXBallObservationAdapter(self.calibration, self.config.humanx)
        self.publisher = BallStatePublisher(self.config.socket_path) if self.config.publish else None
        self._stop = threading.Event()
        self._running = False
        self.last_state: BallState | None = None
        self.last_detection: Detection | None = None
        self.last_frame: FrameBundle | None = None

    def start(self) -> None:
        if self._running:
            return
        if hasattr(self.camera, "start"):
            self.camera.start()
        camera_depth_intrinsics = getattr(self.camera, "depth_intrinsics", None)
        if camera_depth_intrinsics is not None:
            self.localizer.intrinsics = camera_depth_intrinsics
        self._running = True

    def _tracking_roi(self, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
        if not self.config.use_tracking_roi or self.last_state is None or self.last_state.pixel is None:
            return None
        if self.last_state.status == TrackStatus.LOST:
            return None
        height, width = shape[:2]
        u, v = self.last_state.pixel
        margin = self.config.tracking_roi_margin_px
        return (
            max(0, int(u - margin)),
            max(0, int(v - margin)),
            min(width, int(u + margin) + 1),
            min(height, int(v + margin) + 1),
        )

    @staticmethod
    def _select_detection(detections: list[Detection], state: BallState | None) -> Detection | None:
        if not detections:
            return None
        if state is None or state.pixel is None or state.status == TrackStatus.LOST:
            return detections[0]
        predicted_pixel = np.asarray(state.pixel, dtype=np.float64)
        return min(
            detections,
            key=lambda d: (d.u - predicted_pixel[0]) ** 2 + (d.v - predicted_pixel[1]) ** 2,
        )

    def step(self) -> BallState | None:
        if not self._running:
            raise RuntimeError("node is not running")
        frame: FrameBundle | None = self.camera.read()
        if frame is None:
            return None

        roi = self._tracking_roi(frame.color_bgr.shape)
        detections = self.detector.detect(frame.color_bgr, roi=roi)
        detection = self._select_detection(detections, self.last_state)
        localized = None
        if detection is not None:
            localized = self.localizer.localize(detection, frame.depth_aligned)

        if localized is not None:
            state = self.tracker.update(
                timestamp=frame.timestamp,
                position=localized.position,
                confidence=localized.confidence,
                radius_m=localized.radius_m,
                pixel=localized.pixel,
                depth_m=localized.depth_m,
                device_timestamp_ms=frame.device_timestamp_ms,
            )
        else:
            state = self.tracker.predict(frame.timestamp)
            state.device_timestamp_ms = frame.device_timestamp_ms
            if self.tracker.timestamp is not None:
                elapsed = frame.timestamp - float(self.tracker.last_measurement_timestamp)
                if elapsed > self.config.tracker.lost_timeout_s:
                    state.status = TrackStatus.LOST
                    state.confidence = 0.0

        state.frame_id = self.config.frame_id
        state.latency_ms = max(0.0, (time.monotonic() - frame.timestamp) * 1000.0)
        self.last_state = state
        self.last_detection = detection
        self.last_frame = frame
        if self.publisher is not None:
            self.publisher.publish(state)
        return state

    def run(self) -> None:
        self.start()
        try:
            while not self._stop.is_set():
                state = self.step()
                if self.config.display and state is not None and self.last_frame is not None:
                    cv2.imshow(
                        "D435 ball tracker",
                        draw_localization(self.last_frame.color_bgr, self.last_detection, None, state.status.value),
                    )
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        if self._running and hasattr(self.camera, "stop"):
            self.camera.stop()
        if self.publisher is not None:
            self.publisher.close()
        self._running = False

    def __enter__(self) -> "BallPerceptionNode":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def identity_calibration(
    color: CameraIntrinsics,
    depth: CameraIntrinsics,
    T_world_camera: SE3 | None = None,
    T_world_base: SE3 | None = None,
) -> Calibration:
    return Calibration(
        color_intrinsics=color,
        depth_intrinsics=depth,
        T_world_camera=T_world_camera or SE3.identity(),
        T_world_base=T_world_base,
        metadata={"note": "identity world transform; replace with calibrated extrinsics before world-frame use"},
    )
