"""RealSense D435i capture with lazy SDK import for offline/test environments."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .calibration import CameraIntrinsics


@dataclass
class FrameBundle:
    timestamp: float
    device_timestamp_ms: float
    color_bgr: np.ndarray
    depth_aligned: np.ndarray | None
    frame_number: int = 0


@dataclass
class D435CameraConfig:
    serial_number: str | None = None
    color_width: int = 640
    color_height: int = 480
    color_fps: int = 30
    depth_width: int = 640
    depth_height: int = 480
    depth_fps: int = 30
    align_depth_to_color: bool = True
    enable_depth: bool = True
    enable_emitter: bool = True
    timeout_ms: int = 5000
    color_auto_exposure: bool = True
    color_exposure_us: int = 100
    color_gain: float = 16.0
    color_auto_white_balance: bool = True
    color_white_balance: int = 4600

    def __post_init__(self) -> None:
        if min(self.color_width, self.color_height, self.depth_width, self.depth_height) <= 0:
            raise ValueError("camera dimensions must be positive")
        if self.color_fps <= 0 or self.depth_fps <= 0 or self.timeout_ms <= 0:
            raise ValueError("camera fps and timeout must be positive")
        if self.color_exposure_us <= 0 or self.color_gain < 0.0 or self.color_white_balance <= 0:
            raise ValueError("invalid color exposure/gain/white-balance settings")


class RealSenseD435Camera:
    def __init__(self, config: D435CameraConfig | None = None) -> None:
        self.config = config or D435CameraConfig()
        self._rs: Any = None
        self._pipeline: Any = None
        self._profile: Any = None
        self._align: Any = None
        self._depth_scale: float = 0.001
        self._running = False
        self._frame_number = 0
        self.color_intrinsics: CameraIntrinsics | None = None
        self.depth_intrinsics: CameraIntrinsics | None = None

    def start(self) -> None:
        if self._running:
            return
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 is required for live D435 capture; install librealsense2 and pyrealsense2"
            ) from exc

        self._rs = rs
        pipeline = rs.pipeline()
        cfg = rs.config()
        if self.config.serial_number:
            cfg.enable_device(self.config.serial_number)
        cfg.enable_stream(
            rs.stream.color,
            self.config.color_width,
            self.config.color_height,
            rs.format.bgr8,
            self.config.color_fps,
        )
        if self.config.enable_depth:
            cfg.enable_stream(
                rs.stream.depth,
                self.config.depth_width,
                self.config.depth_height,
                rs.format.z16,
                self.config.depth_fps,
            )
        self._profile = pipeline.start(cfg)
        self._pipeline = pipeline

        device = self._profile.get_device()
        if self.config.enable_depth:
            depth_sensor = device.first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())
            if not self.config.enable_emitter:
                depth_sensor.set_option(rs.option.emitter_enabled, 0.0)

        color_sensor = device.first_color_sensor()
        if not self.config.color_auto_exposure:
            self._set_option(color_sensor, rs.option.enable_auto_exposure, 0.0)
            self._set_option(color_sensor, rs.option.exposure, float(self.config.color_exposure_us))
            self._set_option(color_sensor, rs.option.gain, float(self.config.color_gain))
        if not self.config.color_auto_white_balance:
            self._set_option(color_sensor, rs.option.enable_auto_white_balance, 0.0)
            self._set_option(color_sensor, rs.option.white_balance, float(self.config.color_white_balance))

        color_stream = self._profile.get_stream(rs.stream.color)
        color_intr = color_stream.as_video_stream_profile().get_intrinsics()
        self.color_intrinsics = self._to_intrinsics(color_intr)
        self.depth_intrinsics = None
        if self.config.enable_depth:
            depth_stream = self._profile.get_stream(rs.stream.depth)
            depth_intr = depth_stream.as_video_stream_profile().get_intrinsics()
            self.depth_intrinsics = self._to_intrinsics(depth_intr)
            if self.config.align_depth_to_color:
                self._align = rs.align(rs.stream.color)
        self._running = True

    @staticmethod
    def _set_option(sensor: Any, option: Any, value: float) -> None:
        try:
            sensor.set_option(option, value)
        except (AttributeError, RuntimeError):
            pass

    def _to_intrinsics(self, intrinsics: Any) -> CameraIntrinsics:
        return CameraIntrinsics(
            width=int(intrinsics.width),
            height=int(intrinsics.height),
            fx=float(intrinsics.fx),
            fy=float(intrinsics.fy),
            ppx=float(intrinsics.ppx),
            ppy=float(intrinsics.ppy),
            depth_scale=self._depth_scale,
        )

    def read(self) -> FrameBundle | None:
        if not self._running or self._pipeline is None:
            raise RuntimeError("camera is not running")
        try:
            frames = self._pipeline.wait_for_frames(self.config.timeout_ms)
        except Exception:
            return None
        if self._align is not None:
            frames = self._align.process(frames)
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        depth_frame = frames.get_depth_frame() if self.config.enable_depth else None
        if self.config.enable_depth and not depth_frame:
            return None

        color_bgr = np.asanyarray(color_frame.get_data())
        depth_aligned = np.asanyarray(depth_frame.get_data()) if depth_frame is not None else None
        self._frame_number += 1
        return FrameBundle(
            timestamp=time.monotonic(),
            device_timestamp_ms=float(color_frame.get_timestamp()),
            color_bgr=color_bgr,
            depth_aligned=depth_aligned,
            frame_number=self._frame_number,
        )

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
        self._pipeline = None
        self._profile = None
        self._align = None
        self._running = False

    def __enter__(self) -> "RealSenseD435Camera":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
