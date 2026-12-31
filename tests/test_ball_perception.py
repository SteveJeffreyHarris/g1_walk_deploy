from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import (  # noqa: E402
    AprilTagDetection,
    AprilTagDetectorConfig,
    AprilTagGroundDetector,
    BallPerceptionNode,
    BallState,
    BallTrackerConfig,
    Calibration,
    CameraIntrinsics,
    D435NoiseConfig,
    D435NoiseModel,
    DepthLocalizer,
    Detection,
    HsvBallDetector,
    HumanXAdapterConfig,
    HumanXBallObservationAdapter,
    KalmanBallTracker,
    SE3,
    TrackStatus,
)
from ball_perception.node import BallPerceptionConfig  # noqa: E402
from ball_perception.transport import BallStatePublisher, BallStateReader  # noqa: E402


def make_calibration() -> Calibration:
    intr = CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, ppx=320.0, ppy=240.0)
    yaw = math.pi / 2.0
    r = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return Calibration(
        color_intrinsics=intr,
        depth_intrinsics=intr,
        T_world_camera=SE3(np.eye(3), np.array([1.0, 0.0, 0.0])),
        T_world_base=SE3(r, np.array([0.0, 0.0, 0.0])),
    )


class CalibrationTests(unittest.TestCase):
    def test_intrinsics_roundtrip(self) -> None:
        intr = CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0)
        point = np.array([0.2, -0.1, 1.5])
        u, v = intr.project(point)
        np.testing.assert_allclose(intr.deproject(u, v, point[2]), point, atol=1e-9)

    def test_se3_inverse(self) -> None:
        transform = SE3(np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.array([1.0, 2.0, 3.0]))
        combined = transform.inverse() @ transform
        np.testing.assert_allclose(combined.matrix, np.eye(4), atol=1e-9)

    def test_heading_local(self) -> None:
        calibration = make_calibration()
        world_point = np.array([0.0, 1.0, 0.5])
        local = calibration.world_to_heading_local(world_point)
        np.testing.assert_allclose(local, np.array([1.0, 0.0, 0.5]), atol=1e-9)

    def test_calibration_json_roundtrip(self) -> None:
        calibration = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            calibration.save(path)
            loaded = Calibration.load(path)
        np.testing.assert_allclose(loaded.T_world_camera.matrix, calibration.T_world_camera.matrix)
        np.testing.assert_allclose(loaded.T_world_base.matrix, calibration.T_world_base.matrix)


class DetectionAndLocalizationTests(unittest.TestCase):
    def test_basketball_detector(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(image, (320, 240), 25, (0, 80, 255), -1)
        detections = HsvBallDetector().detect(image)
        self.assertGreaterEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0].u, 320.0, delta=2.0)
        self.assertAlmostEqual(detections[0].v, 240.0, delta=2.0)

    def test_depth_localizer(self) -> None:
        intr = CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0)
        depth = np.zeros((480, 640), dtype=np.float32)
        cv2.circle(depth, (320, 240), 20, 1.5, -1)
        detection = Detection(320.0, 240.0, 20.0, 1200.0, 0.9, (300, 220, 40, 40))
        localized = DepthLocalizer(intr).localize(detection, depth)
        self.assertIsNotNone(localized)
        self.assertAlmostEqual(localized.depth_m, 1.5, places=3)
        self.assertGreater(localized.position[2], 1.5)
        self.assertGreater(localized.confidence, 0.5)


class AprilTagTests(unittest.TestCase):
    def test_ground_transform_axis_convention(self) -> None:
        tag0 = AprilTagDetection(
            tag_id=0,
            center_camera=np.array([0.0, 0.0, -1.0]),
            corners_camera=np.zeros((4, 3)),
            rotation_camera_marker=np.eye(3),
            center_depth_m=1.0,
            reprojection_error_px=0.0,
            confidence=1.0,
        )
        tag1 = AprilTagDetection(
            tag_id=1,
            center_camera=np.array([1.0, 0.0, -1.0]),
            corners_camera=np.zeros((4, 3)),
            rotation_camera_marker=np.eye(3),
            center_depth_m=1.0,
            reprojection_error_px=0.0,
            confidence=1.0,
        )
        transform = AprilTagGroundDetector.ground_transform(tag0, tag1)
        np.testing.assert_allclose(transform.matrix, np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]), atol=1e-9)

    def test_synthetic_apriltag_detection(self) -> None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        marker = dictionary.generateImageMarker(7, 200)
        image = np.full((480, 640, 3), 255, dtype=np.uint8)
        image[140:340, 220:420] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        intrinsics = CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0)
        detector = AprilTagGroundDetector(intrinsics, intrinsics, AprilTagDetectorConfig(tag_size_m=0.04))
        detections = detector.detect(image)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].tag_id, 7)
        self.assertGreater(detections[0].center_camera[2], 0.0)


class TrackerTests(unittest.TestCase):
    def test_tracker_estimates_velocity(self) -> None:
        tracker = KalmanBallTracker(BallTrackerConfig(tentative_hits=2))
        tracker.update(10.0, np.array([0.0, 0.0, 1.0]), 0.9, 0.12)
        state = tracker.update(10.1, np.array([0.1, 0.0, 1.0]), 0.9, 0.12)
        self.assertEqual(state.status, TrackStatus.CONFIRMED)
        self.assertAlmostEqual(state.velocity[0], 1.0, delta=0.15)

    def test_tracker_marks_lost(self) -> None:
        tracker = KalmanBallTracker(BallTrackerConfig(tentative_hits=1, lost_timeout_s=0.2))
        tracker.update(10.0, np.array([0.0, 0.0, 1.0]), 0.9, 0.12)
        state = tracker.predict(11.0)
        self.assertEqual(state.status, TrackStatus.LOST)

    def test_ball_state_json_roundtrip(self) -> None:
        state = BallState(
            timestamp=10.0,
            frame_id="camera_color_optical_frame",
            track_id=1,
            status=TrackStatus.CONFIRMED,
            position=np.array([0.0, 0.0, 1.0]),
            velocity=np.array([1.0, 0.0, 0.0]),
            covariance=np.eye(6),
            radius_m=0.12,
            confidence=0.9,
            latency_ms=20.0,
        )
        restored = BallState.from_dict(json.loads(json.dumps(state.to_dict())))
        np.testing.assert_allclose(restored.position, state.position)
        np.testing.assert_allclose(restored.covariance, state.covariance)


class HumanXAdapterTests(unittest.TestCase):
    def test_world_to_local_observation(self) -> None:
        calibration = make_calibration()
        adapter = HumanXBallObservationAdapter(calibration, HumanXAdapterConfig(prediction_horizon_s=0.0))
        state = BallState(
            timestamp=10.0,
            frame_id="camera_color_optical_frame",
            track_id=1,
            status=TrackStatus.CONFIRMED,
            position=np.array([0.0, 0.0, 1.0]),
            velocity=np.zeros(3),
            covariance=np.eye(6),
            radius_m=0.12,
            confidence=0.9,
            latency_ms=20.0,
        )
        observation = adapter.observe(state, calibration.T_world_base, now=10.02)
        self.assertTrue(observation.valid)
        np.testing.assert_allclose(observation.local_position, np.array([0.0, -1.0, 1.0]), atol=1e-9)

    def test_stale_state_rejected(self) -> None:
        calibration = make_calibration()
        adapter = HumanXBallObservationAdapter(calibration)
        observation = adapter.observe(None, calibration.T_world_base, now=10.0)
        self.assertFalse(observation.valid)
        self.assertEqual(observation.reason, "no_state")


class NoiseAndTransportTests(unittest.TestCase):
    def test_noise_dropout(self) -> None:
        model = D435NoiseModel(D435NoiseConfig(dropout_prob=1.0, seed=1))
        observation = model.observe(0.0, np.zeros(3), np.zeros(3), np.zeros(3), 0.0)
        self.assertFalse(observation.valid)

    def test_noise_config_load(self) -> None:
        config = D435NoiseConfig.load(REPO / "configs" / "d435_student_noise_pingpong.json")
        self.assertEqual(config.sample_rate_hz, 30.0)
        self.assertAlmostEqual(config.position_std_m, 0.02)

    def test_unix_socket_transport(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ball.sock")
            reader = BallStateReader(path)
            reader.start()
            try:
                publisher = BallStatePublisher(path)
                state = BallState(
                    timestamp=time.monotonic(),
                    frame_id="camera_color_optical_frame",
                    track_id=1,
                    status=TrackStatus.CONFIRMED,
                    position=np.array([0.0, 0.0, 1.0]),
                    velocity=np.zeros(3),
                    covariance=np.eye(6),
                    radius_m=0.12,
                    confidence=0.9,
                    latency_ms=20.0,
                )
                self.assertTrue(publisher.publish(state))
                publisher.close()
                deadline = time.monotonic() + 1.0
                while reader.latest() is None and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertIsNotNone(reader.latest())
            finally:
                reader.close()


class FakeCamera:
    def __init__(self) -> None:
        self.depth_intrinsics = CameraIntrinsics(480, 640, 500.0, 500.0, 320.0, 240.0)
        self.index = 0

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def read(self):
        color = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(color, (320, 240), 20, (0, 80, 255), -1)
        depth = np.zeros((480, 640), dtype=np.float32)
        cv2.circle(depth, (320, 240), 20, 1.5, -1)
        from ball_perception.camera import FrameBundle

        self.index += 1
        return FrameBundle(100.0 + self.index * 0.033, self.index * 33.0, color, depth, self.index)


class NodeTests(unittest.TestCase):
    def test_node_with_fake_camera(self) -> None:
        calibration = make_calibration()
        node = BallPerceptionNode(
            config=BallPerceptionConfig(publish=False, detector=HsvBallDetector().config),
            calibration=calibration,
            camera=FakeCamera(),
        )
        node.start()
        try:
            first = node.step()
            second = node.step()
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertEqual(second.status, TrackStatus.CONFIRMED)
            self.assertGreater(second.confidence, 0.0)
        finally:
            node.stop()


if __name__ == "__main__":
    unittest.main()
