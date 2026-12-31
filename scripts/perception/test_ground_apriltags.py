#!/usr/bin/env python3
"""Detect two ground AprilTags and estimate a tag-based world transform."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import (  # noqa: E402
    AprilTagDetectorConfig,
    AprilTagGroundDetector,
    RealSenseD435Camera,
    draw_tag_overlay,
)
from ball_perception.camera import D435CameraConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag-id0", type=int, default=0)
    parser.add_argument("--tag-id1", type=int, default=1)
    parser.add_argument("--tag-size", type=float, default=0.04, help="printed black-square side length in meters")
    parser.add_argument("--dictionary", default="DICT_APRILTAG_36h11")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("deploy_artifacts/reports/apriltag_test"))
    parser.add_argument("--serial", default=None)
    parser.add_argument("--color-only", action="store_true")
    parser.add_argument("--color-width", type=int, default=640)
    parser.add_argument("--color-height", type=int, default=480)
    parser.add_argument("--color-fps", type=int, default=30)
    parser.add_argument("--exposure-us", type=int, default=100)
    parser.add_argument("--auto-exposure", action="store_true")
    parser.add_argument("--min-marker-perimeter-rate", type=float, default=0.01)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--wait", action="store_true", help="wait for Enter before starting the timed test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tag_id0 == args.tag_id1:
        raise ValueError("tag IDs must be different")
    if args.seconds <= 0.0 or args.tag_size <= 0.0:
        raise ValueError("seconds and tag size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.wait:
        input(f"Place AprilTag {args.tag_id0} and {args.tag_id1} flat on the ground in view, then press Enter...")

    camera = RealSenseD435Camera(
        D435CameraConfig(
            serial_number=args.serial,
            color_width=args.color_width,
            color_height=args.color_height,
            color_fps=args.color_fps,
            enable_depth=not args.color_only,
            color_auto_exposure=args.auto_exposure,
            color_exposure_us=args.exposure_us,
        )
    )
    camera.start()
    detector = AprilTagGroundDetector(
        camera.color_intrinsics,
        camera.depth_intrinsics or camera.color_intrinsics,
        AprilTagDetectorConfig(
            dictionary_name=args.dictionary,
            tag_size_m=args.tag_size,
            min_marker_perimeter_rate=args.min_marker_perimeter_rate,
        ),
    )
    seen0 = 0
    seen1 = 0
    frames = 0
    both_frames = 0
    centers0 = []
    centers1 = []
    transform = None
    snapshot = None
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.seconds:
            frame = camera.read()
            if frame is None:
                continue
            frames += 1
            detections = detector.detect(frame.color_bgr, frame.depth_aligned)
            by_id = {d.tag_id: d for d in detections}
            d0 = by_id.get(args.tag_id0)
            d1 = by_id.get(args.tag_id1)
            if d0 is not None:
                seen0 += 1
                centers0.append(d0.center_camera)
            if d1 is not None:
                seen1 += 1
                centers1.append(d1.center_camera)
            if d0 is not None and d1 is not None:
                both_frames += 1
                transform = detector.ground_transform(d0, d1)
                snapshot = draw_tag_overlay(frame.color_bgr, camera.color_intrinsics, detections)
            if args.display:
                display = draw_tag_overlay(frame.color_bgr, camera.color_intrinsics, detections)
                cv2.imshow("ground AprilTag test", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.stop()
        if args.display:
            cv2.destroyAllWindows()

    if snapshot is not None:
        cv2.imwrite(str(args.output / "apriltags.png"), snapshot)
    report = {
        "frames": frames,
        "tag0": {"id": args.tag_id0, "seen_frames": seen0, "seen_rate": seen0 / frames if frames else 0.0},
        "tag1": {"id": args.tag_id1, "seen_frames": seen1, "seen_rate": seen1 / frames if frames else 0.0},
        "both_seen_frames": both_frames,
        "both_seen_rate": both_frames / frames if frames else 0.0,
        "tag_size_m": args.tag_size,
        "dictionary": args.dictionary,
        "camera_profile": {
            "color": [args.color_width, args.color_height, args.color_fps],
            "depth_enabled": not args.color_only,
            "auto_exposure": args.auto_exposure,
            "exposure_us": args.exposure_us,
        },
    }
    if centers0:
        report["tag0"]["center_camera_mean"] = np.mean(np.asarray(centers0), axis=0).tolist()
    if centers1:
        report["tag1"]["center_camera_mean"] = np.mean(np.asarray(centers1), axis=0).tolist()
    if transform is not None:
        report["T_world_camera"] = transform.to_dict()
        report["tag_distance_m"] = float(np.linalg.norm(np.mean(centers0, axis=0) - np.mean(centers1, axis=0)))
    else:
        report["T_world_camera"] = None
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
