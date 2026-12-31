#!/usr/bin/env python3
"""Record a short real-camera basketball localization test."""

from __future__ import annotations

import argparse
import csv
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
    BallPerceptionConfig,
    BallPerceptionNode,
    BallDetectorConfig,
    RealSenseD435Camera,
    TrackStatus,
    identity_calibration,
)
from ball_perception.camera import D435CameraConfig  # noqa: E402
from ball_perception.localizer import draw_localization  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("deploy_artifacts/reports/basketball_test"))
    parser.add_argument("--serial", default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--wait", action="store_true", help="wait for Enter before starting the timed test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seconds <= 0.0:
        raise ValueError("seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.wait:
        input("Place the basketball in front of the D435i, then press Enter...")

    camera = RealSenseD435Camera(D435CameraConfig(serial_number=args.serial))
    camera.start()
    calibration = identity_calibration(camera.color_intrinsics, camera.depth_intrinsics)
    config = BallPerceptionConfig(
        detector=BallDetectorConfig.basketball(),
        publish=False,
        display=False,
        use_tracking_roi=False,
    )
    rows = []
    latencies = []
    confirmed = 0
    frames = 0
    first_snapshot = None
    last_snapshot = None
    start = time.monotonic()
    with BallPerceptionNode(config=config, calibration=calibration, camera=camera) as node:
        while time.monotonic() - start < args.seconds:
            state = node.step()
            if state is None:
                continue
            frames += 1
            latencies.append(state.latency_ms)
            if state.status == TrackStatus.CONFIRMED and state.confidence >= 0.2:
                confirmed += 1
                if first_snapshot is None:
                    first_snapshot = node.last_frame.color_bgr.copy()
                last_snapshot = node.last_frame.color_bgr.copy()
            rows.append(
                [
                    state.timestamp,
                    state.status.value,
                    *state.position.tolist(),
                    *state.velocity.tolist(),
                    state.confidence,
                    state.latency_ms,
                    "" if state.pixel is None else state.pixel[0],
                    "" if state.pixel is None else state.pixel[1],
                    "" if state.depth_m is None else state.depth_m,
                ]
            )
            if args.display and node.last_frame is not None:
                cv2.imshow(
                    "basketball localization test",
                    draw_localization(node.last_frame.color_bgr, node.last_detection, None, state.status.value),
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    csv_path = args.output / "samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "status", "x", "y", "z", "vx", "vy", "vz", "confidence", "latency_ms", "u", "v", "depth_m"])
        writer.writerows(rows)
    if first_snapshot is not None:
        cv2.imwrite(str(args.output / "first_detection.png"), first_snapshot)
    if last_snapshot is not None:
        cv2.imwrite(str(args.output / "last_detection.png"), last_snapshot)
    if args.display:
        cv2.destroyAllWindows()

    latencies_np = np.asarray(latencies, dtype=np.float64)
    report = {
        "frames": frames,
        "confirmed_frames": confirmed,
        "confirmed_rate": float(confirmed / frames) if frames else 0.0,
        "latency_ms_mean": float(latencies_np.mean()) if frames else None,
        "latency_ms_p95": float(np.percentile(latencies_np, 95)) if frames else None,
        "csv": str(csv_path),
        "camera_profile": {"color": [640, 480, 30], "depth": [640, 480, 30]},
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
