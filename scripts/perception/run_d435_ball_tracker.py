#!/usr/bin/env python3
"""Run the standalone D435 ball tracker.

Examples:
    source env.sh
    python scripts/perception/run_d435_ball_tracker.py --sport basketball --display
    python scripts/perception/run_d435_ball_tracker.py --config configs/d435_basketball.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import (  # noqa: E402
    BallPerceptionConfig,
    BallPerceptionNode,
    Calibration,
    RealSenseD435Camera,
    identity_calibration,
)
from ball_perception.camera import D435CameraConfig  # noqa: E402
from ball_perception.detector import BallDetectorConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--sport", choices=("basketball", "pingpong"), default="basketball")
    parser.add_argument("--socket", default="/tmp/g1_ball_state.sock")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-publish", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BallPerceptionConfig.from_json(args.config) if args.config else BallPerceptionConfig()
    if args.calibration:
        config.calibration_path = str(args.calibration)
    if not args.config:
        config.detector = (
            BallDetectorConfig.basketball()
            if args.sport == "basketball"
            else BallDetectorConfig.pingpong()
        )
    config.socket_path = args.socket
    config.display = bool(args.display or config.display)
    config.publish = bool(config.publish and not args.no_publish)
    if args.serial:
        config.camera.serial_number = args.serial

    calibration = Calibration.load(config.calibration_path) if config.calibration_path else None
    camera = RealSenseD435Camera(config.camera)
    if calibration is None:
        print("[ball-perception] No calibration file: using camera intrinsics with identity world transform.")
        print("[ball-perception] Camera-frame tracking works; world/HumanX output requires calibrated extrinsics.")
        camera.start()
        if camera.color_intrinsics is None or camera.depth_intrinsics is None:
            raise RuntimeError("failed to read D435 intrinsics")
        calibration = identity_calibration(camera.color_intrinsics, camera.depth_intrinsics)

    node = BallPerceptionNode(config=config, calibration=calibration, camera=camera)
    try:
        node.run()
    except KeyboardInterrupt:
        node.stop()


if __name__ == "__main__":
    main()
