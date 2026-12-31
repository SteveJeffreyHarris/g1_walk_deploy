#!/usr/bin/env python3
"""Measure static D435 ball-localization error at user-supplied world points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import BallPerceptionConfig, BallPerceptionNode, Calibration, TrackStatus  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--point", nargs=3, type=float, action="append", required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sport", choices=("basketball", "pingpong"), default="basketball")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration = Calibration.load(args.calibration)
    config = BallPerceptionConfig(calibration_path=str(args.calibration), publish=False, display=False)
    if args.sport == "pingpong":
        from ball_perception import BallDetectorConfig

        config.detector = BallDetectorConfig.pingpong()
    report = []
    with BallPerceptionNode(config=config, calibration=calibration) as node:
        for target in args.point:
            input(f"Place ball at world target {target}, then press Enter...")
            samples = []
            while len(samples) < args.samples:
                state = node.step()
                if state is None or state.status != TrackStatus.CONFIRMED or state.confidence < 0.2:
                    continue
                samples.append(calibration.camera_to_world(state.position))
            measured = np.median(np.asarray(samples), axis=0)
            error = measured - np.asarray(target, dtype=np.float64)
            row = {
                "target_world": list(target),
                "measured_world": measured.tolist(),
                "error_m": error.tolist(),
                "error_norm_m": float(np.linalg.norm(error)),
                "samples": len(samples),
            }
            report.append(row)
            print(json.dumps(row))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
