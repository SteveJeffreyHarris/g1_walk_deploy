#!/usr/bin/env python3
"""Open a simple RGB/Depth preview for the connected D435i."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import D435CameraConfig, RealSenseD435Camera  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default=None)
    parser.add_argument("--color-width", type=int, default=640)
    parser.add_argument("--color-height", type=int, default=480)
    parser.add_argument("--color-fps", type=int, default=30)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--depth-fps", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera = RealSenseD435Camera(
        D435CameraConfig(
            serial_number=args.serial,
            color_width=args.color_width,
            color_height=args.color_height,
            color_fps=args.color_fps,
            depth_width=args.depth_width,
            depth_height=args.depth_height,
            depth_fps=args.depth_fps,
        )
    )
    camera.start()
    cv2.namedWindow("D435i RGB", cv2.WINDOW_NORMAL)
    cv2.namedWindow("D435i Depth", cv2.WINDOW_NORMAL)
    last_t = time.monotonic()
    fps = 0.0
    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6))
            last_t = now
            depth_m = frame.depth_aligned.astype(np.float32) * camera.depth_intrinsics.depth_scale
            depth_vis = np.clip((depth_m - 0.25) / (3.5 - 0.25), 0.0, 1.0)
            depth_vis = (depth_vis * 255.0).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            cv2.putText(frame.color_bgr, f"RGB {fps:.1f} fps", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("D435i RGB", frame.color_bgr)
            cv2.imshow("D435i Depth", depth_vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
