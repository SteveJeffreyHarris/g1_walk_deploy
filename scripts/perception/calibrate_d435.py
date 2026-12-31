#!/usr/bin/env python3
"""D435 intrinsics capture and calibration-transform editing."""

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

from ball_perception import Calibration, RealSenseD435Camera, SE3  # noqa: E402
from ball_perception.camera import D435CameraConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    intrinsics = sub.add_parser("intrinsics")
    intrinsics.add_argument("--output", type=Path, required=True)
    intrinsics.add_argument("--serial", default=None)
    intrinsics.add_argument("--squares-x", type=int, default=9)
    intrinsics.add_argument("--squares-y", type=int, default=6)
    intrinsics.add_argument("--square-size-m", type=float, default=0.025)
    intrinsics.add_argument("--samples", type=int, default=20)
    intrinsics.add_argument("--display", action="store_true")

    transform = sub.add_parser("set-transform")
    transform.add_argument("--calibration", type=Path, required=True)
    transform.add_argument("--transform", type=Path, required=True)
    transform.add_argument("--kind", choices=("T_world_camera", "T_world_base"), required=True)
    transform.add_argument("--output", type=Path)

    show = sub.add_parser("show")
    show.add_argument("--calibration", type=Path, required=True)
    return parser.parse_args()


def load_se3(path: Path) -> SE3:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "matrix" in data:
        return SE3.from_matrix(np.asarray(data["matrix"], dtype=np.float64))
    return SE3.from_dict(data)


def capture_intrinsics(args: argparse.Namespace) -> None:
    if args.squares_x < 2 or args.squares_y < 2 or args.square_size_m <= 0.0 or args.samples < 3:
        raise ValueError("invalid chessboard configuration")
    pattern_size = (args.squares_x - 1, args.squares_y - 1)
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0 : pattern_size[0], 0 : pattern_size[1]].T.reshape(-1, 2) * args.square_size_m

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    camera = RealSenseD435Camera(D435CameraConfig(serial_number=args.serial))
    last_capture = 0.0
    camera.start()
    try:
        while len(object_points) < args.samples:
            frame = camera.read()
            if frame is None:
                continue
            gray = cv2.cvtColor(frame.color_bgr, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
            display = frame.color_bgr.copy()
            if found:
                refined = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
                cv2.drawChessboardCorners(display, pattern_size, refined, found)
                now = time.monotonic()
                if now - last_capture > 0.4:
                    object_points.append(objp.copy())
                    image_points.append(refined.reshape(-1, 2).astype(np.float32))
                    last_capture = now
                    print(f"[calibration] captured {len(object_points)}/{args.samples}")
            cv2.putText(display, f"samples={len(object_points)}/{args.samples}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if args.display:
                cv2.imshow("D435 intrinsics calibration", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.stop()
        if args.display:
            cv2.destroyAllWindows()

    if len(object_points) < 3:
        raise RuntimeError("not enough chessboard samples")
    rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        (camera.config.color_width, camera.config.color_height),
        None,
        None,
    )
    if camera.color_intrinsics is None or camera.depth_intrinsics is None:
        raise RuntimeError("camera intrinsics unavailable after capture")
    color = camera.color_intrinsics
    color.fx = float(camera_matrix[0, 0])
    color.fy = float(camera_matrix[1, 1])
    color.ppx = float(camera_matrix[0, 2])
    color.ppy = float(camera_matrix[1, 2])
    calibration = Calibration(
        color_intrinsics=color,
        depth_intrinsics=camera.depth_intrinsics,
        T_world_camera=SE3.identity(),
        metadata={
            "rms_px": float(rms),
            "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
            "chessboard_squares": [args.squares_x, args.squares_y],
            "square_size_m": args.square_size_m,
            "note": "T_world_camera is identity; run set-transform after measuring the camera-to-world pose.",
        },
    )
    calibration.save(args.output)
    print(f"[calibration] saved {args.output} (rms={rms:.4f}px)")


def main() -> None:
    args = parse_args()
    if args.command == "intrinsics":
        capture_intrinsics(args)
    elif args.command == "set-transform":
        calibration = Calibration.load(args.calibration)
        transform = load_se3(args.transform)
        setattr(calibration, args.kind, transform)
        output = args.output or args.calibration
        calibration.save(output)
        print(f"[calibration] updated {args.kind} in {output}")
    elif args.command == "show":
        print(json.dumps(Calibration.load(args.calibration).to_dict(), indent=2))


if __name__ == "__main__":
    main()
