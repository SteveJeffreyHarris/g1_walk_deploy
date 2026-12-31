#!/usr/bin/env python3
"""Render recorded world-frame basketball samples as MP4, GIF, and a static plot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("deploy_artifacts/reports/ball_world_trajectory/samples.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("deploy_artifacts/reports/ball_world_trajectory"))
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--outlier-threshold-m", type=float, default=0.18)
    return parser.parse_args()


def load_samples(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["ball_valid"] != "1" or row["world_valid"] != "1":
                continue
            sample = {
                "timestamp": float(row["timestamp"]),
                "position": np.array([float(row["world_x"]), float(row["world_y"]), float(row["world_z"])]),
                "camera": np.array([float(row["camera_x"]), float(row["camera_y"]), float(row["camera_z"])]),
                "velocity": np.array([float(row["vel_x"]), float(row["vel_y"]), float(row["vel_z"])]),
                "confidence": float(row["confidence"]),
            }
            if np.isfinite(sample["position"]).all() and np.isfinite(sample["velocity"]).all():
                rows.append(sample)
    return rows


def smooth_samples(samples: list[dict], window: int, outlier_threshold_m: float) -> list[dict]:
    if window < 3:
        return samples
    window = window if window % 2 == 1 else window + 1
    half = window // 2
    positions = np.asarray([s["position"] for s in samples])
    padded = np.pad(positions, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=window, axis=0)
    median = np.median(windows, axis=2)
    deviation = np.linalg.norm(positions - median, axis=1)
    cleaned = positions.copy()
    outliers = deviation > outlier_threshold_m
    cleaned[outliers] = median[outliers]
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.empty_like(cleaned)
    for axis in range(3):
        smoothed[:, axis] = np.convolve(np.pad(cleaned[:, axis], (half, half), mode="edge"), kernel, mode="valid")
    timestamps = np.asarray([s["timestamp"] for s in samples])
    velocities = np.gradient(smoothed, timestamps, axis=0)
    return [
        {
            "timestamp": sample["timestamp"],
            "position": smoothed[index],
            "velocity": velocities[index],
            "confidence": sample["confidence"],
        }
        for index, sample in enumerate(samples)
    ]


def main() -> None:
    args = parse_args()
    if args.fps <= 0.0 or args.outlier_threshold_m <= 0.0:
        raise ValueError("fps and outlier threshold must be positive")
    samples = load_samples(args.input)
    if len(samples) < 2:
        raise RuntimeError("not enough valid world-frame samples")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "report.json"
    tag_distance = 0.11
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        tag_distance = float(report.get("tag_distance_m") or tag_distance)

    transform_path = args.output_dir / "T_world_camera.json"
    if transform_path.exists():
        matrix = np.asarray(json.loads(transform_path.read_text(encoding="utf-8"))["matrix"], dtype=np.float64)
        rotation = matrix[:3, :3]
        translation = matrix[:3, 3]
        for sample in samples:
            sample["position"] = rotation @ sample["camera"] + translation
            sample["velocity"] = rotation @ sample["velocity"]

    samples = smooth_samples(samples, args.smooth_window, args.outlier_threshold_m)
    positions = np.asarray([s["position"] for s in samples])
    min_xy = positions[:, :2].min(axis=0)
    max_xy = positions[:, :2].max(axis=0)
    min_xy = np.minimum(min_xy, np.array([0.0, 0.0]))
    max_xy = np.maximum(max_xy, np.array([tag_distance, 0.0]))
    span = np.maximum(max_xy - min_xy, 0.25)
    center = 0.5 * (min_xy + max_xy)
    span *= 1.35

    width, height = 960, 540
    margin = 70
    scale = min((width - 2 * margin) / span[0], (height - 2 * margin) / span[1])
    origin = np.array([width / 2.0, height / 2.0])

    def project(xy: np.ndarray) -> tuple[int, int]:
        delta = np.asarray(xy, dtype=np.float64) - center
        return int(round(origin[0] + delta[0] * scale)), int(round(origin[1] - delta[1] * scale))

    mp4_path = args.output_dir / "ball_world_animation.mp4"
    gif_path = args.output_dir / "ball_world_animation.gif"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    gif_frames: list[Image.Image] = []

    for index, sample in enumerate(samples):
        frame = np.full((height, width, 3), 245, dtype=np.uint8)
        for value in np.arange(math.floor((center[0] - span[0] / 2) * 4) / 4, center[0] + span[0] / 2, 0.25):
            x, _ = project(np.array([value, center[1]]))
            if 0 <= x < width:
                cv2.line(frame, (x, 45), (x, height - 45), (225, 225, 225), 1)
        for value in np.arange(math.floor((center[1] - span[1] / 2) * 4) / 4, center[1] + span[1] / 2, 0.25):
            _, y = project(np.array([center[0], value]))
            if 0 <= y < height:
                cv2.line(frame, (45, y), (width - 45, y), (225, 225, 225), 1)

        cv2.line(frame, (45, height - 45), (width - 45, height - 45), (80, 80, 80), 2)
        cv2.line(frame, (45, height - 45), (45, 45), (80, 80, 80), 2)
        cv2.putText(frame, "X [m]", (width - 100, height - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)
        cv2.putText(frame, "Y [m]", (52, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)
        cv2.putText(frame, "Basketball trajectory - marker ground frame", (45, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)

        for marker_id, xy in ((0, np.array([0.0, 0.0])), (1, np.array([tag_distance, 0.0]))):
            mx, my = project(xy)
            cv2.rectangle(frame, (mx - 10, my - 10), (mx + 10, my + 10), (0, 120, 255), -1)
            cv2.putText(frame, f"tag {marker_id}", (mx + 12, my - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 220), 1)

        trail = positions[: index + 1, :2]
        if len(trail) > 1:
            points = [project(p) for p in trail]
            for i in range(1, len(points)):
                alpha = i / max(len(points) - 1, 1)
                color = (int(40 + 120 * alpha), int(120 + 60 * alpha), 255)
                cv2.line(frame, points[i - 1], points[i], color, 2)

        bx, by = project(sample["position"][:2])
        cv2.circle(frame, (bx, by), 13, (0, 100, 255), -1)
        cv2.circle(frame, (bx, by), 13, (80, 60, 0), 2)
        speed = float(np.linalg.norm(sample["velocity"]))
        text = f"t={sample['timestamp']:.2f}s  pos=({sample['position'][0]:.2f}, {sample['position'][1]:.2f}, {sample['position'][2]:.2f})m  v={speed:.2f}m/s"
        cv2.putText(frame, text, (45, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)

        writer.write(frame)
        gif_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if index == len(samples) - 1:
            cv2.imwrite(str(args.output_dir / "trajectory.png"), frame)

    writer.release()
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000.0 / args.fps),
        loop=0,
        optimize=True,
    )
    print(json.dumps({"samples": len(samples), "mp4": str(mp4_path), "gif": str(gif_path), "png": str(args.output_dir / "trajectory.png")}, indent=2))


if __name__ == "__main__":
    main()
