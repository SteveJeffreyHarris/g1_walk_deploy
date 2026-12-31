#!/usr/bin/env python3
"""Render a 3-D basketball trajectory animation in the marker ground frame."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_ball_trajectory import load_samples, smooth_samples  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("deploy_artifacts/reports/ball_world_trajectory_2/samples.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("deploy_artifacts/reports/ball_world_trajectory_2"))
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--smooth-window", type=int, default=9)
    parser.add_argument("--outlier-threshold-m", type=float, default=0.15)
    parser.add_argument("--min-z", type=float, default=0.07)
    parser.add_argument("--max-z", type=float, default=0.22)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0.0 or args.min_z < 0.0 or args.max_z <= args.min_z:
        raise ValueError("invalid fps or z limits")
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
    positions[:, 2] = np.clip(positions[:, 2], args.min_z, args.max_z)
    timestamps = np.asarray([s["timestamp"] for s in samples])
    velocities = np.gradient(positions, timestamps, axis=0)
    for index, sample in enumerate(samples):
        sample["position"] = positions[index]
        sample["velocity"] = velocities[index]

    min_xy = positions[:, :2].min(axis=0)
    max_xy = positions[:, :2].max(axis=0)
    min_xy = np.minimum(min_xy, np.array([0.0, 0.0]))
    max_xy = np.maximum(max_xy, np.array([tag_distance, 0.0]))
    span_xy = np.maximum(max_xy - min_xy, 0.35) * 1.25
    center_xy = 0.5 * (min_xy + max_xy)
    x_limits = (center_xy[0] - span_xy[0] / 2, center_xy[0] + span_xy[0] / 2)
    y_limits = (center_xy[1] - span_xy[1] / 2, center_xy[1] + span_xy[1] / 2)
    z_max = max(0.45, float(positions[:, 2].max()) * 1.5)

    fig = plt.figure(figsize=(10, 7), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.92)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_zlim(0.0, z_max)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((span_xy[0], span_xy[1], z_max))
    ax.set_title("Basketball trajectory - 3D marker ground frame", fontsize=14)

    gx, gy = np.meshgrid(np.linspace(*x_limits, 10), np.linspace(*y_limits, 10))
    gz = np.zeros_like(gx)
    ax.plot_surface(gx, gy, gz, alpha=0.18, color="#9ecae1", linewidth=0, antialiased=True)
    for marker_id, xy in ((0, np.array([0.0, 0.0])), (1, np.array([tag_distance, 0.0]))):
        ax.scatter([xy[0]], [xy[1]], [0.005], s=90, marker="s", color="#ff7f0e", depthshade=False)
        ax.text(xy[0], xy[1], 0.035, f"tag {marker_id}", color="#a64b00", fontsize=9)

    trail_line, = ax.plot([], [], [], color="#ff7f0e", linewidth=2.2)
    ball = ax.scatter([], [], [], s=110, color="#d95f02", edgecolors="black", depthshade=False)
    drop_line, = ax.plot([], [], [], color="#888888", linestyle="--", linewidth=1.0)
    ground_dot = ax.scatter([], [], [], s=35, color="#555555", depthshade=False)
    info_text = ax.text2D(0.02, 0.02, "", transform=ax.transAxes, fontsize=9, color="#333333")

    mp4_path = args.output_dir / "ball_world_animation_3d.mp4"
    gif_path = args.output_dir / "ball_world_animation_3d.gif"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1000, 700))
    gif_frames: list[Image.Image] = []

    for index, sample in enumerate(samples):
        trail_line.set_data(positions[: index + 1, 0], positions[: index + 1, 1])
        trail_line.set_3d_properties(positions[: index + 1, 2])
        p = sample["position"]
        ball._offsets3d = ([p[0]], [p[1]], [p[2]])
        drop_line.set_data([p[0], p[0]], [p[1], p[1]])
        drop_line.set_3d_properties([p[2], 0.0])
        ground_dot._offsets3d = ([p[0]], [p[1]], [0.0])
        speed = float(np.linalg.norm(sample["velocity"]))
        info_text.set_text(
            f"t={sample['timestamp']:.2f}s   pos=({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m   speed={speed:.2f} m/s"
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        rgb = rgba[..., :3]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        gif_frames.append(Image.fromarray(rgb))
        if index == len(samples) - 1:
            fig.savefig(args.output_dir / "trajectory_3d.png", dpi=120)

    writer.release()
    plt.close(fig)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000.0 / args.fps),
        loop=0,
        optimize=True,
    )
    print(json.dumps({"samples": len(samples), "mp4": str(mp4_path), "gif": str(gif_path), "png": str(args.output_dir / "trajectory_3d.png")}, indent=2))


if __name__ == "__main__":
    main()
