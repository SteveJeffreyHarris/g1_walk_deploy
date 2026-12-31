#!/usr/bin/env python3
"""Record basketball trajectory in the marker-defined world frame."""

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

from ball_perception import FieldLocalizationNode, draw_tag_overlay  # noqa: E402
from ball_perception.localizer import draw_localization  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--output", type=Path, default=Path("deploy_artifacts/reports/ball_world_trajectory"))
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--display", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seconds <= 0.0:
        raise ValueError("seconds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.wait:
        input("Press Enter, then roll the basketball...")

    rows = []
    snapshots = 0
    valid_frames = 0
    world_frames = 0
    frames = 0
    tag_distance = None
    start = time.monotonic()
    with FieldLocalizationNode() as node:
        while time.monotonic() - start < args.seconds:
            state = node.step()
            frames += 1
            world_frames += int(state.world_valid)
            valid_frames += int(state.ball_valid and state.world_valid)
            if len(node.last_tag_detections) >= 2:
                by_id = {d.tag_id: d for d in node.last_tag_detections}
                if node.config.tag0_id in by_id and node.config.tag1_id in by_id:
                    tag_distance = float(np.linalg.norm(by_id[node.config.tag0_id].center_camera - by_id[node.config.tag1_id].center_camera))
            rows.append(
                [
                    state.timestamp,
                    int(state.ball_valid),
                    int(state.world_valid),
                    *state.ball_world.tolist(),
                    *state.ball_velocity_world.tolist(),
                    *state.ball_camera.tolist(),
                    state.confidence,
                    state.latency_ms,
                    state.world_age_ms,
                    ",".join(str(v) for v in state.tag_ids),
                ]
            )
            if snapshots < 3 and state.ball_valid and state.world_valid:
                overlay = draw_tag_overlay(node.last_frame.color_bgr, node.camera.color_intrinsics, node.last_tag_detections)
                overlay = draw_localization(
                    overlay,
                    node.last_ball_detection,
                    None,
                    f"world=({state.ball_world[0]:.2f},{state.ball_world[1]:.2f},{state.ball_world[2]:.2f})",
                )
                cv2.imwrite(str(args.output / f"frame_{snapshots:02d}.png"), overlay)
                snapshots += 1
            if args.display and node.last_frame is not None:
                overlay = draw_tag_overlay(node.last_frame.color_bgr, node.camera.color_intrinsics, node.last_tag_detections)
                overlay = draw_localization(overlay, node.last_ball_detection, None, f"world z={state.ball_world[2]:.2f}m")
                cv2.imshow("world trajectory recording", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        final_state = state
        final_transform = final_state.T_world_camera.copy()
    if args.display:
        cv2.destroyAllWindows()

    csv_path = args.output / "samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "timestamp",
                "ball_valid",
                "world_valid",
                "world_x",
                "world_y",
                "world_z",
                "vel_x",
                "vel_y",
                "vel_z",
                "camera_x",
                "camera_y",
                "camera_z",
                "confidence",
                "latency_ms",
                "world_age_ms",
                "tag_ids",
            ]
        )
        writer.writerows(rows)
    (args.output / "T_world_camera.json").write_text(json.dumps({"matrix": final_transform.tolist()}, indent=2) + "\n", encoding="utf-8")
    report = {
        "frames": frames,
        "world_valid_frames": world_frames,
        "ball_world_valid_frames": valid_frames,
        "ball_world_valid_rate": valid_frames / frames if frames else 0.0,
        "tag_distance_m": tag_distance,
        "csv": str(csv_path),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
