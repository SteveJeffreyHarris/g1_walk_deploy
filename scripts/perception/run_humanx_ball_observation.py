#!/usr/bin/env python3
"""Bridge BallState to the HumanX student observation schema.

The HumanX runner can read JSON datagrams from ``--output-socket``.  Each
message contains ``local_curr_ball_position``, velocity, validity, confidence,
and timestamps.  This process never sends robot motor commands.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from ball_perception import Calibration, HumanXAdapterConfig, HumanXBallObservationAdapter, SE3  # noqa: E402
from ball_perception.transport import BallStateReader, JsonDatagramPublisher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--input-socket", default="/tmp/g1_ball_state.sock")
    parser.add_argument("--output-socket", default="/tmp/g1_humanx_ball_obs.sock")
    parser.add_argument("--base-transform", type=Path, help="JSON with a 4x4 matrix or rotation/translation for T_world_base")
    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--max-age", type=float, default=0.15)
    parser.add_argument("--prediction-horizon", type=float, default=0.05)
    parser.add_argument("--print", action="store_true", dest="print_stdout")
    return parser.parse_args()


def load_base_transform(path: Path) -> SE3:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "matrix" in data:
        return SE3.from_matrix(np.asarray(data["matrix"], dtype=np.float64))
    return SE3.from_dict(data)


def main() -> None:
    args = parse_args()
    if args.hz <= 0.0:
        raise ValueError("hz must be positive")
    calibration = Calibration.load(args.calibration)
    if args.base_transform:
        calibration.T_world_base = load_base_transform(args.base_transform)
    if calibration.T_world_base is None:
        raise ValueError("calibration must contain T_world_base, or pass --base-transform")

    adapter = HumanXBallObservationAdapter(
        calibration,
        HumanXAdapterConfig(max_age_s=args.max_age, prediction_horizon_s=args.prediction_horizon),
    )
    reader = BallStateReader(args.input_socket)
    publisher = JsonDatagramPublisher(args.output_socket)
    reader.start()
    period = 1.0 / args.hz
    next_tick = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            observation = adapter.observe(reader.latest(), calibration.T_world_base, now=now)
            payload = observation.as_dict()
            publisher.publish(payload)
            if args.print_stdout:
                print(json.dumps(payload), flush=True)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        publisher.close()


if __name__ == "__main__":
    main()
