#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BRIDGE_DIR = REPO / "scripts/deploy/bridge"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(BRIDGE_DIR))

import g1_bridge_io as gb  # noqa: E402
import g1_common as gc  # noqa: E402
from humanx_deploy import Dex3FixedHand, HumanXConfig, HumanXRuntime  # noqa: E402
from humanx_deploy.math_utils import projected_gravity  # noqa: E402

N = 29
DAMP_KD = 3.0
COMBOS = {
    "align": gc.combo_mask("L2", "up"),
    "start": gc.combo_mask("R1", "X"),
    "damp": gc.combo_mask("L2", "B"),
}


class BallSocketReader:
    def __init__(self, path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        try:
            self.sock.bind(path)
        except OSError:
            self.sock.close()
            raise

    def latest(self) -> np.ndarray | None:
        try:
            data = self.sock.recv(65536)
        except BlockingIOError:
            return None
        try:
            payload = json.loads(data)
            if not payload.get("valid", False):
                return None
            pos = np.asarray(payload["local_curr_ball_position"], dtype=np.float64)
            return pos if pos.shape == (3,) and np.all(np.isfinite(pos)) else None
        except Exception:
            return None

    def close(self) -> None:
        self.sock.close()


class HumanXRealRunner:
    def __init__(self, args):
        self.args = args
        self.cfg = HumanXConfig.load(args.bundle, args.config)
        self.runtime = HumanXRuntime(self.cfg)
        self.hand = Dex3FixedHand.from_config(self.cfg)
        self.bridge = gb.Bridge(
            domain=args.domain,
            iface=args.iface,
            crc=True,
            hz=500.0,
            wd_ms=200.0,
            damp_kd=DAMP_KD,
            log_path=args.log_dir / "bridge.log",
        )
        self.snap = np.zeros(1, gb.SNAP_DTYPE)
        self.state = "DAMP"
        self.state_t = time.monotonic()
        self.stop = threading.Event()
        self.cmd_lock = threading.Lock()
        self.cmd_q = np.zeros(N)
        self.cmd_kp = np.zeros(N)
        self.cmd_kd = np.full(N, DAMP_KD)
        self.cmd_mode = bytes([1] * N + [0] * (gb.NM - N))
        self.mode_machine = 0
        self.last_state = None
        self.last_state_age = 0.0
        self.combo = gc.ComboDebounce(COMBOS, stable_n=3, release_s=0.1)
        self.pending: list[tuple[str, float]] = []
        self.accept_buttons = False
        self.align_start_q = None
        self.align_start_t = 0.0
        self.motion_start_t = 0.0
        self.ball_reader = BallSocketReader(args.ball_socket) if args.ball_socket and not args.scripted_ball else None

    def set_state(self, state: str):
        self.state = state
        self.state_t = time.monotonic()
        print(f"[{time.strftime('%F %T')}] STATE {state}", flush=True)

    def damp(self, reason: str):
        with self.cmd_lock:
            self.cmd_q = np.zeros(N)
            self.cmd_kp = np.zeros(N)
            self.cmd_kd = np.full(N, DAMP_KD)
        self.set_state("DAMP")
        print(f"DAMP: {reason}", flush=True)

    def read_state(self):
        if not self.bridge.read_snap(self.snap) or self.snap["n_rx"][0] == 0:
            return None
        state = gb.snap_to_state(self.snap)
        self.last_state = state
        self.last_state_age = time.monotonic() - float(self.snap["t_rx"][0])
        if self.mode_machine == 0:
            self.mode_machine = state.mode_machine
        return state

    def command_loop(self):
        period = 1.0 / 500.0
        next_tick = time.monotonic()
        while not self.stop.is_set():
            with self.cmd_lock:
                q, kp, kd = self.cmd_q.copy(), self.cmd_kp.copy(), self.cmd_kd.copy()
            z = np.zeros(gb.NM - N)
            ok = self.bridge.send(
                np.concatenate((q, z)),
                np.concatenate((kp, z)),
                np.concatenate((kd, z)),
                self.cmd_mode,
                self.mode_machine,
                gb.CMD_NOW,
            )
            if not ok:
                self.damp("bridge command write failed")
                break
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))

    def update(self, state: gc.G1State):
        now = time.monotonic()
        for name, _t in self.pending:
            if name == "damp":
                self.damp("remote L2+B")
                return
            if name == "align" and self.state == "DAMP":
                self.align_start_q = state.q.copy()
                self.align_start_t = now
                self.runtime.reset()
                self.set_state("ALIGN")
                return
            if name == "start" and self.state == "HOLD":
                self.motion_start_t = now
                self.runtime.reset()
                self.set_state("POLICY")
                return
        self.pending.clear()

        if self.last_state_age > 0.2:
            self.damp("stale lowstate")
            return
        if not np.all(np.isfinite(state.q)) or not np.all(np.isfinite(state.dq)):
            self.damp("non-finite lowstate")
            return
        if self.mode_machine and state.mode_machine != self.mode_machine:
            self.damp(f"mode_machine changed {self.mode_machine} -> {state.mode_machine}")
            return
        if float(np.max(state.temp)) > self.args.max_temp:
            self.damp(f"motor temperature {np.max(state.temp):.1f} C")
            return
        tilt = float(np.arccos(np.clip(-projected_gravity(state.quat)[2], -1.0, 1.0)))
        if tilt > np.radians(60.0):
            self.damp(f"pelvis tilt {np.degrees(tilt):.1f} deg")
            return

        if self.state == "ALIGN":
            s = 0.5 - 0.5 * np.cos(np.pi * np.clip((now - self.align_start_t) / self.args.align_seconds, 0.0, 1.0))
            target = self.align_start_q + s * (self.runtime.reference.dof[0] - self.align_start_q)
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = target, self.cfg.kp, self.cfg.kd
            if now - self.align_start_t >= self.args.align_seconds:
                self.set_state("HOLD")
            return

        if self.state == "HOLD":
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = self.runtime.reference.dof[0], self.cfg.kp, self.cfg.kd
            return

        if self.state == "POLICY":
            motion_time = now - self.motion_start_t
            ball = self.ball_reader.latest() if self.ball_reader else None
            if self.args.scripted_ball:
                ball = None
            if ball is None and not self.args.scripted_ball:
                self.damp("no valid ball observation")
                return
            result = self.runtime.step(
                state.q,
                state.dq,
                state.gyro,
                state.quat,
                self.runtime.reference.root_pos[0],
                motion_time,
                ball_pos_local=ball,
            )
            if result.abort:
                self.damp(result.abort)
                return
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = result.target_q, self.cfg.kp, self.cfg.kd
            if motion_time > self.runtime.reference.duration:
                self.damp("reference finished")

    def run(self):
        args = self.args
        print(f"HumanX real runner. Hand type: {self.cfg.hand_type}", flush=True)
        if self.cfg.hand_type != "rubber_fixed":
            print("HumanX real runner. Hand command:", self.hand.as_dict(), flush=True)
            print("The 29-DoF bridge does not command Dex3 fingers; send hand targets separately.", flush=True)
        else:
            print("Rubber hand is fixed; no finger commands are required.", flush=True)
        deadline = time.monotonic() + 5.0
        state = None
        while time.monotonic() < deadline and state is None:
            state = self.read_state()
            if state is None:
                time.sleep(0.01)
        if state is None:
            self.bridge.quit()
            raise SystemExit("no G1 lowstate received within 5 s")
        self.mode_machine = state.mode_machine
        if self.mode_machine != args.expected_mode_machine:
            self.bridge.quit()
            raise SystemExit(f"mode_machine={self.mode_machine}, expected {args.expected_mode_machine}")
        self.accept_buttons = True
        cmd_thread = threading.Thread(target=self.command_loop, daemon=True)
        cmd_thread.start()
        ring_cur = np.zeros(2, np.uint64)
        ring = np.zeros(gb.RING, gb.RING_DTYPE)
        period = 1.0 / args.policy_hz
        next_tick = time.monotonic()
        try:
            while not self.stop.is_set():
                state = self.read_state()
                if state is not None:
                    n = self.bridge.read_ring(ring_cur, ring)
                    for event in ring[:n]:
                        fired = self.combo.update(int(event["keys"]), float(event["t"]))
                        if fired and self.accept_buttons:
                            self.pending.extend((name, float(event["t"])) for name in fired)
                    self.update(state)
                next_tick += period
                time.sleep(max(0.0, next_tick - time.monotonic()))
        except KeyboardInterrupt:
            self.damp("keyboard interrupt")
        finally:
            self.damp("runner exit")
            time.sleep(0.5)
            self.stop.set()
            cmd_thread.join(timeout=1.0)
            if self.ball_reader:
                self.ball_reader.close()
            self.bridge.quit()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=REPO / "humanx")
    parser.add_argument("--config", default="deploy_config.json")
    parser.add_argument("--iface", required=True)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--expected-mode-machine", type=int, default=5)
    parser.add_argument("--policy-hz", type=float, default=100.0)
    parser.add_argument("--align-seconds", type=float, default=3.0)
    parser.add_argument("--max-temp", type=float, default=75.0)
    parser.add_argument("--ball-socket", default="/tmp/g1_humanx_ball_obs.sock")
    parser.add_argument("--scripted-ball", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=REPO / "deploy_logs/humanx_real")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    HumanXRealRunner(args).run()
