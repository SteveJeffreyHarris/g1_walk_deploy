#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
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
sys.path.insert(0, str(BRIDGE_DIR.parent))
sys.path.insert(0, str(BRIDGE_DIR))

import g1_bridge_io as gb  # noqa: E402
import g1_common as gc  # noqa: E402
from humanx_deploy import Dex3HandCommander, DynamicCatchClock, HumanXConfig, HumanXRuntime  # noqa: E402
from humanx_deploy.math_utils import heading_matrix, projected_gravity, quat_xyzw_to_matrix, world_to_heading_local  # noqa: E402

N = 29
DAMP_KD = 3.0
COMBOS = {
    "align": gc.combo_mask("L2", "up"),
    "start": gc.combo_mask("R1", "X"),
    "damp": gc.combo_mask("L2", "B"),
}


class BallSocketReader:
    def __init__(self, path: str):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        try:
            self.sock.bind(path)
        except OSError:
            self.sock.close()
            raise

    def latest(self) -> tuple[np.ndarray, float] | None:
        latest: tuple[np.ndarray, float] | None = None
        while True:
            try:
                data = self.sock.recv(65536)
            except BlockingIOError:
                break
            try:
                payload = json.loads(data)
                if not payload.get("valid", False):
                    latest = None
                    continue
                pos = np.asarray(payload["local_curr_ball_position"], dtype=np.float64)
                if pos.shape == (3,) and np.all(np.isfinite(pos)):
                    latest = (pos, time.monotonic())
                else:
                    latest = None
            except Exception:
                latest = None
        return latest

    def close(self) -> None:
        self.sock.close()
        try:
            Path(self.path).unlink()
        except FileNotFoundError:
            pass


class HumanXRealRunner:
    def __init__(self, args):
        self.args = args
        self.cfg = HumanXConfig.load(args.bundle, args.config)
        self.runtime = HumanXRuntime(self.cfg)
        self.ref = self.runtime.reference
        self.stand_q = self.cfg.default_q.copy()
        self.base_pos = self.ref.root_pos[0] + np.array([args.base_x, args.base_y, args.base_z], dtype=np.float64)
        ref_rot = quat_xyzw_to_matrix(self.ref.root_quat_xyzw[0])
        ref_yaw = math.atan2(ref_rot[1, 0], ref_rot[0, 0])
        yaw = ref_yaw + math.radians(args.base_yaw)
        self.base_quat_wxyz = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
        self.stand_command = self.ref.stand_command(self.base_pos, self.base_quat_wxyz)
        self.dynamic_clock = DynamicCatchClock(self.ref, catch_radius=args.ttc_radius)
        ref_catch_local = world_to_heading_local(
            self.dynamic_clock.catch_center,
            self.ref.root_pos[0],
            self.ref.root_quat_xyzw[0][[3, 0, 1, 2]],
        )
        self.dynamic_clock.catch_center = self.base_pos + heading_matrix(self.base_quat_wxyz).T @ ref_catch_local
        self.bridge = gb.Bridge(
            domain=args.domain,
            iface=args.iface,
            crc=True,
            hz=args.cmd_hz,
            wd_ms=200.0,
            damp_kd=DAMP_KD,
            log_path=args.log_dir / "bridge.log",
        )
        self.snap = np.zeros(1, gb.SNAP_DTYPE)
        self.state = "DAMP"
        self.state_t = time.monotonic()
        self.stop = threading.Event()
        self.cmd_lock = threading.Lock()
        self.cmd_q = self.stand_q.copy()
        self.policy_target_q = self.stand_q.copy()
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
        self.wait_ball_start_t = 0.0
        self.launch_candidate_count = 0
        self.prev_ball_world = None
        self.prev_ball_t = 0.0
        self.last_ball_local = None
        self.last_ball_world = None
        self.last_ball_vel = None
        self.current_ttc = float("inf")
        self.current_reference_time = 0.0
        self.max_reference_time = 0.0
        self.reference_contact_latched = False
        self.reference_contact_wall_time = None
        self.ball_reader = BallSocketReader(args.ball_socket) if args.ball_socket and not args.scripted_ball else None
        self.hand = None
        self.last_hand_send = 0.0
        self.rec = {k: [] for k in ("t", "state", "motion_time", "q", "dq", "action", "target_q", "temp", "ball", "ball_world", "ball_vel", "ttc")}
        self.events: list[dict] = []
        self.t0 = time.monotonic()

    def event(self, level: str, message: str) -> None:
        item = {"t": time.monotonic() - self.t0, "level": level, "message": message}
        self.events.append(item)
        print(f"[{item['t']:8.3f}] {level}: {message}", flush=True)

    def set_state(self, state: str) -> None:
        self.state = state
        self.state_t = time.monotonic()
        self.event("STATE", state)

    def damp(self, reason: str) -> None:
        with self.cmd_lock:
            self.cmd_kp = np.zeros(N)
            self.cmd_kd = np.full(N, DAMP_KD)
        if self.hand is not None:
            self.hand.send_damp()
        self.set_state("DAMP")
        self.event("DAMP", reason)

    def read_state(self):
        if not self.bridge.read_snap(self.snap) or self.snap["n_rx"][0] == 0:
            return None
        state = gb.snap_to_state(self.snap)
        self.last_state = state
        self.last_state_age = time.monotonic() - float(self.snap["t_rx"][0])
        if self.mode_machine == 0:
            self.mode_machine = state.mode_machine
        return state

    def send_command(self, now: bool = False) -> None:
        with self.cmd_lock:
            q, kp, kd = self.cmd_q.copy(), self.cmd_kp.copy(), self.cmd_kd.copy()
        z = np.zeros(gb.NM - N)
        ok = self.bridge.send(
            np.concatenate((q, z)),
            np.concatenate((kp, z)),
            np.concatenate((kd, z)),
            self.cmd_mode,
            self.mode_machine,
            gb.CMD_NOW if now else 0,
        )
        if not ok:
            self.damp("bridge command write failed")

    def command_loop(self) -> None:
        period = 1.0 / self.args.cmd_hz
        next_tick = time.monotonic()
        while not self.stop.is_set():
            self.send_command(now=False)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))

    @staticmethod
    def _slew(target: np.ndarray, previous: np.ndarray, max_delta: float) -> np.ndarray:
        return np.clip(target, previous - max_delta, previous + max_delta)

    def _ball_state(self, motion_time: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self.args.scripted_ball:
            local = self.ref.ball_local(motion_time, self.base_pos, self.base_quat_wxyz)
            world = self.base_pos + heading_matrix(self.base_quat_wxyz).T @ local
            return local, world, np.zeros(3)
        if self.ball_reader is None:
            return None
        latest = self.ball_reader.latest()
        if latest is None:
            self.prev_ball_world = None
            return None
        local, timestamp = latest
        if time.monotonic() - timestamp > self.args.ball_max_age:
            self.prev_ball_world = None
            return None
        world = self.base_pos + heading_matrix(self.base_quat_wxyz).T @ local
        vel = np.zeros(3)
        if self.prev_ball_world is not None:
            dt = timestamp - self.prev_ball_t
            if 0.02 <= dt <= 0.2:
                vel = (world - self.prev_ball_world) / dt
        self.prev_ball_world = world.copy()
        self.prev_ball_t = timestamp
        self.last_ball_local = local.copy()
        self.last_ball_world = world.copy()
        self.last_ball_vel = vel.copy()
        return local, world, vel

    def _ball(self, motion_time: float = 0.0) -> np.ndarray | None:
        ball = self._ball_state(motion_time)
        return None if ball is None else ball[0]

    def update(self, state: gc.G1State) -> None:
        now = time.monotonic()
        for name, _t in self.pending:
            if name == "damp":
                self.damp("remote L2+B")
                return
            if name == "align" and self.state == "DAMP":
                self.align_start_q = state.q.copy()
                self.align_start_t = now
                self.runtime.reset(self.stand_q)
                self.set_state("ALIGN")
                return
            if name == "start" and self.state == "HOLD":
                if self.args.no_policy:
                    self.event("REFUSED", "R1+X: --no-policy")
                    return
                if not self.args.allow_unvalidated_policy:
                    self.event("REFUSED", "R1+X: Sim2Sim has not passed; use --allow-unvalidated-policy only after explicit risk acceptance")
                    return
                if now - self.state_t < self.args.hold_min_s:
                    self.event("REFUSED", f"R1+X: HOLD only {now - self.state_t:.2f}s")
                    return
                ball = self._ball(0.0)
                if ball is None:
                    self.event("REFUSED", "R1+X: no valid fresh ball observation")
                    return
                if self.hand is not None and not self.hand.ready():
                    self.event("REFUSED", "R1+X: Dex3 hand is not at the ready pose")
                    return
                self.prev_ball_world = None
                self.current_ttc = float("inf")
                self.current_reference_time = 0.0
                self.max_reference_time = 0.0
                self.reference_contact_latched = False
                self.reference_contact_wall_time = None
                self.wait_ball_start_t = now
                self.launch_candidate_count = 0
                if self.args.scripted_ball:
                    self.motion_start_t = now
                    self.runtime.reset(self.stand_q)
                    self.policy_target_q = self.stand_q.copy()
                    self.set_state("POLICY")
                else:
                    self.set_state("WAIT_BALL")
                return
        self.pending.clear()

        if self.last_state_age > 0.2:
            self.damp("stale lowstate")
            return
        if not all(np.all(np.isfinite(x)) for x in (state.q, state.dq, state.gyro, state.quat)):
            self.damp("non-finite lowstate")
            return
        if self.mode_machine and state.mode_machine != self.mode_machine:
            self.damp(f"mode_machine changed {self.mode_machine} -> {state.mode_machine}")
            return
        if float(np.max(state.temp)) > self.args.max_temp:
            self.damp(f"motor temperature {np.max(state.temp):.1f} C")
            return
        if np.any(state.motorstate & 0xFFFFFFFF):
            self.damp(f"motor error word 0x{int(np.max(state.motorstate)):x}")
            return
        tilt = float(np.arccos(np.clip(-projected_gravity(state.quat)[2], -1.0, 1.0)))
        if tilt > math.radians(self.args.max_tilt_deg):
            self.damp(f"pelvis tilt {math.degrees(tilt):.1f} deg")
            return

        if self.state == "DAMP":
            with self.cmd_lock:
                self.cmd_kp = np.zeros(N)
                self.cmd_kd = np.full(N, DAMP_KD)
            return

        if self.state == "ALIGN":
            s = 0.5 - 0.5 * np.cos(np.pi * np.clip((now - self.align_start_t) / self.args.align_seconds, 0.0, 1.0))
            target = self.align_start_q + s * (self.stand_q - self.align_start_q)
            target = self._slew(target, self.cmd_q, self.args.target_rate / self.args.policy_hz)
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = target, self.cfg.kp, self.cfg.kd
            if now - self.align_start_t >= self.args.align_seconds:
                self.set_state("HOLD")
            return

        if self.state == "HOLD":
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = self.stand_q.copy(), self.cfg.kp, self.cfg.kd
            if self.hand is not None and now - self.last_hand_send > 0.1:
                self.hand.send_ready()
                self.last_hand_send = now
            return

        if self.state == "WAIT_BALL":
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = self.stand_q.copy(), self.cfg.kp, self.cfg.kd
            ball_state = self._ball_state()
            if ball_state is None:
                self.damp("WAIT_BALL: no valid fresh ball observation")
                return
            _local, world, vel = ball_state
            self.current_ttc = self.dynamic_clock.time_to_catch(world, vel)
            if now - self.wait_ball_start_t > self.args.wait_ball_timeout:
                self.damp("WAIT_BALL timeout")
                return
            launch_candidate = np.isfinite(self.current_ttc) and self.current_ttc <= self.args.max_start_ttc and np.linalg.norm(vel) >= self.args.min_launch_speed
            self.launch_candidate_count = self.launch_candidate_count + 1 if launch_candidate else 0
            if self.launch_candidate_count >= self.args.launch_confirm_frames:
                self.motion_start_t = now
                self.runtime.reset(self.stand_q)
                self.policy_target_q = self.stand_q.copy()
                self.max_reference_time = 0.0
                self.reference_contact_latched = False
                self.reference_contact_wall_time = None
                self.event("LAUNCH", f"TTC={self.current_ttc:.3f}s speed={np.linalg.norm(vel):.3f}m/s")
                self.set_state("POLICY")
            return

        if self.state == "POLICY":
            wall_time = now - self.motion_start_t
            ball_state = self._ball_state(wall_time)
            if ball_state is None:
                self.damp("no valid fresh ball observation")
                return
            ball, world, vel = ball_state
            if self.args.scripted_ball:
                motion_time = wall_time
            else:
                self.current_ttc = self.dynamic_clock.time_to_catch(world, vel)
                if self.reference_contact_latched:
                    motion_time = self.cfg.contact_time + (wall_time - self.reference_contact_wall_time)
                else:
                    motion_time = max(self.max_reference_time, self.dynamic_clock.reference_time(world, vel))
                    self.max_reference_time = motion_time
                    if motion_time >= self.cfg.contact_time - 1e-3:
                        self.reference_contact_latched = True
                        self.reference_contact_wall_time = wall_time
                motion_time = float(np.clip(motion_time, 0.0, self.ref.duration))
            self.current_reference_time = motion_time
            result = self.runtime.step(
                state.q,
                state.dq,
                state.gyro,
                state.quat,
                self.base_pos,
                motion_time,
                ball_pos_local=ball,
                previous_target_q=self.policy_target_q,
            )
            self.policy_target_q = result.target_q.copy()
            if result.abort:
                self.damp(result.abort)
                return
            target = self._slew(result.target_q, self.cmd_q, self.args.target_rate / self.args.policy_hz)
            with self.cmd_lock:
                self.cmd_q, self.cmd_kp, self.cmd_kd = target, self.cfg.kp, self.cfg.kd
            self.send_command(now=True)
            if motion_time > self.ref.duration:
                self.damp("reference finished")

    def _record(self, state: gc.G1State, motion_time: float, action=None, target=None, ball=None) -> None:
        self.rec["t"].append(time.monotonic() - self.t0)
        self.rec["state"].append(self.state)
        self.rec["motion_time"].append(motion_time)
        self.rec["q"].append(state.q.copy())
        self.rec["dq"].append(state.dq.copy())
        self.rec["action"].append(np.zeros(N) if action is None else np.asarray(action).copy())
        self.rec["target_q"].append(self.cmd_q.copy() if target is None else np.asarray(target).copy())
        self.rec["temp"].append(state.temp.astype(np.float32).copy())
        self.rec["ball"].append(np.zeros(3) if ball is None else np.asarray(ball).copy())
        self.rec["ball_world"].append(np.zeros(3) if self.last_ball_world is None else self.last_ball_world.astype(np.float32))
        self.rec["ball_vel"].append(np.zeros(3) if self.last_ball_vel is None else self.last_ball_vel.astype(np.float32))
        self.rec["ttc"].append(float(self.current_ttc) if np.isfinite(self.current_ttc) else np.nan)

    def save(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        path = self.args.log_dir / f"humanx_{stamp}.npz"
        arrays = {k: np.asarray(v) for k, v in self.rec.items() if len(v)}
        meta = {"args": {k: str(v) for k, v in vars(self.args).items()}, "events": self.events, "hand_type": self.cfg.hand_type}
        np.savez_compressed(path, **arrays, meta=json.dumps(meta))
        print(f"[log] {path}", flush=True)

    def run(self) -> None:
        args = self.args
        print(f"HumanX real runner. Hand type: {self.cfg.hand_type}", flush=True)
        print(f"Base position offset: {args.base_x}, {args.base_y}, {args.base_z}; yaw offset: {args.base_yaw} deg", flush=True)
        print(f"Command rate: {args.cmd_hz:.0f} Hz; policy rate: {args.policy_hz:.0f} Hz; target slew: {args.target_rate:.1f} rad/s", flush=True)
        print("POLICY is locked until Sim2Sim passes or --allow-unvalidated-policy is explicitly supplied.", flush=True)
        print(f"Dynamic reference: t_ref = {self.cfg.contact_time:.2f}s - TTC; WAIT_BALL starts POLICY when the ball launches.", flush=True)
        self.hand = Dex3HandCommander(self.cfg, domain=args.domain, iface=args.iface)
        if self.hand.enabled:
            self.hand.send_ready()
            print("Dex3 ready command sent; hand state must confirm before POLICY.", flush=True)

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

        watcher = gb.BridgeWatcher(self.bridge)
        if not watcher.wait_ready(5.0):
            self.bridge.quit()
            raise SystemExit("rt/lowcmd watcher did not start")
        n0 = watcher.count
        time.sleep(1.0)
        if watcher.count - n0 > 10:
            self.bridge.quit()
            raise SystemExit("foreign rt/lowcmd publisher detected; release the Unitree motion service and retry")
        watcher.close()

        ans = input("Robot on hoist / area clear / L2+B tested? Type 'yes' to start DAMP/ALIGN/HOLD: ")
        if ans.strip() != "yes":
            self.bridge.quit()
            raise SystemExit("not confirmed")

        self.accept_buttons = True
        cmd_thread = threading.Thread(target=self.command_loop, name="humanx_lowcmd", daemon=True)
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
                    self._record(state, self.current_reference_time, ball=self.last_ball_local)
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
            self.save()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=REPO / "humanx")
    parser.add_argument("--config", default="deploy_config.json")
    parser.add_argument("--iface", required=True)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--expected-mode-machine", type=int, default=5)
    parser.add_argument("--policy-hz", type=float, default=100.0)
    parser.add_argument("--cmd-hz", type=float, default=1000.0)
    parser.add_argument("--align-seconds", type=float, default=3.0)
    parser.add_argument("--hold-min-s", type=float, default=1.0)
    parser.add_argument("--target-rate", type=float, default=1000.0, help="default matches training; lower values change policy dynamics")
    parser.add_argument("--max-temp", type=float, default=75.0)
    parser.add_argument("--max-tilt-deg", type=float, default=60.0)
    parser.add_argument("--base-x", type=float, default=0.0)
    parser.add_argument("--base-y", type=float, default=0.0)
    parser.add_argument("--base-z", type=float, default=0.0)
    parser.add_argument("--base-yaw", type=float, default=0.0)
    parser.add_argument("--ball-socket", default="/tmp/g1_humanx_ball_obs.sock")
    parser.add_argument("--ball-max-age", type=float, default=0.2)
    parser.add_argument("--ttc-radius", type=float, default=0.25)
    parser.add_argument("--min-launch-speed", type=float, default=0.3, help="minimum ball speed to leave WAIT_BALL [m/s]")
    parser.add_argument("--launch-confirm-frames", type=int, default=3, help="consecutive POLICY-rate frames required to confirm launch")
    parser.add_argument("--max-start-ttc", type=float, default=2.0, help="maximum estimated TTC allowed to start POLICY [s]")
    parser.add_argument("--wait-ball-timeout", type=float, default=30.0)
    parser.add_argument("--scripted-ball", action="store_true")
    parser.add_argument("--no-policy", action="store_true")
    parser.add_argument("--allow-unvalidated-policy", action="store_true")
    parser.add_argument("--allow-ssh", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=REPO / "deploy_logs/humanx_real")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.domain == 0 and (os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY")) and not args.allow_ssh:
        raise SystemExit("REFUSED: run on the local console; SSH/Wi-Fi loss must not take down the controller")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    HumanXRealRunner(args).run()
