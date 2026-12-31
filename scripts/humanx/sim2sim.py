#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from humanx_deploy import HumanXConfig, HumanXRuntime  # noqa: E402
from humanx_deploy.math_utils import projected_gravity  # noqa: E402


def short(name: str) -> str:
    return name.split("/")[-1]


def build_robot(model: mujoco.MjModel, joint_names: tuple[str, ...]):
    names = [short(model.joint(i).name) for i in range(model.njnt)]
    missing = [name for name in joint_names if name not in names]
    if missing:
        raise ValueError(f"MJCF missing HumanX joints: {missing}")
    jid = np.array([names.index(name) for name in joint_names])
    qadr = model.jnt_qposadr[jid]
    dadr = model.jnt_dofadr[jid]
    free = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"expected one free root joint, found {len(free)}")
    fq = model.jnt_qposadr[free[0]]
    fv = model.jnt_dofadr[free[0]]
    actuator_joints = [int(model.actuator_trnid[a, 0]) for a in range(model.nu)]
    act = np.array([actuator_joints.index(int(j)) for j in jid])
    return qadr, dadr, fq, fv, act


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=REPO / "humanx")
    parser.add_argument("--config", default="deploy_config.json")
    parser.add_argument("--model", type=Path, default=REPO / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
    parser.add_argument("--seconds", type=float, default=None, help="catch-motion POLICY duration; default is the reference duration")
    parser.add_argument("--standby-seconds", type=float, default=0.0, help="PD hold at the reference first frame before POLICY")
    parser.add_argument("--init-pose", choices=("reference", "default"), default="reference")
    parser.add_argument("--target-rate", type=float, default=2.0, help="maximum joint target slew [rad/s]")
    parser.add_argument("--policy-hz", type=float, default=100.0)
    parser.add_argument("--output", type=Path, default=REPO / "deploy_logs/humanx_sim2sim_smoke.json")
    parser.add_argument("--video", type=Path, default=None, help="optional MP4 output path")
    parser.add_argument("--video-fps", type=float, default=30.0)
    args = parser.parse_args()

    if (args.seconds is not None and args.seconds <= 0.0) or args.standby_seconds < 0.0 or args.target_rate <= 0.0 or args.policy_hz <= 0.0 or args.video_fps <= 0.0:
        raise ValueError("seconds and rates must be positive; standby-seconds must be non-negative")

    cfg = HumanXConfig.load(args.bundle, args.config)
    runtime = HumanXRuntime(cfg)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    qadr, dadr, fq, fv, act = build_robot(model, cfg.joint_names)

    ref = runtime.reference
    if args.seconds is None:
        args.seconds = ref.duration
    initial_q = ref.dof[0].copy() if args.init_pose == "reference" else cfg.default_q.copy()
    data.qpos[fq : fq + 3] = ref.root_pos[0]
    data.qpos[fq + 3 : fq + 7] = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    data.qpos[qadr] = initial_q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    policy_dt = 1.0 / args.policy_hz
    substeps = int(round(policy_dt / model.opt.timestep))
    if substeps < 1:
        raise ValueError("policy frequency must be <= physics frequency")
    steps = int(round((args.standby_seconds + args.seconds) / model.opt.timestep))
    runtime.reset(initial_q)
    target_q = initial_q.copy()
    min_height = np.inf
    standby_min_height = np.inf
    motion_min_height = np.inf
    max_tilt = 0.0
    max_vel_frac = 0.0
    max_action = 0.0
    max_torque_frac = 0.0
    tracking_error_sum = 0.0
    tracking_error_count = 0
    aborts: list[str] = []
    sim_time = 0.0
    standby_steps = 0
    motion_steps = 0

    video_writer = None
    renderer = None
    camera = None
    video_stride = max(1, int(round((1.0 / args.video_fps) / model.opt.timestep)))
    if args.video is not None:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), args.video_fps, (640, 480))
        if not video_writer.isOpened():
            raise RuntimeError(f"cannot open video writer: {args.video}")
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 2.6
        camera.azimuth = 135.0
        camera.elevation = -20.0

    try:
        for step in range(steps):
            in_standby = sim_time < args.standby_seconds
            if step % substeps == 0:
                q = data.qpos[qadr].copy()
                dq = data.qvel[dadr].copy()
                quat = data.qpos[fq + 3 : fq + 7].copy()
                gyro = data.qvel[fv + 3 : fv + 6].copy()
                root_pos = data.qpos[fq : fq + 3].copy()
                if in_standby:
                    target_q = initial_q.copy()
                    standby_steps += 1
                else:
                    if step == int(round(args.standby_seconds / model.opt.timestep)):
                        runtime.reset(initial_q)
                        target_q = initial_q.copy()
                    motion_time = sim_time - args.standby_seconds
                    result = runtime.step(q, dq, gyro, quat, root_pos, motion_time, previous_target_q=target_q)
                    max_delta = args.target_rate * policy_dt
                    target_q = np.clip(result.target_q, target_q - max_delta, target_q + max_delta)
                    max_action = max(max_action, float(np.max(np.abs(result.action))))
                    tracking_error_sum += float(np.mean(np.abs(target_q - q)))
                    tracking_error_count += 1
                    if result.abort:
                        aborts.append(f"{result.abort} @ motion t={sim_time:.3f}s")
                    motion_steps += 1

            q = data.qpos[qadr]
            dq = data.qvel[dadr]
            tau = cfg.kp * (target_q - q) - cfg.kd * dq
            tau = np.clip(tau, -cfg.effort_limit, cfg.effort_limit)
            max_torque_frac = max(max_torque_frac, float(np.max(np.abs(tau) / cfg.effort_limit)))
            data.ctrl[act] = tau
            mujoco.mj_step(model, data)
            sim_time += model.opt.timestep
            height = float(data.qpos[fq + 2])
            min_height = min(min_height, height)
            if in_standby:
                standby_min_height = min(standby_min_height, height)
            else:
                motion_min_height = min(motion_min_height, height)
            quat = data.qpos[fq + 3 : fq + 7]
            max_tilt = max(max_tilt, float(np.arccos(np.clip(-projected_gravity(quat)[2], -1.0, 1.0))))
            max_vel_frac = max(max_vel_frac, float(np.max(np.abs(data.qvel[dadr]) / cfg.vel_limit)))

            if video_writer is not None and step % video_stride == 0:
                camera.lookat[:] = data.qpos[fq : fq + 3]
                renderer.update_scene(data, camera=camera)
                frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                phase = "STANDBY" if in_standby else "CATCH"
                cv2.putText(frame, f"{args.config}  {phase}  t={sim_time:.2f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"policy {args.policy_hz:.0f}Hz  physics {1.0 / model.opt.timestep:.0f}Hz  slew {args.target_rate:.1f}rad/s", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                video_writer.write(frame)
    finally:
        if video_writer is not None:
            video_writer.release()
        if renderer is not None:
            renderer.close()

    report = {
        "status": "passed" if not aborts and min_height > 0.5 and max_tilt < np.radians(60.0) and max_vel_frac < 1.0 else "failed",
        "config": args.config,
        "hand_type": cfg.hand_type,
        "seconds": args.seconds,
        "standby_seconds": args.standby_seconds,
        "init_pose": args.init_pose,
        "target_rate_rad_s": args.target_rate,
        "reference_duration": ref.duration,
        "policy_hz": args.policy_hz,
        "physics_hz": 1.0 / model.opt.timestep,
        "standby_steps": standby_steps,
        "motion_steps": motion_steps,
        "min_pelvis_height": min_height,
        "standby_min_pelvis_height": standby_min_height if standby_steps else None,
        "motion_min_pelvis_height": motion_min_height,
        "max_tilt_rad": max_tilt,
        "max_joint_velocity_fraction": max_vel_frac,
        "max_abs_action": max_action,
        "max_torque_fraction": max_torque_frac,
        "mean_tracking_error_rad": tracking_error_sum / max(tracking_error_count, 1),
        "aborts": aborts[:20],
        "num_aborts": len(aborts),
        "video": str(args.video) if args.video is not None else None,
        "note": "Scripted ball observation from the reference; body dynamics use the official G1 MJCF. Dex3 finger contact is not simulated.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
