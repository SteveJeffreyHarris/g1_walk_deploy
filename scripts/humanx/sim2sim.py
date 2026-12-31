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

from humanx_deploy import DynamicCatchClock, HumanXConfig, HumanXRuntime  # noqa: E402
from humanx_deploy.math_utils import projected_gravity, world_to_heading_local  # noqa: E402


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
    free = [
        i for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
        and short(model.body(model.jnt_bodyid[i]).name) == "pelvis"
    ]
    if len(free) != 1:
        raise ValueError(f"expected one pelvis free root joint, found {len(free)}")
    fq = model.jnt_qposadr[free[0]]
    fv = model.jnt_dofadr[free[0]]
    actuator_joints = [int(model.actuator_trnid[a, 0]) for a in range(model.nu)]
    act = np.array([actuator_joints.index(int(j)) for j in jid])
    return qadr, dadr, fq, fv, act


def add_ball(model_path: Path, initial_pos: np.ndarray, initial_vel: np.ndarray, ball_cfg: dict, hand_type: str):
    spec = mujoco.MjSpec()
    spec.from_file(str(model_path))
    if hand_type != "rubber_fixed":
        for side in ("left", "right"):
            wrist = spec.find_body(f"{side}_wrist_yaw_link")
            wrist.add_geom(
                name=f"humanx_dex3_palm_{side}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.165, 0.0, 0.0],
                size=[0.06, 0.05, 0.025],
                mass=0.0,
                rgba=[0.2, 0.8, 0.3, 0.5],
            )
    body = spec.worldbody.add_body(name="humanx_ball")
    body.pos = np.asarray(initial_pos, dtype=np.float64)
    joint = body.add_freejoint()
    joint.name = "humanx_ball_free"
    geom = body.add_geom(
        name="humanx_ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[float(ball_cfg["radius"]), 0.0, 0.0],
        mass=float(ball_cfg["mass"]),
        rgba=[0.85, 0.35, 0.08, 1.0],
    )
    geom.friction = np.array([float(ball_cfg["friction"]), 0.05, 0.005])
    geom.solref = np.array([0.01, 0.5])
    model = spec.compile()
    model.opt.timestep = 0.001
    ball_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "humanx_ball_free")
    ball_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "humanx_ball_geom")
    return model, ball_jid, ball_gid


def hand_positions(runtime: HumanXRuntime, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, q: np.ndarray) -> np.ndarray:
    root_quat_xyzw = np.asarray(root_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
    transforms = runtime.reference.fk.compute(root_pos, root_quat_xyzw, q, runtime.config.joint_names)
    return np.array(
        [
            (transforms["left_wrist_yaw_link"] @ np.array([0.165, 0.0, 0.0, 1.0]))[:3],
            (transforms["right_wrist_yaw_link"] @ np.array([0.165, 0.0, 0.0, 1.0]))[:3],
        ]
    )


def hand_contact(model: mujoco.MjModel, data: mujoco.MjData, ball_gid: int) -> bool:
    hand_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link"),
    }
    for contact in data.contact:
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if g1 == ball_gid and model.geom_bodyid[g2] in hand_bodies:
            return True
        if g2 == ball_gid and model.geom_bodyid[g1] in hand_bodies:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=REPO / "humanx")
    parser.add_argument("--config", default="deploy_config.json")
    parser.add_argument("--model", type=Path, default=REPO / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml")
    parser.add_argument("--seconds", type=float, default=None, help="catch-motion POLICY duration; default is the reference duration")
    parser.add_argument("--post-seconds", type=float, default=0.0, help="extra PD hold after the reference for catch-outcome inspection")
    parser.add_argument("--standby-seconds", type=float, default=0.0, help="PD hold at the reference first frame before POLICY")
    parser.add_argument("--ball-hold-seconds", type=float, default=0.2, help="total stationary ball time before launch, including final alignment")
    parser.add_argument("--align-seconds", type=float, default=0.1, help="final PD alignment from wait pose to reference first frame before launch")
    parser.add_argument("--dynamic-reference", action="store_true", default=True, help="synchronise reference time to estimated ball time-to-catch")
    parser.add_argument("--fixed-reference", action="store_false", dest="dynamic_reference", help="use the old fixed t_ref=t_wall clock")
    parser.add_argument("--ttc-radius", type=float, default=0.25, help="radius around the reference catch point used for time-to-catch [m]")
    parser.add_argument("--init-pose", choices=("reference", "default"), default="reference")
    parser.add_argument("--wait-pose", choices=("reference", "default"), default="reference", help="PD ready pose while waiting for ball launch")
    parser.add_argument("--target-rate", type=float, default=1000.0, help="joint target slew [rad/s]; default 1000 disables practical slewing to match training")
    parser.add_argument("--policy-hz", type=float, default=100.0)
    parser.add_argument("--no-ball-physics", action="store_false", dest="ball_physics", default=True)
    parser.add_argument("--catch-distance", type=float, default=0.35, help="maximum final ball-to-hand distance for a successful catch [m]")
    parser.add_argument("--output", type=Path, default=REPO / "deploy_logs/humanx_sim2sim_smoke.json")
    parser.add_argument("--video", type=Path, default=None, help="optional MP4 output path")
    parser.add_argument("--video-fps", type=float, default=30.0)
    args = parser.parse_args()

    if (args.seconds is not None and args.seconds <= 0.0) or min(args.post_seconds, args.standby_seconds, args.ball_hold_seconds, args.align_seconds) < 0.0:
        raise ValueError("seconds must be positive and post/standby/hold/align durations non-negative")
    if min(args.target_rate, args.policy_hz, args.video_fps, args.catch_distance, args.ttc_radius) <= 0.0:
        raise ValueError("rates and distances must be positive")
    if args.ball_hold_seconds > 0.0 and args.align_seconds > args.ball_hold_seconds:
        raise ValueError("align-seconds must not exceed ball-hold-seconds")
    if not args.dynamic_reference and args.ball_hold_seconds > 0.0:
        args.ball_hold_seconds = 0.0
        args.align_seconds = 0.0

    cfg = HumanXConfig.load(args.bundle, args.config)
    raw_cfg = json.loads((args.bundle / args.config).read_text(encoding="utf-8"))
    ball_cfg = raw_cfg.get("ball", {"radius": 0.1, "mass": 0.5, "friction": 1.0, "restitution": 0.81})
    runtime = HumanXRuntime(cfg)
    ref = runtime.reference
    if args.seconds is None:
        args.seconds = ref.duration
    dynamic_clock = DynamicCatchClock(ref, catch_radius=args.ttc_radius)

    initial_ball_pos = ref.obj_pos[0].copy()
    initial_ball_vel = (ref.obj_pos[1] - ref.obj_pos[0]) / ref.dt
    dynamic_clock.catch_center = initial_ball_pos + initial_ball_vel * cfg.contact_time + 0.5 * dynamic_clock.gravity * cfg.contact_time**2
    ball_jid = ball_gid = None
    if args.ball_physics:
        model, ball_jid, ball_gid = add_ball(args.model, initial_ball_pos, initial_ball_vel, ball_cfg, cfg.hand_type)
    else:
        model = mujoco.MjModel.from_xml_path(str(args.model))
        model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    qadr, dadr, fq, fv, act = build_robot(model, cfg.joint_names)

    if args.ball_hold_seconds > 0.0:
        wait_q = ref.dof[0].copy() if args.wait_pose == "reference" else cfg.default_q.copy()
        initial_q = ref.dof[0].copy()
    else:
        wait_q = initial_q = ref.dof[0].copy() if args.init_pose == "reference" else cfg.default_q.copy()
    data.qpos[fq : fq + 3] = ref.root_pos[0]
    data.qpos[fq + 3 : fq + 7] = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    data.qpos[qadr] = wait_q
    if ball_jid is not None:
        ball_qadr = model.jnt_qposadr[ball_jid]
        ball_dadr = model.jnt_dofadr[ball_jid]
        data.qpos[ball_qadr : ball_qadr + 3] = initial_ball_pos
        data.qpos[ball_qadr + 3 : ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        data.qvel[ball_dadr : ball_dadr + 3] = 0.0 if args.ball_hold_seconds > 0.0 else initial_ball_vel
    else:
        data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    policy_dt = 1.0 / args.policy_hz
    substeps = int(round(policy_dt / model.opt.timestep))
    if substeps < 1:
        raise ValueError("policy frequency must be <= physics frequency")
    total_seconds = args.standby_seconds + args.ball_hold_seconds + args.seconds + args.post_seconds
    steps = int(round(total_seconds / model.opt.timestep))
    policy_start_step = int(round(args.standby_seconds / model.opt.timestep))
    ball_launch_step = int(round((args.standby_seconds + args.ball_hold_seconds) / model.opt.timestep))
    align_start_step = ball_launch_step - int(round(args.align_seconds / model.opt.timestep))
    policy_end_step = int(round((args.standby_seconds + args.ball_hold_seconds + args.seconds) / model.opt.timestep))
    runtime.reset()
    target_q = wait_q.copy()
    policy_target_q = cfg.default_q.copy()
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
    ball_wait_steps = 0
    align_steps = 0
    motion_steps = 0
    hand_contact_seen = False
    first_contact_time = None
    min_hand_ball_distance = np.inf
    final_hand_ball_distance = None
    final_ball_height = None
    final_ball_speed = None
    current_ttc = float("inf")
    current_reference_time = 0.0
    max_reference_time = 0.0
    reference_contact_latched = False
    reference_contact_wall_time = None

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
        camera.distance = 3.2
        camera.azimuth = 135.0
        camera.elevation = -20.0

    try:
        for step in range(steps):
            in_standby = step < policy_start_step
            in_ball_wait = policy_start_step <= step < align_start_step
            in_align = align_start_step <= step < ball_launch_step
            in_policy = ball_launch_step <= step < policy_end_step
            if ball_jid is not None and (in_ball_wait or in_align):
                data.qpos[model.jnt_qposadr[ball_jid] : model.jnt_qposadr[ball_jid] + 3] = initial_ball_pos
                data.qpos[model.jnt_qposadr[ball_jid] + 3 : model.jnt_qposadr[ball_jid] + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                data.qvel[model.jnt_dofadr[ball_jid] : model.jnt_dofadr[ball_jid] + 6] = 0.0
            if ball_jid is not None and args.ball_hold_seconds > 0.0 and step == ball_launch_step:
                data.qvel[model.jnt_dofadr[ball_jid] : model.jnt_dofadr[ball_jid] + 3] = initial_ball_vel
            if step % substeps == 0:
                q = data.qpos[qadr].copy()
                dq = data.qvel[dadr].copy()
                quat = data.qpos[fq + 3 : fq + 7].copy()
                gyro = data.qvel[fv + 3 : fv + 6].copy()
                root_pos = data.qpos[fq : fq + 3].copy()
                if in_standby or in_ball_wait:
                    target_q = wait_q.copy()
                    if in_standby:
                        standby_steps += 1
                    else:
                        ball_wait_steps += 1
                elif in_align:
                    progress = np.clip((sim_time - (args.standby_seconds + args.ball_hold_seconds - args.align_seconds)) / args.align_seconds, 0.0, 1.0)
                    blend = 0.5 - 0.5 * np.cos(np.pi * progress)
                    target_q = wait_q + blend * (initial_q - wait_q)
                    align_steps += 1
                elif in_policy:
                    if step == ball_launch_step:
                        runtime.reset()
                        target_q = initial_q.copy()
                        policy_target_q = cfg.default_q.copy()
                        max_reference_time = 0.0
                    ball_local = None
                    if args.dynamic_reference and ball_jid is not None:
                        ball_world = data.xpos[model.jnt_bodyid[ball_jid]].copy()
                        ball_vel = data.qvel[model.jnt_dofadr[ball_jid] : model.jnt_dofadr[ball_jid] + 3].copy()
                        ball_local = world_to_heading_local(ball_world, root_pos, quat)
                        if sim_time < args.standby_seconds + args.ball_hold_seconds:
                            current_ttc = float("inf")
                            motion_time = 0.0
                        elif reference_contact_latched:
                            motion_time = cfg.contact_time + (sim_time - reference_contact_wall_time)
                        else:
                            current_ttc = dynamic_clock.time_to_catch(ball_world, ball_vel)
                            motion_time = max(max_reference_time, dynamic_clock.reference_time(ball_world, ball_vel))
                            max_reference_time = motion_time
                            if motion_time >= cfg.contact_time - 1e-3:
                                reference_contact_latched = True
                                reference_contact_wall_time = sim_time
                        current_reference_time = float(np.clip(motion_time, 0.0, ref.duration))
                        motion_time = current_reference_time
                    else:
                        motion_time = sim_time - args.standby_seconds - args.ball_hold_seconds
                        current_reference_time = float(np.clip(motion_time, 0.0, ref.duration))
                        motion_time = current_reference_time
                    result = runtime.step(q, dq, gyro, quat, root_pos, motion_time, ball_pos_local=ball_local, previous_target_q=policy_target_q)
                    policy_target_q = result.target_q.copy()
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
            if in_standby or in_ball_wait or in_align:
                standby_min_height = min(standby_min_height, height)
            elif in_policy:
                motion_min_height = min(motion_min_height, height)
            quat = data.qpos[fq + 3 : fq + 7]
            max_tilt = max(max_tilt, float(np.arccos(np.clip(-projected_gravity(quat)[2], -1.0, 1.0))))
            max_vel_frac = max(max_vel_frac, float(np.max(np.abs(data.qvel[dadr]) / cfg.vel_limit)))

            if ball_jid is not None:
                ball_world = data.xpos[model.jnt_bodyid[ball_jid]].copy()
                hands = hand_positions(runtime, data.qpos[fq : fq + 3], quat, data.qpos[qadr])
                distance = float(np.min(np.linalg.norm(hands - ball_world[None], axis=1)))
                min_hand_ball_distance = min(min_hand_ball_distance, distance)
                if not hand_contact_seen and hand_contact(model, data, ball_gid):
                    hand_contact_seen = True
                    first_contact_time = sim_time
                final_hand_ball_distance = distance
                final_ball_height = float(ball_world[2])
                final_ball_speed = float(np.linalg.norm(data.qvel[model.jnt_dofadr[ball_jid] : model.jnt_dofadr[ball_jid] + 3]))

            if video_writer is not None and step % video_stride == 0:
                camera.lookat[:] = data.qpos[fq : fq + 3]
                renderer.update_scene(data, camera=camera)
                frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                phase = "STANDBY" if in_standby else ("BALL_HOLD" if in_ball_wait else ("ALIGN" if in_align else ("CATCH" if in_policy else "POST")))
                cv2.putText(frame, f"{args.config}  {phase}  t={sim_time:.2f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"policy {args.policy_hz:.0f}Hz  physics {1.0 / model.opt.timestep:.0f}Hz", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(frame, f"t_ref={current_reference_time:.3f}s  ttc={'inf' if not np.isfinite(current_ttc) else f'{current_ttc:.3f}s'}", (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
                if ball_jid is not None:
                    cv2.putText(frame, f"hand contact: {hand_contact_seen}  min d: {min_hand_ball_distance:.3f}m", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
                video_writer.write(frame)
    finally:
        if video_writer is not None:
            video_writer.release()
        if renderer is not None:
            renderer.close()

    stable = not aborts and min_height > 0.5 and max_tilt < np.radians(60.0) and max_vel_frac < 1.0
    catch_success = None
    if args.ball_physics:
        catch_success = bool(
            hand_contact_seen
            and final_hand_ball_distance is not None
            and final_hand_ball_distance < args.catch_distance
            and final_ball_height is not None
            and final_ball_height > 0.15
        )
    report = {
        "status": "passed" if stable and (catch_success is not False) else "failed",
        "policy_stable": stable,
        "config": args.config,
        "hand_type": cfg.hand_type,
        "seconds": args.seconds,
        "post_seconds": args.post_seconds,
        "standby_seconds": args.standby_seconds,
        "ball_hold_seconds": args.ball_hold_seconds,
        "align_seconds": args.align_seconds,
        "dynamic_reference": args.dynamic_reference,
        "ttc_radius": args.ttc_radius,
        "catch_center": dynamic_clock.catch_center.tolist(),
        "final_reference_time": current_reference_time,
        "final_time_to_catch": current_ttc if np.isfinite(current_ttc) else None,
        "reference_contact_latched": reference_contact_latched,
        "init_pose": args.init_pose,
        "wait_pose": args.wait_pose,
        "target_rate_rad_s": args.target_rate,
        "reference_duration": ref.duration,
        "policy_hz": args.policy_hz,
        "physics_hz": 1.0 / model.opt.timestep,
        "standby_steps": standby_steps,
        "ball_wait_steps": ball_wait_steps,
        "align_steps": align_steps,
        "motion_steps": motion_steps,
        "min_pelvis_height": min_height,
        "standby_min_pelvis_height": standby_min_height if (standby_steps or ball_wait_steps or align_steps) else None,
        "motion_min_pelvis_height": motion_min_height,
        "max_tilt_rad": max_tilt,
        "max_joint_velocity_fraction": max_vel_frac,
        "max_abs_action": max_action,
        "max_torque_fraction": max_torque_frac,
        "mean_tracking_error_rad": tracking_error_sum / max(tracking_error_count, 1),
        "ball_physics": args.ball_physics,
        "hand_contact": hand_contact_seen if args.ball_physics else None,
        "first_contact_time": first_contact_time,
        "min_hand_ball_distance": min_hand_ball_distance if args.ball_physics else None,
        "final_hand_ball_distance": final_hand_ball_distance,
        "final_ball_height": final_ball_height,
        "final_ball_speed": final_ball_speed,
        "catch_success": catch_success,
        "aborts": aborts[:20],
        "num_aborts": len(aborts),
        "video": str(args.video) if args.video is not None else None,
        "note": "Dynamic reference uses t_ref = contact_time - estimated_time_to_catch. A stationary ball holds the robot in WAIT_BALL at reference frame 0; POLICY starts at launch. Dex3 uses a box palm proxy; rubber uses official rubber-hand geoms. Finger-level contact is not simulated.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
