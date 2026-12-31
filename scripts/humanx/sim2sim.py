#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--policy-hz", type=float, default=100.0)
    parser.add_argument("--output", type=Path, default=REPO / "deploy_logs/humanx_sim2sim_smoke.json")
    args = parser.parse_args()

    cfg = HumanXConfig.load(args.bundle, args.config)
    runtime = HumanXRuntime(cfg)
    model = mujoco.MjModel.from_xml_path(str(args.model))
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    qadr, dadr, fq, fv, act = build_robot(model, cfg.joint_names)

    ref = runtime.reference
    data.qpos[fq : fq + 3] = ref.root_pos[0]
    data.qpos[fq + 3 : fq + 7] = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    data.qpos[qadr] = ref.dof[0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    policy_dt = 1.0 / args.policy_hz
    substeps = int(round(policy_dt / model.opt.timestep))
    if substeps < 1:
        raise ValueError("policy frequency must be <= physics frequency")
    steps = int(round(args.seconds / model.opt.timestep))
    target_q = cfg.default_q.copy()
    min_height = np.inf
    max_tilt = 0.0
    max_vel_frac = 0.0
    aborts: list[str] = []
    sim_time = 0.0
    for step in range(steps):
        if step % substeps == 0:
            q = data.qpos[qadr].copy()
            dq = data.qvel[dadr].copy()
            quat = data.qpos[fq + 3 : fq + 7].copy()
            gyro = data.qvel[fv + 3 : fv + 6].copy()
            root_pos = data.qpos[fq : fq + 3].copy()
            result = runtime.step(q, dq, gyro, quat, root_pos, sim_time)
            target_q = result.target_q
            if result.abort:
                aborts.append(result.abort)
        q = data.qpos[qadr]
        dq = data.qvel[dadr]
        tau = cfg.kp * (target_q - q) - cfg.kd * dq
        tau = np.clip(tau, -cfg.effort_limit, cfg.effort_limit)
        data.ctrl[act] = tau
        mujoco.mj_step(model, data)
        sim_time += model.opt.timestep
        min_height = min(min_height, float(data.qpos[fq + 2]))
        quat = data.qpos[fq + 3 : fq + 7]
        max_tilt = max(max_tilt, float(np.arccos(np.clip(-projected_gravity(quat)[2], -1.0, 1.0))))
        max_vel_frac = max(max_vel_frac, float(np.max(np.abs(data.qvel[dadr]) / cfg.vel_limit)))

    report = {
        "status": "passed" if not aborts and min_height > 0.5 else "failed",
        "seconds": args.seconds,
        "policy_hz": args.policy_hz,
        "physics_hz": 1.0 / model.opt.timestep,
        "min_pelvis_height": min_height,
        "max_tilt_rad": max_tilt,
        "max_joint_velocity_fraction": max_vel_frac,
        "aborts": aborts[:20],
        "num_aborts": len(aborts),
        "note": "Scripted ball observation from the reference; body dynamics use the official G1 MJCF.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
