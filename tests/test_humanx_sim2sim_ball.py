from __future__ import annotations

import importlib.util
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("humanx_sim2sim", REPO / "scripts/humanx/sim2sim.py")
sim2sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sim2sim)

from humanx_deploy import HumanXConfig  # noqa: E402


def test_ball_physics_adds_dynamic_ball_and_preserves_robot_mapping():
    cfg = HumanXConfig.load(REPO / "humanx")
    ref = np.load(cfg.reference_path)
    model, ball_jid, ball_gid = sim2sim.add_ball(
        REPO / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml",
        ref["obj_pos"][0],
        (ref["obj_pos"][1] - ref["obj_pos"][0]) / float(ref["fps"]),
        {"radius": 0.1, "mass": 0.5, "friction": 1.0},
        cfg.hand_type,
    )
    assert model.jnt_type[ball_jid] == mujoco.mjtJoint.mjJNT_FREE
    assert model.geom_size[ball_gid][0] == 0.1
    assert model.body_mass[model.geom_bodyid[ball_gid]] == 0.5
    qadr, dadr, fq, fv, act = sim2sim.build_robot(model, cfg.joint_names)
    assert len(qadr) == len(dadr) == len(act) == 29
    assert model.njnt == 31


def test_dex3_proxy_exists_only_for_dex3_config():
    ref = np.load(REPO / "humanx/reference/catch_reference.npz")
    args = (
        REPO / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml",
        ref["obj_pos"][0],
        (ref["obj_pos"][1] - ref["obj_pos"][0]) / float(ref["fps"]),
        {"radius": 0.1, "mass": 0.5, "friction": 1.0},
    )
    dex3, _, _ = sim2sim.add_ball(*args, "dex3_1_fixed_open")
    rubber, _, _ = sim2sim.add_ball(*args, "rubber_fixed")
    assert mujoco.mj_name2id(dex3, mujoco.mjtObj.mjOBJ_GEOM, "humanx_dex3_palm_left") >= 0
    assert mujoco.mj_name2id(rubber, mujoco.mjtObj.mjOBJ_GEOM, "humanx_dex3_palm_left") < 0
