from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from humanx_deploy import Dex3FixedHand, DynamicCatchClock, HumanXConfig, HumanXOnnxPolicy, HumanXRuntime  # noqa: E402


def test_config_and_policy_contract():
    cfg = HumanXConfig.load(REPO / "humanx")
    assert cfg.num_joints == 29
    assert cfg.control_dt == 0.01
    assert cfg.policy_path.exists()
    assert cfg.reference_path.exists()
    policy = HumanXOnnxPolicy(cfg.policy_path)
    action = policy(np.zeros(572, dtype=np.float32))
    assert action.shape == (29,)
    assert np.all(np.isfinite(action))


def test_reference_and_observation_contract():
    cfg = HumanXConfig.load(REPO / "humanx")
    runtime = HumanXRuntime(cfg)
    ref = runtime.reference
    assert ref.hand_world.shape == (ref.num_frames, 2, 3)
    assert np.all(np.isfinite(ref.hand_world))
    quat = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    command = ref.command(0.5, ref.root_pos[0], quat)
    assert command.shape == (63,)
    assert np.all(np.isfinite(command))
    result = runtime.step(
        q=ref.dof[0],
        dq=np.zeros(29),
        gyro=np.zeros(3),
        quat_wxyz=quat,
        root_pos=ref.root_pos[0],
        motion_time=0.5,
    )
    assert result.obs.shape == (572,)
    assert result.target_q.shape == (29,)
    assert result.abort is None
    np.testing.assert_allclose(result.obs[0:29], np.zeros(29))
    np.testing.assert_allclose(result.obs[29:32], np.zeros(3))
    np.testing.assert_allclose(result.obs[32:61], ref.dof[0] - cfg.default_q)
    np.testing.assert_allclose(result.obs[61:90], np.zeros(29))
    np.testing.assert_allclose(result.obs[90:474], np.zeros(384))
    np.testing.assert_allclose(result.obs[474:477], ref.ball_local(0.5, ref.root_pos[0], quat))
    np.testing.assert_allclose(result.obs[477:506], cfg.default_q - ref.dof[0])
    np.testing.assert_allclose(result.obs[509:572], command)
    result2 = runtime.step(
        q=ref.dof[0],
        dq=np.zeros(29),
        gyro=np.zeros(3),
        quat_wxyz=quat,
        root_pos=ref.root_pos[0],
        motion_time=0.51,
    )
    np.testing.assert_allclose(result2.obs[0:29], result.action)
    np.testing.assert_allclose(result2.obs[90:119], np.zeros(29))


def test_history_and_standby_contract():
    cfg = HumanXConfig.load(REPO / "humanx")
    runtime = HumanXRuntime(cfg)
    ref = runtime.reference
    quat = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    frame = runtime.obs_builder._frame(
        ref.dof[0],
        np.zeros(29),
        np.zeros(3),
        quat,
        np.zeros(29),
        ref.ball_local(0.0, ref.root_pos[0], quat),
    )
    assert frame.shape == (96,)
    command = ref.stand_command()
    assert command.shape == (63,)
    assert np.all(np.isfinite(command))
    runtime.reset(cfg.default_q)
    np.testing.assert_allclose(
        cfg.default_q + cfg.action_scale * runtime.last_action,
        cfg.default_q,
    )
    runtime.reset(ref.dof[0])
    np.testing.assert_allclose(runtime.last_action, np.zeros(29))


def test_fixed_hand_pose():
    cfg = HumanXConfig.load(REPO / "humanx")
    hand = Dex3FixedHand.from_config(cfg)
    values = hand.positions()
    assert len(values) == 14
    assert np.isclose(values[0], -np.pi / 3.0)
    assert np.isclose(values[7], np.pi / 3.0)
    assert all(np.isclose(values[i], 0.0) for i in range(14) if i not in (0, 7))


def test_dynamic_catch_clock():
    cfg = HumanXConfig.load(REPO / "humanx")
    ref = HumanXRuntime(cfg).reference
    clock = DynamicCatchClock(ref)
    ball_pos = ref.obj_pos[0]
    ball_vel = (ref.obj_pos[1] - ref.obj_pos[0]) / ref.dt
    assert np.isinf(clock.time_to_catch(ball_pos, np.zeros(3)))
    assert clock.reference_time(ball_pos, np.zeros(3)) == 0.0
    ttc = clock.time_to_catch(ball_pos, ball_vel)
    assert 0.8 < ttc < 1.0
    assert 0.0 <= clock.reference_time(ball_pos, ball_vel) <= cfg.contact_time
    assert ref.sample_dof(0.5).shape == (29,)
    assert ref.sample_root_pos(0.5).shape == (3,)
    assert ref.sample_root_quat_xyzw(0.5).shape == (4,)


def test_rubber_hand_config_and_runtime():
    cfg = HumanXConfig.load(REPO / "humanx", "deploy_config_rubber.json")
    assert cfg.hand_type == "rubber_fixed"
    assert cfg.urdf_path.exists()
    runtime = HumanXRuntime(cfg)
    ref = runtime.reference
    assert ref.hand_world.shape == (ref.num_frames, 2, 3)
    assert np.all(np.isfinite(ref.hand_world))
    result = runtime.step(
        q=ref.dof[0],
        dq=np.zeros(29),
        gyro=np.zeros(3),
        quat_wxyz=ref.root_quat_xyzw[0][[3, 0, 1, 2]],
        root_pos=ref.root_pos[0],
        motion_time=0.5,
    )
    assert result.obs.shape == (572,)
    assert result.abort is None
