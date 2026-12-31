#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from humanx_deploy import HumanXConfig, HumanXOnnxPolicy, HumanXRuntime  # noqa: E402


def verify(bundle: Path, config_name: str = "deploy_config.json") -> dict:
    cfg = HumanXConfig.load(bundle, config_name)
    layout = json.loads((bundle / "obs_layout.json").read_text(encoding="utf-8"))
    verification = json.loads((bundle / "verification.json").read_text(encoding="utf-8"))

    assert cfg.num_joints == 29
    assert np.isclose(cfg.control_dt, 0.01), f"policy dt must be 0.01 s, got {cfg.control_dt}"
    assert cfg.action_scale.shape == (29,)
    assert cfg.kp.shape == cfg.kd.shape == cfg.default_q.shape == (29,)

    actor_dims = [int(field["dim"]) for field in layout["actor_obs"]]
    assert actor_dims == [29, 3, 29, 29, 384, 3, 29, 3, 63]
    assert sum(actor_dims) == 572
    history = layout["history_actor"]
    assert int(history["length"]) == 4
    assert history["order"] == "newest_first"
    assert history["initialization"] == "zeros"
    assert [field["name"] for field in history["fields"]] == [
        "actions", "base_ang_vel", "dof_pos", "dof_vel", "local_curr_ball_position", "projected_gravity"
    ]
    assert sum(int(field["dim"]) for field in history["fields"]) == 96
    assert int(layout["reference_command"]["total_dim"]) == 63
    assert [int(x) for x in layout["reference_command"]["future_steps"]] == [0, 1, 3, 6, 10, 15, 20, 25, 30]

    assert verification.get("passed") is True
    assert verification["onnx_inputs"] == [{"name": "actor_obs", "shape": [1, 572], "type": "tensor(float)"}]
    assert verification["onnx_outputs"] == [{"name": "action", "shape": [1, 29], "type": "tensor(float)"}]

    policy = HumanXOnnxPolicy(cfg.policy_path)
    rng = np.random.default_rng(0)
    max_abs_action = 0.0
    for obs in (np.zeros(572, dtype=np.float32), rng.standard_normal(572).astype(np.float32)):
        action = policy(obs)
        assert action.shape == (29,)
        assert np.all(np.isfinite(action))
        max_abs_action = max(max_abs_action, float(np.max(np.abs(action))))

    runtime = HumanXRuntime(cfg, policy=policy)
    ref = runtime.reference
    quat_wxyz = ref.root_quat_xyzw[0][[3, 0, 1, 2]]
    result = runtime.step(
        q=ref.dof[0],
        dq=np.zeros(29),
        gyro=np.zeros(3),
        quat_wxyz=quat_wxyz,
        root_pos=ref.root_pos[0],
        motion_time=0.5,
    )
    assert result.obs.shape == (572,)
    assert result.reference_command.shape == (63,)
    assert result.target_q.shape == (29,)
    assert result.abort is None
    expected_target = np.clip(cfg.default_q + cfg.action_scale * result.action, cfg.pos_lower, cfg.pos_upper)
    assert np.allclose(result.target_q, expected_target)
    assert np.allclose(result.obs[32:61], ref.dof[0] - cfg.default_q)
    assert np.allclose(result.obs[477:506], cfg.default_q - ref.dof[0])
    assert np.allclose(result.obs[90:474], 0.0)
    assert np.linalg.norm(ref.ball_local(0.5, ref.root_pos[0], quat_wxyz)) > 0.0

    return {
        "status": "passed",
        "bundle": str(bundle),
        "config": config_name,
        "policy_hz": 1.0 / cfg.control_dt,
        "actor_obs_shape": [1, 572],
        "action_shape": [1, 29],
        "history_length": 4,
        "history_frame_dim": 96,
        "reference_command_dim": 63,
        "action_scale_shape": list(cfg.action_scale.shape),
        "pd_error_formula": layout["pd_error_formula"],
        "max_abs_action_smoke": max_abs_action,
        "jit_vs_onnx_max_abs_error": float(verification["max_abs_error_jit_vs_onnx"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the HumanX model/observation contract without PyTorch.")
    parser.add_argument("--bundle", type=Path, default=REPO / "humanx")
    parser.add_argument("--config", default="deploy_config.json")
    args = parser.parse_args()
    report = verify(args.bundle.resolve(), args.config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
