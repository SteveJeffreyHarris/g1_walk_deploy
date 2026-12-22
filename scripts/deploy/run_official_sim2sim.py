import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import mujoco

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from supermimic.deploy import core

OBS_TERMS = (
    ("projected_gravity", 3),
    ("base_ang_vel", 3),
    ("joint_pos", 29),
    ("joint_vel", 29),
    ("actions", 29),
)


def quat_to_mat(q):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=np.float64))
    return mat.reshape(3, 3)


def official_obs_frame(self, q, dq, gyro, quat_wxyz):
    self._current_quat = np.asarray(quat_wxyz, dtype=np.float64)
    return np.concatenate(
        [
            core.projected_gravity(quat_wxyz),
            gyro,
            q - self.cfg.default_joint_pos,
            dq,
            self.last_action,
        ]
    )


def official_goal(self):
    frame = min(self.frame + 1, self.clip.num_frames - 1)
    root_rot = quat_to_mat(self._current_quat)
    rot6d = []
    for target_quat in self.clip.anchor_quat_window[frame]:
        rel_rot = root_rot.T @ quat_to_mat(target_quat)
        rot6d.append(rel_rot[:, :2].reshape(-1))
    return np.concatenate([self.clip.goal[frame], np.concatenate(rot6d)])


def load_official_clip(name):
    path = sim2sim.ART / "clips" / f"{name}.npz"
    with np.load(path) as data:
        clip = core.Clip(
            name=str(data["name"]),
            goal=data["goal"].astype(np.float32),
            joint_pos=data["joint_pos"].astype(np.float64),
            proj_grav=data["proj_grav"].astype(np.float64),
        )
        clip.anchor_quat_window = data["anchor_quat_window"].astype(np.float32)
    return clip


class OfficialOnnxPolicy:
    def __init__(self, path, threads=1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, obs, goal):
        goal = np.asarray(goal, dtype=np.float32).reshape(-1)
        if goal.size == 680:
            goal = goal[:640]
        combined = np.concatenate([obs, goal]).astype(np.float32)
        out = self.sess.run(
            ["actions"],
            {
                "obs": combined[None],
                "time_step": np.zeros((1, 1), dtype=np.float32),
            },
        )
        return out[0][0].astype(np.float64)


core.OBS_TERMS = OBS_TERMS
core.DeployCore.obs_frame = official_obs_frame
core.DeployCore.goal = official_goal

spec = importlib.util.spec_from_file_location(
    "official_sim2sim", REPO / "scripts" / "deploy" / "sim2sim.py"
)
sim2sim = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sim2sim
spec.loader.exec_module(sim2sim)

sim2sim.load_policy = lru_cache(maxsize=None)(
    lambda ckpt: OfficialOnnxPolicy(sim2sim.ART / ckpt / "policy.onnx", threads=1)
)
sim2sim.load_clip = lru_cache(maxsize=None)(load_official_clip)

original_load_model = sim2sim.load_model


def load_model_with_binary(path, lock=False, actuator_model=False):
    path = Path(path)
    if path.suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(str(path))
    return original_load_model(path, lock=lock, actuator_model=actuator_model)


sim2sim.load_model = load_model_with_binary
sim2sim.TRAIN_XML = REPO / "deploy_artifacts" / "models" / "g1_train_scene.mjb"

if os.environ.get("OFFICIAL_SMOKE") == "1":
    sim2sim.CLIPSET_LAT = (0,)
    sim2sim.CLIPSET_ROBUST = ((1.0, 0.0),)

if os.environ.get("OFFICIAL_REF_VEL") == "1":
    original_g2_run = sim2sim.g2_run
    original_set_state = sim2sim.Robot.set_state
    ref_state = {"raw": None}

    def set_state_with_reference_velocity(
        self, root_pos, root_quat, q, root_lin_w=None, root_ang_w=None, dq=None
    ):
        raw = ref_state["raw"]
        if raw is not None and root_lin_w is None:
            root_lin_w = raw["root_lin_vel_w"][0]
            root_ang_w = raw["root_ang_vel_w"][0]
            dq = raw["joint_vel"][0]
        return original_set_state(
            self, root_pos, root_quat, q, root_lin_w, root_ang_w, dq
        )

    def g2_run_with_reference_velocity(options):
        ref_state["raw"] = sim2sim.load_clip_raw(options["clip"])
        try:
            return original_g2_run(options)
        finally:
            ref_state["raw"] = None

    sim2sim.Robot.set_state = set_state_with_reference_velocity
    sim2sim.g2_run = g2_run_with_reference_velocity

sim2sim.UNITREE_XML = Path(
    os.environ.get(
        "G1_UNITREE_XML",
        "/mnt/Ddisk/unitree_mujoco/unitree_robots/g1/scene_29dof.xml",
    )
)

if __name__ == "__main__":
    sim2sim.main()
