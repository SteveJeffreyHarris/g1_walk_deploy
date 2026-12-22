import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
BRIDGE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(BRIDGE))

from supermimic.deploy import core

spec = importlib.util.spec_from_file_location(
    "official_sim2sim_adapter", REPO / "scripts" / "deploy" / "run_official_sim2sim.py"
)
adapter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adapter
spec.loader.exec_module(adapter)


def load_official_clip_path(path):
    with np.load(path) as data:
        clip = core.Clip(
            name=str(data["name"]),
            goal=data["goal"].astype(np.float32),
            joint_pos=data["joint_pos"].astype(np.float64),
            proj_grav=data["proj_grav"].astype(np.float64),
        )
        clip.anchor_quat_window = data["anchor_quat_window"].astype(np.float32)
    return clip


def official_static_clip(clip, frame):
    frame = int(np.clip(frame, 0, clip.num_frames - 1))
    content = clip.goal[frame].reshape(10, 58).copy()
    content[:, 29:58] = 0.0
    static_goal = np.repeat(content.reshape(1, -1), 2, axis=0)
    static = core.Clip(
        name=f"{clip.name}@{frame}_static",
        goal=static_goal,
        joint_pos=np.repeat(clip.joint_pos[frame][None], 2, axis=0),
        proj_grav=np.repeat(clip.proj_grav[frame][None], 2, axis=0),
    )
    static.anchor_quat_window = np.repeat(
        clip.anchor_quat_window[frame][None], 2, axis=0
    )
    return static


core.Clip.load = classmethod(lambda cls, path: load_official_clip_path(path))
core.OnnxPolicy = adapter.OfficialOnnxPolicy
core.static_clip = official_static_clip

runner_spec = importlib.util.spec_from_file_location(
    "official_g1_runner", BRIDGE / "g1_runner_bridge.py"
)
runner = importlib.util.module_from_spec(runner_spec)
sys.modules[runner_spec.name] = runner
runner_spec.loader.exec_module(runner)

if __name__ == "__main__":
    runner.main()
