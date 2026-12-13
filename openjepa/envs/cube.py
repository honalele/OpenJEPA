"""OGBench single-cube manipulation (UR5e arm, MuJoCo) as LeWM sees it: 224x224 'front_pixels'.

Matches the le-wm Cube dataset frames (mean |diff| ~1.1/255): OGBench's visual variant (purple
gripper, 'front_pixels' camera) with an opaque arm. The state-based variant uses another view.

Needs the `sim` extra. Rendering is headless (EGL) unless MUJOCO_GL is already set.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402


class CubeEnv:
    def __init__(self, obs_size: int = 224, video_size: int = 720, seed: int = 0):
        import ogbench

        # env_only=True: never triggers OGBench's own dataset download.
        self.env = ogbench.make_env_and_datasets(
            "visual-cube-single-play-v0",
            env_only=True,
            width=obs_size,
            height=obs_size,
            pixel_transparent_arm=False,
        )
        self.env.reset(seed=seed)
        self.u = self.env.unwrapped
        vis = self.u.model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, video_size), max(vis.offheight, video_size)
        self._video = mujoco.Renderer(self.u.model, video_size, video_size)

    def reset(self, qpos=None, qvel=None, seed=None):
        """Random episode, or the exact simulator state (qpos, qvel), e.g. from a dataset."""
        self.env.reset(seed=seed)
        if qpos is not None:
            self.u.set_state(np.asarray(qpos), np.asarray(qvel))

    def set_target(self, pos, quat=None):
        mid = self.u._cube_target_mocap_ids[0]
        self.u.data.mocap_pos[mid] = pos
        if quat is not None:
            self.u.data.mocap_quat[mid] = quat
        mujoco.mj_forward(self.u.model, self.u.data)

    def obs(self) -> np.ndarray:
        """(obs_size, obs_size, 3) uint8 from the 'front_pixels' camera: the model's input."""
        return self.env.render()

    def frame(self) -> np.ndarray:
        """High-resolution view of what the model sees, for videos."""
        self._video.update_scene(self.u.data, camera="front_pixels")
        return self._video.render()

    def step(self, action) -> bool:
        """One step, 5-D action in [-1, 1]. Returns success: cube within 4 cm of target."""
        return bool(self.env.step(np.clip(action, -1, 1))[-1]["success"])

    def cube_pos(self) -> np.ndarray:
        return self.u.data.joint("object_joint_0").qpos[:3].copy()
