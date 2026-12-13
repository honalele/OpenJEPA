import numpy as np
import pytest

pytest.importorskip("ogbench")

from openjepa.envs.cube import CubeEnv  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return CubeEnv(video_size=256)


def test_render_shapes(env):
    env.reset(seed=0)
    assert env.obs().shape == (224, 224, 3) and env.obs().dtype == np.uint8
    assert env.frame().shape == (256, 256, 3)


def test_success_when_target_at_cube(env):
    env.reset(seed=0)
    env.set_target(env.cube_pos())
    assert env.step(np.zeros(5))


def test_no_success_when_target_far(env):
    env.reset(seed=0)
    env.set_target(env.cube_pos() + np.array([0.0, 0.2, 0.0]))
    assert not env.step(np.zeros(5))
