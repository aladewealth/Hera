"""v0.4.2: overhead depth obs flag (default off) - shape, off/on, no effect on dynamics, plate visible and moves."""
from pathlib import Path

import gymnasium as gym
import numpy as np

import hera
from hera.controllers.stabilizer import BimanualScriptedController

ROOT = Path(__file__).resolve().parents[1]
C = str(ROOT / "configs/condition_C.json")
CR = str(ROOT / "configs/condition_C_randomized.json")


def test_flag_off_by_default():
    env = gym.make(hera.ENV_ID, config=C)
    obs, _ = env.reset(seed=0)
    assert "overhead_depth" not in obs
    assert "overhead_depth" not in env.observation_space.spaces
    assert set(obs) == {"proprioception", "contact"}


def test_flag_on_shape_and_space():
    env = gym.make(hera.ENV_ID, config=C, overhead_depth=True, overhead_depth_size=48)
    obs, _ = env.reset(seed=0)
    assert obs["overhead_depth"].shape == (48, 48, 1) and obs["overhead_depth"].dtype == np.uint8
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(np.zeros(14))
    assert env.observation_space.contains(obs)
    img = obs["overhead_depth"][..., 0]
    assert img.min() < 5 and img.max() > 100      # table near 0, arms high


def test_flag_does_not_change_dynamics():
    def run(flag):
        env = gym.make(hera.ENV_ID, config=CR, overhead_depth=flag, overhead_depth_size=32)
        obs, info = env.reset(seed=7)
        ctl = BimanualScriptedController(env)
        P = []
        for _ in range(40):
            obs, *_ = env.step(ctl.act())
            P.append(np.concatenate([obs["proprioception"], obs["contact"]]))
        return np.stack(P)
    np.testing.assert_array_equal(run(False), run(True))


def test_hold_between_refreshes_and_plate_shift():
    env = gym.make(hera.ENV_ID, config=C, overhead_depth=True, overhead_depth_size=64, overhead_depth_every=3)
    o0, _ = env.reset(seed=0)
    u = env.unwrapped
    imgs = [o0["overhead_depth"]]
    for _ in range(3):
        o, *_ = env.step(np.zeros(14) + 0.5)
        imgs.append(o["overhead_depth"])
    np.testing.assert_array_equal(imgs[1], imgs[2])       # steps 1, 2 hold the step-0 frame? (refresh at 0, 3)
    np.testing.assert_array_equal(imgs[0], imgs[1])
    # moving the plate 3 cm in +x moves its image (fresh render)
    a = u.overhead_depth_image().astype(int)
    u.data.qpos[u.ids.plate_qpos] += 0.03
    import mujoco
    mujoco.mj_forward(u.model, u.data)
    b = u.overhead_depth_image().astype(int)
    assert np.abs(a - b).sum() > 200
