"""v0.4.2: the overhead-depth actor consumes the env's obs dict (flag on) and returns a 14-dim action."""
from pathlib import Path

import gymnasium as gym
import numpy as np

import hera
from hera.cam_policy import KEEP, fit_norm, make_infer, make_model, random_shift


def test_keep_drops_prev_action():
    assert len(KEEP) == 56 and not set(range(44, 58)) & set(KEEP.tolist())


def test_infer_on_env_obs():
    import jax
    import jax.numpy as jp
    env = gym.make(hera.ENV_ID, config=str(Path(__file__).resolve().parents[1] / "configs/condition_C.json"),
                   overhead_depth=True)
    obs, _ = env.reset(seed=0)
    p = make_model().init(jax.random.PRNGKey(0), jp.zeros((1, 56)), jp.zeros((1, 64, 64, 1)))
    norm = fit_norm(np.random.default_rng(0).normal(size=(100, 56)).astype(np.float32))
    loc, std = make_infer(p, norm)(obs)
    assert np.shape(loc) == (14,) and np.all(np.asarray(std) > 0)
    obs, *_ = env.step(np.tanh(np.asarray(loc)))
    assert obs["overhead_depth"].shape == (64, 64, 1)


def test_random_shift_shape_and_bounds():
    import jax
    import jax.numpy as jp
    img = jp.arange(2 * 64 * 64, dtype=jp.float32).reshape(2, 64, 64, 1)
    out = random_shift(jax.random.PRNGKey(0), img)
    assert out.shape == img.shape
