"""HERA v0.3 MJX port: shapes, same initial state, reward/cleanliness sanity, and CPU-vs-MJX parity.

Needs the optional MJX stack (jax, mujoco-mjx, brax); skipped otherwise. JIT compiles make these slow on CPU
(~1-2 min total). The condition-C closed-loop parity run is opt-in: HERA_MJX_PARITY_C=1.
"""
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")

import jax.numpy as jp  # noqa: E402

from hera.mjx.env import HeraMJXEnv  # noqa: E402
from hera.mjx.parity import run_pair, verdict  # noqa: E402


@pytest.fixture(scope="module")
def env_c():
    return HeraMJXEnv("configs/condition_C.json")


def test_obs_shapes_and_sizes(env_c):
    s = jax.jit(env_c.reset)(jax.random.PRNGKey(0))
    assert s.obs["state"].shape == (70,)                 # 58 proprio + 12 contact, as the CPU env
    assert s.obs["privileged_state"].shape == (env_c.critic_dim,)
    assert env_c.observation_size == {"state": (70,), "privileged_state": (env_c.critic_dim,)}
    assert env_c.action_size == 14
    assert np.all(np.abs(np.asarray(s.obs["state"])) <= 1.0 + 1e-6)


def test_collision_simplifications(env_c):
    m = env_c.mj_model
    assert not np.any(m.geom_contype) and not np.any(m.geom_conaffinity)   # explicit pairs only
    assert int(np.sum(m.geom_type == 7)) == 0                               # no mesh geoms in the MJX scene
    assert m.opt.cone == 0                                                  # pyramidal
    assert m.nq == env_c.cpu_model.nq and m.nv == env_c.cpu_model.nv       # same state layout as the CPU model


def test_random_steps_reward_and_cleanliness(env_c):
    s = jax.jit(env_c.reset)(jax.random.PRNGKey(1))
    step = jax.jit(env_c.step)
    covs = [float(np.mean(s.pipeline_state.c))]
    key = jax.random.PRNGKey(2)
    for _ in range(8):
        key, k = jax.random.split(key)
        s = step(s, jax.random.uniform(k, (14,), minval=-0.5, maxval=0.5))
        covs.append(float(np.mean(s.pipeline_state.c)))
        assert np.isfinite(float(s.reward))
    assert np.all(np.diff(covs) >= -1e-7)
    # reward sign: no cleaning -> the clean term is exactly 0
    assert float(s.metrics["r_clean"]) >= 0.0


def test_parity_condition_A_scripted():
    r = run_pair("configs/condition_A.json", seed=0)
    v = verdict(r)
    assert v["init_ok"] and v["shapes_ok"], r["init"]
    assert v["monotonic_ok"] and v["reward_sign_ok"]
    assert r["cpu"]["success"] and r["mjx"]["success"], (r["cpu"], r["mjx"])
    assert v["coverage_ok"] and v["drift_ok"], (r["cpu"], r["mjx"])


@pytest.mark.skipif(os.environ.get("HERA_MJX_PARITY_C") != "1", reason="slow; set HERA_MJX_PARITY_C=1")
def test_parity_condition_C_scripted():
    r = run_pair("configs/condition_C.json", seed=0)
    v = verdict(r)
    assert v["all_ok"], (v, r["cpu"], r["mjx"])
