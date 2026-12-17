"""v0.4.1 normalizer hardening for BC: gripper std floor and Gaussian obs noise during BC. Fast (no MJX env)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("brax")

import jax.numpy as jp  # noqa: E402

from hera.mjx.bcppo import (BC_OBS_NOISE, GRIP_DIMS, GRIP_STD_FLOOR, fit_normalizer, init_params,  # noqa: E402
                            make_networks, train_bc)


class _StubEnv:
    observation_size = {"state": (70,), "privileged_state": (90,)}
    action_size = 14


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    st = rng.normal(0, 0.5, (n, 70)).astype(np.float32)
    st[:, 25] = -0.9 + 1e-3 * rng.normal(size=n)          # right gripper ~constant, as in the demos
    st[:, 24] = -0.9 + 0.05 * rng.normal(size=n)
    pr = np.concatenate([st, rng.normal(0, 0.5, (n, 20)).astype(np.float32)], 1)
    return {"state": st, "priv": pr, "action": np.tanh(rng.normal(size=(n, 14))).astype(np.float32)}


def test_defaults():
    assert GRIP_DIMS == (24, 25) and GRIP_STD_FLOOR == 0.3 and 0 < BC_OBS_NOISE <= 0.05


def test_gripper_std_floor():
    ds = _data()
    norm = fit_normalizer(_StubEnv(), [ds])
    for k in ("state", "privileged_state"):
        s = np.asarray(norm.std[k])
        assert s[24] >= 0.3 - 1e-6 and s[25] >= 0.3 - 1e-6, (k, s[24:26])
        assert np.all(s >= (0.1 if k == "state" else 0.05) - 1e-6)
    s = np.asarray(norm.std["state"])
    assert abs(s[0] - ds["state"][:, 0].std()) < 0.05            # other dims untouched
    # the v0.4 CPU/MJX gap (-0.70 vs -0.90) is now < 1 normalised unit instead of ~2
    assert abs(-0.70 - -0.90) / s[25] < 1.0
    old = fit_normalizer(_StubEnv(), [ds], grip_std_floor=0.0)    # floor off -> global 0.1 floor, as in v0.4
    assert abs(float(old.std["state"][25]) - 0.1) < 1e-6


@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_train_bc_obs_noise_runs(noise):
    ds = _data(512)
    env = _StubEnv()
    net, _ = make_networks(env, (32, 32), (32,))
    norm = fit_normalizer(env, [ds])
    _, pol, _ = init_params(net, env, jax.random.PRNGKey(0))
    pol, hist = train_bc(net, pol, norm, ds, steps=20, batch_size=64, lr=1e-3, key=jax.random.PRNGKey(1),
                         log_every=10, log=lambda *_: None, obs_noise=noise)
    assert len(hist) == 2 and np.isfinite(hist[-1]["loss"])
