"""v0.4.2: perception-like plate-pose obs (cfg.plate_pose_obs). Parity with the MJX port: tests/test_mjx_plate_pose.py."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import hera  # noqa: F401
from hera.actor_obs import BASE_DIM, actor_state, plate_pose_overrides

ROOT = Path(__file__).resolve().parents[1]
C_RAND = str(ROOT / "configs/condition_C_randomized.json")
A = str(ROOT / "configs/condition_A.json")


def _make(cfg, **kw):
    return gym.make(hera.ENV_ID, config=cfg, **kw)


def test_flag_default_off_and_dims():
    off = _make(C_RAND)
    obs, _ = off.reset(seed=3)
    assert "plate_pose" not in obs and "plate_pose" not in off.observation_space.spaces
    assert actor_state(obs).shape == (BASE_DIM,)
    on = _make(C_RAND, plate_pose_obs=True)
    obs, _ = on.reset(seed=3)
    assert obs["plate_pose"].shape == (5,) == on.observation_space["plate_pose"].shape
    assert actor_state(obs).shape == (BASE_DIM + 5,)
    assert on.observation_space.contains(obs)
    vel = _make(C_RAND, plate_pose_obs=True, plate_pose_vel=True)
    obs, _ = vel.reset(seed=3)
    assert obs["plate_pose"].shape == (8,) and actor_state(obs).shape == (BASE_DIM + 8,)
    assert plate_pose_overrides(70) == {} and plate_pose_overrides(75) == dict(plate_pose_obs=True)
    assert plate_pose_overrides(78) == dict(plate_pose_obs=True, plate_pose_vel=True)


def test_flag_does_not_change_dynamics_or_base_obs():
    """Same seed + same actions: the 70 base dims, the plate state and the reset randomisation are bit-identical."""
    off, on = _make(C_RAND).unwrapped, _make(C_RAND, plate_pose_obs=True).unwrapped
    o0, _ = off.reset(seed=11)
    o1, _ = on.reset(seed=11)
    assert off.model.body_mass[off.ids.plate_body] == on.model.body_mass[on.ids.plate_body]
    np.testing.assert_array_equal(off.c, on.c)
    rng = np.random.default_rng(0)
    for _ in range(40):
        np.testing.assert_array_equal(actor_state(o0), actor_state(o1)[:BASE_DIM])
        a = rng.uniform(-0.3, 0.3, 14)
        o0, *_ = off.step(a)
        o1, *_ = on.step(a)
    np.testing.assert_array_equal(off.data.qpos, on.data.qpos)


def test_pose_features_track_true_pose():
    u = _make(C_RAND, plate_pose_obs=True, plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0,
              plate_pose_bias_pos=0.0).unwrapped
    for s in range(5):
        obs, _ = u.reset(seed=s)
        tp, nom, cfg = u.plate_pose_true(), u._nominal["qpos"], u.cfg
        exp = [(tp[0] - nom[0]) / cfg.plate_pose_xy_scale, (tp[1] - nom[1]) / cfg.plate_pose_xy_scale,
               (tp[2] - nom[2]) / cfg.plate_pose_z_scale, np.sin(tp[3]), np.cos(tp[3])]
        np.testing.assert_allclose(obs["plate_pose"], np.clip(exp, -1, 1), atol=1e-6)


def test_noise_statistics():
    """Per-step noise ~5 mm (xyz) / 2 deg (yaw) around the biased pose; per-episode bias ~3 mm (xyz).
    Condition A (pinned plate) so the true pose is constant within an episode."""
    u = _make(A, plate_pose_obs=True).unwrapped
    cfg = u.cfg
    nom = u._nominal["qpos"][:3]
    step_err, yaw_err, ep_mean = [], [], []
    for s in range(300):
        u.reset(seed=s)
        tp = u.plate_pose_true()
        f = np.array([u._plate_pose_estimate() for _ in range(40)], np.float64)
        p = np.c_[f[:, :2] * cfg.plate_pose_xy_scale + nom[:2], f[:, 2] * cfg.plate_pose_z_scale + nom[2]]
        e = p - tp[:3]
        ep_mean.append(e.mean(0))
        step_err.append(e - e.mean(0))
        yaw = np.arctan2(f[:, 3], f[:, 4])
        yaw_err.append((yaw - tp[3] + np.pi) % (2 * np.pi) - np.pi)
    step_std = np.concatenate(step_err).std(0) * np.sqrt(40 / 39)
    assert np.allclose(step_std, cfg.plate_pose_noise_pos, rtol=0.08), step_std
    ystd = np.concatenate(yaw_err).std()
    assert abs(ystd - cfg.plate_pose_noise_yaw) < 0.1 * cfg.plate_pose_noise_yaw, ystd
    assert abs(np.concatenate(yaw_err).mean()) < 0.005
    # episode means = bias + noise/sqrt(40); remove the noise share to estimate the bias std
    bias_std = np.sqrt(np.maximum(np.array(ep_mean).var(0) - cfg.plate_pose_noise_pos ** 2 / 40, 0))
    assert np.allclose(bias_std, cfg.plate_pose_bias_pos, rtol=0.2), bias_std
    assert np.all(np.abs(np.array(ep_mean).mean(0)) < 0.0008)


def test_bias_fixed_within_episode_and_seeded():
    u = _make(C_RAND, plate_pose_obs=True).unwrapped
    u.reset(seed=5)
    b = u._pose_bias.copy()
    for _ in range(5):
        u.step(np.zeros(14))
    np.testing.assert_array_equal(b, u._pose_bias)
    o1, _ = u.reset(seed=5)
    np.testing.assert_array_equal(b, u._pose_bias)
    o2, _ = u.reset(seed=5)
    np.testing.assert_array_equal(o1["plate_pose"], o2["plate_pose"])   # same seed -> same noise draws
    u.reset(seed=6)
    assert not np.allclose(b, u._pose_bias)


def test_mjx_env_plate_pose_default_off():
    """v0.4.2 PPO: the MJX env now has the same flag (parity in tests/test_mjx_plate_pose.py); default stays 70 dims."""
    pytest.importorskip("jax")
    pytest.importorskip("brax")
    from hera.mjx.env import HeraMJXEnv
    assert HeraMJXEnv(C_RAND, shaping=None).observation_size["state"] == (70,)
    assert HeraMJXEnv(C_RAND, shaping=None, plate_pose_obs=True).observation_size["state"] == (75,)
