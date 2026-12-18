"""v0.4.2: plate-pose actor obs in the MJX env (cfg.plate_pose_obs), CPU vs MJX parity, noise model, PPO options.

Run this module on its own (MJX JIT; a combined pytest run can run out of memory). ~4-6 min on a 2-core CPU.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")
import jax.numpy as jp  # noqa: E402

from hera.mjx.dynparity import POSE_TOL, check, run_dynamic  # noqa: E402
from hera.mjx.env import HeraMJXEnv, Shaping  # noqa: E402

C = "configs/condition_C.json"
C_RAND = "configs/condition_C_randomized.json"
NOISE_OFF = dict(plate_pose_obs=True, plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0, plate_pose_bias_pos=0.0)


@pytest.fixture(scope="module")
def env_quiet():
    return HeraMJXEnv(C_RAND, shaping=None, **NOISE_OFF)


@pytest.fixture(scope="module")
def env_noisy():
    return HeraMJXEnv(C_RAND, shaping=None, plate_pose_obs=True)


def test_dims_and_default_off():
    off = HeraMJXEnv(C_RAND, shaping=None)
    assert off.observation_size == {"state": (70,), "privileged_state": (117,)} and off.plate_pose_dim == 0
    on = HeraMJXEnv(C_RAND, shaping=None, plate_pose_obs=True)
    assert on.observation_size == {"state": (75,), "privileged_state": (117,)}    # critic obs unchanged
    vel = HeraMJXEnv(C_RAND, shaping=None, plate_pose_obs=True, plate_pose_vel=True)
    assert vel.observation_size["state"] == (78,)


@pytest.mark.parametrize("seed", [0, 3])
def test_reset_obs_parity_75_dims(env_quiet, seed):
    """Same reset state, noise off: all 75 actor dims agree (the 70 base dims as before, + the 5 pose dims)."""
    import gymnasium as gym
    import hera
    from hera.actor_obs import actor_state
    from hera.mjx.parity import cpu_reset_state
    cpu = gym.make(hera.ENV_ID, config=C_RAND, **NOISE_OFF).unwrapped
    st = cpu_reset_state(cpu, seed)
    s0 = jax.jit(env_quiet.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                       st["mass"], st["fric"])
    c, m = actor_state(st["obs"]), np.asarray(s0.obs["state"])
    assert c.shape == m.shape == (75,)
    assert np.abs(c[70:] - m[70:]).max() < 1e-4, (c[70:], m[70:])
    assert np.abs(c - m).max() < 1e-3, int(np.abs(c - m).argmax())


def test_dynamic_parity_with_pose_dims(env_quiet):
    """Teacher actions open loop on both backends: the 70-dim group tolerances of v0.4.1 hold, and the pose dims
    stay within POSE_TOL (5 mm xy / 2 mm z / 0.1 in sin, cos yaw)."""
    r = run_dynamic(C_RAND, 0, 120, "teacher", env=env_quiet, cpu_overrides=NOISE_OFF)
    v = check(r)
    assert "pose" in v and all(v.values()), (v, r["per_group_max"])
    assert r["diffs"][:10, 70:].max() < 0.02          # free space: < 1 mm before any contact moves the plate
    assert r["per_group_max"]["pose"] <= POSE_TOL


def test_flag_leaves_base_obs_and_dynamics_identical(env_quiet):
    off = HeraMJXEnv(C_RAND, shaping=None)
    key = jax.random.PRNGKey(5)
    acts = jax.random.uniform(jax.random.PRNGKey(9), (8, 14), minval=-0.4, maxval=0.4)

    def roll(env):
        s = jax.jit(env.reset)(key)
        st = jax.jit(env.step)
        obs = [np.asarray(s.obs["state"][:70])]
        for a in acts:
            s = st(s, a)
            obs.append(np.asarray(s.obs["state"][:70]))
        return np.stack(obs), np.asarray(s.pipeline_state.data.qpos), np.asarray(s.obs["privileged_state"])

    o_off, q_off, p_off = roll(off)
    o_on, q_on, p_on = roll(env_quiet)
    assert np.array_equal(o_off, o_on) and np.array_equal(q_off, q_on) and np.array_equal(p_off, p_on)


def test_noise_model_statistics(env_noisy):
    """Per-episode bias ~ N(0, 3 mm) fixed within an episode; per-step noise ~ N(0, 5 mm) xyz and N(0, 2 deg) yaw."""
    cfg = env_noisy.cfg
    keys = jax.random.split(jax.random.PRNGKey(0), 256)
    s = jax.jit(jax.vmap(env_noisy.reset))(keys)
    hs = s.pipeline_state
    bias = np.asarray(hs.pose_bias)
    assert abs(bias.std() - cfg.plate_pose_bias_pos) < 0.0007, bias.std()
    est = jax.jit(jax.vmap(env_noisy._plate_pose_estimate))
    tru = jax.jit(jax.vmap(env_noisy.plate_pose_true))
    errs, yaw_errs = [], []
    for t in range(6):                                    # same physical state, fresh noise per step count
        f = np.asarray(est(hs.replace(steps=hs.steps + t)))
        tp = np.asarray(tru(hs))
        nom = np.asarray(env_noisy.si.nominal_plate_qpos[:3])
        x = f[:, 0] * cfg.plate_pose_xy_scale + nom[0]
        errs.append(x - tp[:, 0] - bias[:, 0])
        dy = np.arctan2(f[:, 3], f[:, 4]) - tp[:, 3]
        yaw_errs.append((dy + np.pi) % (2 * np.pi) - np.pi)
    errs, yaw_errs = np.stack(errs), np.stack(yaw_errs)
    assert abs(errs.std() - cfg.plate_pose_noise_pos) < 0.0006, errs.std()
    assert abs(np.degrees(yaw_errs.std()) - 2.0) < 0.25, np.degrees(yaw_errs.std())
    assert np.abs(errs[0] - errs[1]).max() > 1e-4                       # fresh noise each step
    # the bias does not change within an episode
    s1 = jax.jit(jax.vmap(env_noisy.step))(s, jp.zeros((256, 14)))
    assert np.array_equal(np.asarray(s1.pipeline_state.pose_bias), bias)


def test_zero_prev_action_and_rand_mix():
    env = HeraMJXEnv(C, shaping=Shaping(w_still_v=0.1, w_still_w=0.1, w_still_d=0.1, w_arm_collision=10.0),
                     zero_prev_action_obs=True, rand_prob=0.5, plate_pose_obs=True)
    keys = jax.random.split(jax.random.PRNGKey(1), 64)
    s = jax.jit(jax.vmap(env.reset))(keys)
    flag = np.asarray(s.pipeline_state.rand_flag)
    assert 0.25 < flag.mean() < 0.75
    xy = np.asarray(s.pipeline_state.data.xpos[:, env.si.plate_body, :2])
    nom = np.asarray(env.si.nominal_plate_qpos[:2])
    dev = np.linalg.norm(xy - nom, axis=1)
    assert dev[flag == 0].max() < dev[flag == 1].max()           # randomized resets move the plate further
    assert np.allclose(np.asarray(s.obs["privileged_state"])[:, -1], flag)
    s1 = jax.jit(jax.vmap(env.step))(s, jp.full((64, 14), 0.5))
    st = np.asarray(s1.obs["state"])
    assert st.shape == (64, 75) and np.all(st[:, 44:58] == 0.0)
    assert np.allclose(np.asarray(s1.obs["privileged_state"])[:, 44:58], 0.5)   # critic still sees prev action
    for k in ("s_still", "s_collision", "hold_frac"):
        assert k in s1.metrics


def test_plane_cylinder_fix_no_plate_launch(env_quiet):
    """v0.4.2: mjx 4.1.0's plane_cylinder put a contact half a radius inside the table for a flat disk (float32
    round-off in its 'parallel' test) and launched the plate on ~1/3 of C_rand resets. With hera.mjx.compat's fix the
    plate stays on the table under zero actions."""
    from hera.mjx import compat
    assert compat.PLANE_CYLINDER_FIXED
    keys = jax.random.split(jax.random.PRNGKey(3), 64)
    s = jax.jit(jax.vmap(env_quiet.reset))(keys)
    pb = env_quiet.si.plate_body
    z0 = np.asarray(s.pipeline_state.data.xpos[:, pb, 2])
    step = jax.jit(jax.vmap(env_quiet.step))
    zmax = z0.copy()
    for _ in range(6):
        s = step(s, jp.zeros((64, 14)))
        zmax = np.maximum(zmax, np.asarray(s.pipeline_state.data.xpos[:, pb, 2]))
    assert (zmax - z0).max() < 0.002, (zmax - z0).max()
