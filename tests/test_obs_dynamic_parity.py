"""v0.4.1: CPU vs MJX dynamic actor-obs parity under identical action sequences (gripper dims included).

The v0.3 parity drove both backends with the scripted controller, which never reads the gripper obs, and missed that
the CPU fingers interpenetrated when closed. Here both backends get the SAME actions from the SAME reset state and the
full 70-dim actor obs is compared after every step. Contact dims are reported, not gated (MJX keeps only explicit
primitive pairs by design). The old CPU model (finger self contact on) must fail the gripper check.

Run this module on its own (MJX JIT; a combined pytest run can run out of memory). ~3-4 min on CPU.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")

from hera.mjx.dynparity import GROUPS, check, run_dynamic  # noqa: E402
from hera.mjx.env import HeraMJXEnv  # noqa: E402

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
FREE_SPACE_GRIP_TOL = 0.01      # first 10 steps: no grasp contact yet, the finger obs must agree almost exactly


@pytest.fixture(scope="module")
def env_c():
    return HeraMJXEnv(CONDS["C"], shaping=None)


def _assert_ok(r):
    v = check(r)
    assert all(v.values()), (v, r["per_group_max"], r["top_dims"], r["ended"])
    g = r["diffs"][:10, GROUPS["grip"]]
    assert g.max() < FREE_SPACE_GRIP_TOL, g.max()


def test_cpu_closed_fingers_do_not_interpenetrate():
    import gymnasium as gym
    import mujoco
    import hera
    e = gym.make(hera.ENV_ID, config=CONDS["C"]).unwrapped
    e.reset(seed=0)
    m, d = e.model, e.data
    fingers = {b for pair in e.ids.finger_bodies for b in pair}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        assert not (b1 in fingers and b2 in fingers), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1)
    # commanded closed: both grippers stay at the closed reading (q = 2 mm -> -0.902), as in MJX
    u = np.zeros(14, np.float32); u[6] = u[13] = -1.0
    for _ in range(5):
        obs, *_ = e.step(u)
    assert np.allclose(obs["proprioception"][24:26], 2 * 0.002 / 0.041 - 1, atol=0.01), obs["proprioception"][24:26]


def test_dynamic_parity_C_teacher(env_c):
    _assert_ok(run_dynamic(CONDS["C"], 0, 150, "teacher", env=env_c))


def test_dynamic_parity_C_random_gripper_cycles(env_c):
    _assert_ok(run_dynamic(CONDS["C"], 0, 100, "random", env=env_c))


def test_old_cpu_model_fails_gripper_parity(env_c):
    r = run_dynamic(CONDS["C"], 0, 12, "teacher", env=env_c, cpu_overrides=dict(exclude_finger_self_contact=False))
    assert r["per_group_max"]["grip"] > 0.2, r["per_group_max"]
    assert not check(r)["grip"]


@pytest.mark.parametrize("cond", ["A", "C_rand"])
def test_dynamic_parity_teacher_other_conditions(cond):
    _assert_ok(run_dynamic(CONDS[cond], 0, 120, "teacher"))
