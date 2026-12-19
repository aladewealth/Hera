"""v0.4.3: MJX contact calibration towards the CPU env (hera.mjx.calib).

Run this module on its own (MJX JIT on CPU, ~4 min on a 2-core box).

* the default (calib=None) MJX model is the v0.4.2 model: same solver options and contact pairs;
* CPU_MATCH's sponge-plate parameters equal what CPU MuJoCo actually uses for the sponge-plate contact (read from a
  live CPU contact during the scripted wipe);
* dynamic parity: the CPU scripted teacher's actions replayed open loop for 280 steps on condition C from the same
  reset; sponge normal force, coverage and plate drift trajectories and the sign of the sponge-force obs must stay
  within hera.mjx.calib.DYN_TOL. The v0.4.2 default model is shown to fail the same gate.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")

import mujoco  # noqa: E402

from hera.mjx.calib import CPU_MATCH, DEFAULT, cpu_mix_sponge, dyn_gap, dyn_verdict  # noqa: E402

C = "configs/condition_C.json"
STEPS = 280


def _pairs(m):
    return {m.pair(i).name: (m.pair_solref[i].copy(), m.pair_solimp[i].copy(), m.pair_friction[i].copy(),
                             int(m.pair_dim[i])) for i in range(m.npair)}


def test_default_is_v042_model():
    from hera.config import HERAConfig
    from hera.mjx.model import build_mjx_model
    cfg = HERAConfig.from_any(C)
    m0, _, _ = build_mjx_model(cfg)
    m1, _, _ = build_mjx_model(cfg, calib=DEFAULT)
    assert m0.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and m0.opt.iterations == 8
    p0, p1 = _pairs(m0), _pairs(m1)
    assert p0.keys() == p1.keys() and "sponge_cap0_table" in p0
    for k in p0:
        for a, b in zip(p0[k], p1[k]):
            assert np.array_equal(a, b), k
    sp = p0["sponge_cap0_plate"]               # v0.4.2: the sponge geom's own values
    assert np.allclose(sp[0], cfg.sponge_solref) and np.allclose(sp[1][:3], cfg.sponge_solimp)
    assert np.isclose(sp[2][0], cfg.sponge_friction)


def test_cpu_match_uses_cpu_sponge_contact_params():
    """Read the sponge-plate contact parameters off a live CPU contact; CPU_MATCH's MJX pairs must equal them."""
    import gymnasium as gym
    import hera
    from hera.controllers.stabilizer import BimanualScriptedController
    from hera.mjx.model import build_mjx_model
    env = gym.make(hera.ENV_ID, config=C)
    u = env.unwrapped
    env.reset(seed=0)
    ctl = BimanualScriptedController(env)
    got = None
    for _ in range(200):
        env.step(ctl.act())
        for i in range(u.data.ncon):
            c = u.data.contact[i]
            if u._sponge_plate(c.geom1, c.geom2):
                got = (c.solref.copy(), c.solimp.copy(), c.friction.copy(),
                       u.model.geom(c.geom1).name)
                break
        if got:
            break
    assert got is not None, "the scripted wipe never touched the plate"
    solref, solimp, fr = cpu_mix_sponge(u.cfg)
    assert np.allclose(got[0], solref) and np.allclose(got[1], solimp) and np.allclose(got[2][:3], fr[:3])
    assert got[3] == "plate_disk"            # CPU orders (plate, sponge): the reason for sponge_force_sign = -1
    m, _, _ = build_mjx_model(u.cfg, calib=CPU_MATCH)
    p = _pairs(m)
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert "sponge_cap0_table" not in p      # the CPU sponge never touches the table (collision bits 2/2 vs 4/1)
    for k in ("sponge_cap0_plate", "sponge_cap1_plate"):
        assert np.allclose(p[k][0], solref) and np.allclose(p[k][1], solimp) and np.allclose(p[k][2], fr)


@pytest.fixture(scope="module")
def teacher_C0():
    from scripts.mjx_calib_diag import record_cpu_actions
    A, rows, st, _ = record_cpu_actions("C", 0, STEPS)
    return A, rows, st


def test_dynamic_parity_cpu_match(teacher_C0):
    from scripts.mjx_calib_diag import run_mjx
    A, cpu_rows, st = teacher_C0
    rows, end = run_mjx("C", st, "cpu_match", actions=A)
    assert len(rows) >= STEPS - 1, end
    g = dyn_gap(cpu_rows, rows)
    v = dyn_verdict(g)
    print("cpu_match", g, v)
    assert v["all_ok"], (g, v)
    # the wipe really happened in both sims
    assert cpu_rows[-1]["cov"] > 0.8 and rows[-1]["cov"] > 0.8


def test_dynamic_parity_default_fails(teacher_C0):
    """The v0.4.2 MJX model fails the same gate (documents the gap this calibration closes)."""
    from scripts.mjx_calib_diag import run_mjx
    A, cpu_rows, st = teacher_C0
    rows, end = run_mjx("C", st, None, actions=A)
    g = dyn_gap(cpu_rows, rows)
    v = dyn_verdict(g)
    print("default", g, v)
    assert not v["all_ok"]
    assert not v["fz_sign_agree"]           # the sponge-force obs sign bug
