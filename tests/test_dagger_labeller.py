"""v0.4.1 phase 1: the state-synchronised DAgger labeller must still be a v0.2-level controller when it drives alone,
and must leave "approach" once a student has grasped (the plain v0.2 teacher does not)."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import hera  # noqa: F401
from hera.controllers.dagger_labeller import DAggerLabeller
from hera.controllers.stabilizer import BimanualScriptedController

ROOT = Path(__file__).resolve().parents[1]
CONDS = {"C": "configs/condition_C.json", "C_rand": "configs/condition_C_randomized.json"}


def _run(cond, seed, cls):
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]))
    env.reset(seed=seed)
    ctl = cls(env)
    while True:
        _, _, term, trunc, info = env.step(ctl.act())
        if term or trunc:
            break
    u = env.unwrapped
    return info, u.violation, ctl.summary()


@pytest.mark.parametrize("cond,seed", [("C", 0), ("C", 1), ("C_rand", 0), ("C_rand", 1)])
def test_labeller_alone_matches_v02(cond, seed):
    info, viol, summ = _run(cond, seed, DAggerLabeller)
    assert not viol
    assert info["is_success"], summ
    assert info["coverage"] >= 0.9


def test_labeller_syncs_to_student_grasp():
    """Drive with the v0.2 teacher, label with a labeller that never acted: it must reach hold, then done."""
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS["C"]))
    env.reset(seed=2)
    drv = BimanualScriptedController(env)
    lab = DAggerLabeller(env)
    phases = set()
    while True:
        a = drv.act()
        lab.act()
        phases.add(lab.left_phase)
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    assert "hold" in phases and lab.right_phase in ("final", "done"), lab.summary()


@pytest.mark.parametrize("sync_release", [False, True])
def test_labeller_alone_with_sync_release(sync_release):
    """The v0.4.2 end-of-episode re-sync must not change the labeller's own (driving) behaviour."""
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS["C_rand"]))
    env.reset(seed=3)
    ctl = DAggerLabeller(env, sync_release=sync_release)
    while True:
        _, _, term, trunc, info = env.step(ctl.act())
        if term or trunc:
            break
    assert info["is_success"] and not env.unwrapped.violation, ctl.summary()


def test_sync_release_follows_student_release():
    """Teacher drives until the wipe is done, then a 'student' takes over: lifts the sponge straight up past the
    teacher's lift height and opens the left gripper. With sync_release the labeller must leave hold and label
    'open' (as the demos do); without it, it keeps labelling 'closed' (the v0.4.2 round-1 bug)."""
    out = {}
    for sync in (False, True):
        env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS["C"]))
        env.reset(seed=4)
        lab = DAggerLabeller(env, sync_release=sync)
        while lab.right_phase in ("wait", "raster"):
            env.step(lab.act())
        grip_labels = []
        for _ in range(120):
            lbl = lab.act()
            grip_labels.append(lbl[6])
            a = np.zeros(14); a[9] = 1.0; a[6] = 1.0; a[13] = -1.0     # right tool up fast, left gripper open
            env.step(a)
        out[sync] = (np.array(grip_labels), lab.summary())
    assert np.mean(out[False][0][-40:] < 0) > 0.9, out[False][1]
    assert np.all(out[True][0][-40:] > 0), out[True][1]
    assert out[True][1]["left_phase"] in ("release", "lift", "park", "done"), out[True][1]
