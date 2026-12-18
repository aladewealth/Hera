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
