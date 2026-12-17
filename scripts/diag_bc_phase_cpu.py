"""HERA v0.4.1 step 4 diagnostic: per-step trace of a BC policy vs the scripted teacher in the CPU env.

For one condition/seed, logs every 25 steps: plate displacement (mm), plate deviation (normalised, >= 1 fails),
coverage, grasped flag, left-gripper command, sponge contact. Used to tell WHEN the plate drifts (grasp vs wipe)
and whether the student ever issues the release.

  python scripts/diag_bc_phase_cpu.py --params params_bc.pkl --cond C --seed 0 [--no-prev-action]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_bc_cpu import CONDS, load_actor  # noqa: E402


def trace(cond, seed, policy):
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]))
    u = env.unwrapped
    obs, info = env.reset(seed=seed)
    ctl = BimanualScriptedController(env) if policy is None else None
    rows = []
    for t in range(u.cfg.max_episode_steps):
        s = np.concatenate([obs["proprioception"], obs["contact"]]).astype(np.float32)
        a = ctl.act() if ctl else policy(s)
        obs, r, term, trunc, info = env.step(a)
        if t % 25 == 24 or term or trunc:
            dp, dy = u.plate_displacement()
            rows.append(dict(t=t + 1, drift_mm=round(1000 * float(dp), 1), yaw_deg=round(float(np.degrees(dy)), 1),
                             max_dev=round(float(u.max_deviation), 2), cov=round(float(info["coverage"]), 2),
                             grasped=bool(info["grasped"]), lgrip_cmd=round(float(a[6]), 2),
                             sponge=bool(obs["contact"][6] > 0)))
        if term or trunc:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params")
    ap.add_argument("--cond", default="C")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prev-action", action="store_true")
    a = ap.parse_args()
    pol = None
    if a.params:
        mu, _ = load_actor(a.params)

        def pol(s):
            if a.no_prev_action:
                s = s.copy(); s[44:58] = 0.0
            return np.tanh(np.asarray(mu(s)[0], dtype=np.float64))
    for r in trace(a.cond, a.seed, pol):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
