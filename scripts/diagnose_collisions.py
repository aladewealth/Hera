"""Diagnose safety terminations: log which geom pairs touch across arms (or exceed the force limit) when an
episode ends on a violation. Used for the v0.2 collision investigation.

  python scripts/diagnose_collisions.py --curriculum plate_free --episodes 3 [--controller v01|v02]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hera  # noqa: E402


def geom_label(m, g):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    return name or f"{body}#{g}"


def cross_arm_pairs(env):
    u = env.unwrapped
    m, d, arm = u.model, u.data, u.safety.geom_arm
    out = []
    f = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        a1, a2 = arm[c.geom1], arm[c.geom2]
        mujoco.mj_contactForce(m, d, i, f)
        if (a1 >= 0 and a2 >= 0 and a1 != a2) or abs(f[0]) > u.cfg.force_limit:
            out.append((geom_label(m, c.geom1), geom_label(m, c.geom2), round(float(abs(f[0])), 1),
                        [round(float(x), 3) for x in c.pos]))
    return out


def make_controller(name, env):
    if name == "v01":
        from hera.controllers.scripted import ScriptedWiper
        return ScriptedWiper(env, track_plate=True)
    from hera.controllers.stabilizer import BimanualScriptedController
    return BimanualScriptedController(env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--curriculum", default="plate_free")
    p.add_argument("--condition", default=None)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--controller", default="v01", choices=["v01", "v02"])
    a = p.parse_args()
    kw = dict(observation_mode="state", terminate_on_success=False)
    if a.condition:
        kw["condition"] = a.condition
    else:
        kw["curriculum"] = a.curriculum
    env = gym.make(hera.ENV_ID, **kw)
    tally = Counter()
    for ep in range(a.episodes):
        env.reset(seed=ep)
        ctl = make_controller(a.controller, env)
        for t in range(env.unwrapped.cfg.max_episode_steps):
            _, _, term, trunc, info = env.step(ctl.act())
            if term or trunc or getattr(ctl, "finished", False):
                break
        u = env.unwrapped
        ee = [u.data.site_xpos[s].round(3).tolist() for s in u.ids.ee_sites]
        pairs = cross_arm_pairs(env) if info["safety_violation"] else []
        for g1, g2, *_ in pairs:
            tally[tuple(sorted((g1, g2)))] += 1
        print(json.dumps(dict(seed=ep, step=t + 1, violation=info["safety_violation"],
                              coverage=round(info["coverage"], 3), ee_left=ee[0], ee_right=ee[1],
                              plate_xy=u.data.xpos[u.ids.plate_body][:2].round(3).tolist(), pairs=pairs)))
    print("pair tally:", dict(tally))


if __name__ == "__main__":
    main()
