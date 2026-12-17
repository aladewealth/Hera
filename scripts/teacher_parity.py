"""v0.4: JAX teacher (hera/mjx/teacher.py) vs the v0.2 numpy controller, both driving the same MJX env.

Same reset state (the CPU env's reset for the seed), closed loop. Reports per-step action agreement until the first
divergence and the episode outcome of each. The port is a re-implementation in float32, so threshold tests (arrival,
grasp) can flip a step apart and trajectories then drift; the outcome is what has to agree.
  python scripts/teacher_parity.py --conds A,C --seed 0 --steps 600 --out results/v0.4_teacher_parity.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from hera.mjx.env import HeraMJXEnv  # noqa: E402
from hera.mjx.parity import MJXShim, cpu_reset_state  # noqa: E402
from hera.mjx.teacher import JaxTeacher  # noqa: E402

CONFIGS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
           "C_rand": "configs/condition_C_randomized.json"}


def run(cond, seed, T):
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    cfg = CONFIGS[cond]
    cpu = gym.make(hera.ENV_ID, config=cfg).unwrapped
    env = HeraMJXEnv(cfg, shaping=None, episode_length=T)
    st = cpu_reset_state(cpu, seed)
    s0 = jax.jit(env.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                 st["mass"], st["fric"])
    t0 = time.time()
    shim = MJXShim(env, cpu)
    shim.set_state(s0.pipeline_state)
    ctl = BimanualScriptedController(shim)
    a_np, cov_np = [], []
    for t in range(T):
        a = ctl.act()
        a_np.append(a)
        out = shim.step(a)
        cov_np.append(float(out["coverage"]))
        if bool(out["terminated"]):
            break
    np_out = dict(steps=len(a_np), coverage=cov_np[-1], success=bool(out["success"]),
                  violation=HeraMJXEnv.VIOLATIONS[int(out["vcode"])] if bool(out["violation"]) else "",
                  left_phase=ctl.left_phase, right_phase=ctl.right_phase, grasp=ctl.grasp_established,
                  wall_s=round(time.time() - t0, 1))
    t0 = time.time()
    teacher = JaxTeacher(env)

    @jax.jit
    def roll(hs):
        def f(c, _):
            hs, ts, dead = c
            a, ts2 = teacher.act(hs, ts)
            hs2, o = env.step_hs(hs, a)
            dead2 = dead | o["terminated"]
            hs2 = jax.tree.map(lambda x, y: jp.where(dead, y, x), hs2, hs)
            return (hs2, ts2, dead2), (a, o["coverage"], o["success"], o["vcode"] * o["violation"], ~dead)
        (hsT, tsT, _), out = jax.lax.scan(f, (hs, teacher.init(), jp.zeros((), bool)), (), length=T)
        return out, tsT

    (a_j, cov_j, succ_j, vc_j, live_j), tsT = roll(s0.pipeline_state)
    a_j, live_j = np.asarray(a_j), np.asarray(live_j)
    nj = int(live_j.sum())
    vc = int(np.asarray(vc_j)[nj - 1])
    jx_out = dict(steps=nj, coverage=float(np.asarray(cov_j)[nj - 1]), success=bool(np.asarray(succ_j)[nj - 1]),
                  violation=HeraMJXEnv.VIOLATIONS[vc] if vc else "", left_phase=int(tsT.left),
                  right_phase=int(tsT.right), grasp=bool(tsT.grasp_established), wall_s=round(time.time() - t0, 1))
    n = min(len(a_np), nj)
    diff = np.abs(np.asarray(a_np[:n]) - a_j[:n]).max(axis=1)
    first_div = int(np.argmax(diff > 1e-3)) if np.any(diff > 1e-3) else None
    return dict(condition=cond, seed=seed, numpy_controller=np_out, jax_teacher=jx_out,
                actions_identical_until_step=first_div if first_div is not None else n,
                max_action_diff_first_50=float(diff[:50].max()),
                coverage_diff_points=100 * abs(np_out["coverage"] - jx_out["coverage"]),
                outcome_agree=np_out["success"] == jx_out["success"])


def cross_grip_on_pinned(seed, T):
    """Condition-C behaviour (grip the lip, hold, push back against drift) executed on condition A's pinned plate:
    what a free-plate policy does when it is scored on A (the v0.3 final-eval A row)."""
    env = HeraMJXEnv(CONFIGS["A"], shaping=None, episode_length=T)
    teacher = JaxTeacher(env)
    teacher.grip_role = True

    @jax.jit
    def roll(key):
        s = env.reset(key)
        hs = s.pipeline_state
        ts = teacher.init()

        def f(c, _):
            hs, ts, dead = c
            a, ts2 = teacher.act(hs, ts)
            hs2, o = env.step_hs(hs, a)
            dead2 = dead | o["terminated"]
            hs2 = jax.tree.map(lambda x, y: jp.where(dead, y, x), hs2, hs)
            return (hs2, ts2, dead2), (o["coverage"], o["success"], o["vcode"] * o["violation"], ~dead,
                                       o["feats"]["fmax"])
        (_, tsT, _), out = jax.lax.scan(f, (hs, ts, jp.zeros((), bool)), (), length=T)
        return out, tsT

    res = []
    for sd in range(seed, seed + 3):
        (cov, succ, vc, live, fmax), tsT = roll(jax.random.PRNGKey(10_000 + sd))
        n = int(np.asarray(live).sum())
        v = int(np.asarray(vc)[n - 1])
        res.append(dict(seed=sd, steps=n, coverage=float(np.asarray(cov)[n - 1]), success=bool(np.asarray(succ)[n - 1]),
                        violation=HeraMJXEnv.VIOLATIONS[v] if v else "", max_robot_force_N=float(np.max(fmax[:n])),
                        left_phase=int(tsT.left), grasp=bool(tsT.grasp_established)))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conds", default="A,C")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--out", default=None)
    p.add_argument("--cross", action="store_true", help="also run C (grip) behaviour on A's pinned plate")
    a = p.parse_args()
    res = []
    for c in a.conds.split(","):
        r = run(c, a.seed, a.steps)
        print(json.dumps(r, indent=1), flush=True)
        res.append(r)
        jax.clear_caches()
    out = dict(parity=res)
    if a.cross:
        out["grip_behaviour_on_pinned_plate_A"] = cross_grip_on_pinned(a.seed, a.steps)
        print(json.dumps(out["grip_behaviour_on_pinned_plate_A"], indent=1), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
