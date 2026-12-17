"""Diagnose a CPU re-check failure of the MJX-trained BC actor (v0.4.1).

1. Teacher-forcing: drive the CPU env with the v0.2 scripted controller and, on every visited state, compare the BC
   actor's deterministic action tanh(mu) with the controller's action (per-dim MSE; arm dims vs gripper dims).
   Low MSE => the actor + normalizer load and the obs layout are right; the failure is closed-loop.
2. Closed loop: roll the BC actor (deterministic) and log, for the step that trips safety, which contact pair carried
   the force, plus the per-step max contact force / sponge force / actions over the first steps.

  python scripts/diag_bc_cpu.py --params params_bc.pkl --cond A --seed 0 --out /tmp/diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_bc_cpu import CONDS, load_actor  # noqa: E402


def _obs70(obs):
    return np.concatenate([obs["proprioception"], obs["contact"]]).astype(np.float32)


def teacher_forcing(cond, seed, mu, T=600):
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]))
    obs, info = env.reset(seed=seed)
    ctl = BimanualScriptedController(env)
    err, a_s, a_t = [], [], []
    for t in range(T):
        at = np.asarray(ctl.act(), dtype=np.float64)
        loc, _ = mu(_obs70(obs))
        as_ = np.tanh(np.asarray(loc, dtype=np.float64))
        err.append((as_ - np.clip(at, -1, 1)) ** 2); a_s.append(as_); a_t.append(at)
        obs, _, term, trunc, info = env.step(at)
        if term or trunc or ctl.finished:
            break
    e = np.array(err)
    arm = [i for i in range(14) if i not in (6, 13)]
    return dict(steps=len(e), mse_all=float(e.mean()), mse_arm=float(e[:, arm].mean()),
                mse_grip=float(e[:, [6, 13]].mean()), mse_first50=float(e[:50].mean()),
                teacher_success=bool(info["is_success"]), teacher_cov=float(info["coverage"]),
                teacher_violation=info["safety_violation"],
                first5_student=np.round(np.array(a_s[:5]), 3).tolist(),
                first5_teacher=np.round(np.array(a_t[:5]), 3).tolist())


def closed_loop(cond, seed, mu, T=600):
    import gymnasium as gym
    import hera  # noqa: F401
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]))
    u = env.unwrapped
    m = u.model
    obs, info = env.reset(seed=seed)
    trace = []
    f6 = np.zeros(6)
    for t in range(T):
        loc, _ = mu(_obs70(obs))
        a = np.tanh(np.asarray(loc, dtype=np.float64))
        obs, _, term, trunc, info = env.step(a)
        d = u.data
        top = []
        for i in range(d.ncon):
            c = d.contact[i]
            a1, a2 = u.safety.geom_arm[c.geom1], u.safety.geom_arm[c.geom2]
            if (a1 < 0 and a2 < 0) or (a1 >= 0 and a1 == a2):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"g{c.geom1}(body {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1])})"
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"g{c.geom2}(body {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2])})"
            top.append((float(abs(f6[0])), n1, n2))
        top.sort(reverse=True)
        ee = [d.site_xpos[s].round(4).tolist() for s in u.ids.ee_sites]
        trace.append(dict(t=t, a=np.round(a, 2).tolist(), fmax=top[0][0] if top else 0.0, top=top[:2], ee=ee,
                          sponge_fn=float(info["sponge_normal_force"]), cov=float(info["coverage"]),
                          viol=info["safety_violation"]))
        if term or trunc:
            break
    return dict(steps=len(trace), violation=u.violation, last=trace[-3:],
                fmax_series=[round(x["fmax"], 1) for x in trace],
                sponge_series=[round(x["sponge_fn"], 1) for x in trace],
                ee_right_z=[x["ee"][1][2] for x in trace], actions_first10=[x["a"] for x in trace[:10]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--cond", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu, _ = load_actor(a.params)
    r = dict(cond=a.cond, seed=a.seed, teacher_forcing=teacher_forcing(a.cond, a.seed, mu),
             closed_loop=closed_loop(a.cond, a.seed, mu))
    json.dump(r, open(a.out, "w"), indent=1)
    tf, cl = r["teacher_forcing"], r["closed_loop"]
    print(json.dumps({k: v for k, v in tf.items() if not k.startswith("first5")}))
    print("closed loop:", cl["steps"], cl["violation"], json.dumps(cl["last"][-1]))
    print("fmax:", cl["fmax_series"][-15:])
    print("sponge:", cl["sponge_series"][-15:])
    print("ee_right_z:", cl["ee_right_z"][::5])


if __name__ == "__main__":
    main()
