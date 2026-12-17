"""v0.4.1 diagnostic: CPU vs MJX actor obs AFTER steps (the reset-only layout check can't see dynamic dims).

From the identical reset state, both envs are driven with the same action sequence (the CPU scripted controller's
actions) for a few steps; per step, the 70-dim actor obs are compared dim by dim, and the BC actor's deterministic
action is computed on both obs.

  python scripts/diag_obs_dynamic_parity.py --params params_bc.pkl --cond C --seed 0 --steps 6 --out /tmp/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_bc_cpu import CONDS, load_actor  # noqa: E402

NAMES = ([f"q{i}" for i in range(12)] + [f"qd{i}" for i in range(12)] + ["gripL", "gripR"]
         + [f"ee{a}_{k}{j}" for a in "LR" for k in ("p", "x", "y") for j in range(3)]
         + [f"prevA{i}" for i in range(14)] + [f"cL{i}" for i in range(6)] + [f"cS{i}" for i in range(6)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--cond", default="C")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import gymnasium as gym
    import jax
    import jax.numpy as jp
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    from hera.mjx.env import HeraMJXEnv
    from hera.mjx.parity import cpu_reset_state

    mu, _ = load_actor(a.params)
    cpu_env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[a.cond]))
    cpu = cpu_env.unwrapped
    cpu_env.reset(seed=a.seed)              # wrapper bookkeeping; the next line re-resets with the same seed
    st = cpu_reset_state(cpu, a.seed)
    ctl = BimanualScriptedController(cpu_env)
    menv = HeraMJXEnv(str(ROOT / CONDS[a.cond]), shaping=None)
    s = jax.jit(menv.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                 st["mass"], st["fric"])
    step = jax.jit(menv.step)
    rows = []
    for t in range(a.steps):
        act = np.asarray(ctl.act(), dtype=np.float32)
        obs, *_ = cpu_env.step(act)
        s = step(s, jp.asarray(act))
        c = np.concatenate([obs["proprioception"], obs["contact"]])
        m = np.asarray(s.obs["state"])
        d = np.abs(c - m)
        top = np.argsort(-d)[:8]
        ac = np.tanh(np.asarray(mu(c.astype(np.float32))[0]))
        am = np.tanh(np.asarray(mu(m.astype(np.float32))[0]))
        rows.append(dict(t=t, max_abs_diff=float(d.max()),
                         top_dims=[(NAMES[i], round(float(c[i]), 4), round(float(m[i]), 4)) for i in top],
                         student_on_cpu=np.round(ac, 3).tolist(), student_on_mjx=np.round(am, 3).tolist(),
                         teacher=np.round(act, 3).tolist()))
        print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
