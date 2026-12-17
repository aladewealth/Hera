"""CPU MuJoCo vs MJX *dynamic* actor-obs parity (v0.4.1).

The v0.3 parity (hera.mjx.parity) runs the scripted controller closed loop in each backend and compares outcomes.
The scripted controller never reads the gripper finger obs, so it could not see that the CPU fingers interpenetrated
when closed (v0.4.1 finding). This module drives both backends OPEN LOOP with the *same* action sequence from the
*same* reset state and compares the full 70-dim actor input after every step, dim by dim:

  * ``teacher``: the CPU scripted controller's actions (computed on the CPU env) are applied to both backends;
  * ``random``:  smooth random arm deltas plus a gripper square wave that opens and closes both grippers.

Contacts differ by design (MJX keeps only explicit primitive pairs and counts fixed-size contact slots), so the 12
contact dims and the post-contact arm state get looser tolerances than the free-space proprioception. The gripper
finger dims (24, 25) get a tight one: they are what the BC actor saw off-distribution on CPU.
"""
from __future__ import annotations

import numpy as np

NAMES = ([f"q{i}" for i in range(12)] + [f"qd{i}" for i in range(12)] + ["gripL", "gripR"]
         + [f"ee{a}_{k}{j}" for a in "LR" for k in ("p", "x", "y") for j in range(3)]
         + [f"prevA{i}" for i in range(14)] + [f"cL{i}" for i in range(6)] + [f"cS{i}" for i in range(6)])
GROUPS = {"q": slice(0, 12), "qd": slice(12, 24), "grip": slice(24, 26), "ee": slice(26, 44),
          "prevA": slice(44, 58), "contact": slice(58, 70)}
# per-group max-abs tolerance on the normalised actor obs (all dims lie in [-1, 1])
TOL = {"q": 0.08, "qd": 0.35, "grip": 0.10, "ee": 0.08, "prevA": 1e-5, "contact": None}


def random_actions(seed: int, steps: int, arm_scale: float = 0.35, grip_period: int = 12):
    """Smooth random arm deltas (AR(1), clipped) and a gripper square wave (open/close every grip_period steps,
    the two arms out of phase), plus small noise on the gripper command."""
    rng = np.random.default_rng(seed)
    a = np.zeros((steps, 14), np.float32)
    x = np.zeros(12)
    for t in range(steps):
        x = 0.8 * x + 0.2 * rng.normal(0, 1, 12)
        arm = np.clip(arm_scale * x / 0.45, -arm_scale, arm_scale)
        a[t, 0:6], a[t, 7:13] = arm[:6], arm[6:]
        ph = (t // grip_period) % 2
        a[t, 6] = np.clip((1.0 if ph else -1.0) + rng.normal(0, 0.1), -1, 1)
        a[t, 13] = np.clip((-1.0 if ph else 1.0) + rng.normal(0, 0.1), -1, 1)
    return a


def run_dynamic(config: str, seed: int, steps: int, mode: str = "teacher", env=None, cpu_overrides=None):
    """cpu_overrides: HERA config overrides for the CPU env only (e.g. exclude_finger_self_contact=False to
    reproduce the <= v0.4 CPU model). Returns dict with per-step obs diffs (steps x 70), per-dim max, per-group max, and the trajectories."""
    import gymnasium as gym
    import jax
    import jax.numpy as jp
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    from hera.mjx.env import HeraMJXEnv
    from hera.mjx.parity import cpu_reset_state

    cpu_env = gym.make(hera.ENV_ID, config=config, **(cpu_overrides or {}))
    cpu = cpu_env.unwrapped
    cpu_env.reset(seed=seed)                          # wrapper bookkeeping; cpu_reset_state re-resets, same seed
    st = cpu_reset_state(cpu, seed)
    env = env or HeraMJXEnv(config, shaping=None)
    s = jax.jit(env.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                st["mass"], st["fric"])
    step = jax.jit(env.step)
    ctl = BimanualScriptedController(cpu_env) if mode == "teacher" else None
    acts = random_actions(seed, steps) if mode == "random" else None
    cpu_obs, mjx_obs, A = [], [], []
    end = ""
    for t in range(steps):
        act = np.asarray(ctl.act() if ctl is not None else acts[t], dtype=np.float32)
        obs, _, term, trunc, info = cpu_env.step(act)
        s = step(s, jp.asarray(act))
        cpu_obs.append(np.concatenate([obs["proprioception"], obs["contact"]]))
        mjx_obs.append(np.asarray(s.obs["state"]))
        A.append(act)
        if term or float(s.done) > 0:
            end = f"t={t} cpu_term={bool(term)} ({info.get('safety_violation', '')}) mjx_done={float(s.done) > 0}"
            break
    c, m = np.asarray(cpu_obs), np.asarray(mjx_obs)
    d = np.abs(c - m)
    per_dim = d.max(0)
    per_group = {g: float(per_dim[sl].max()) for g, sl in GROUPS.items()}
    top = np.argsort(-per_dim)[:8]
    return dict(config=config, seed=seed, mode=mode, steps=len(A), ended=end, diffs=d, cpu=c, mjx=m,
                actions=np.asarray(A), per_dim_max=per_dim, per_group_max=per_group,
                top_dims=[(NAMES[i], round(float(per_dim[i]), 4)) for i in top])


def check(r, tol=TOL):
    """Per-group verdict against the tolerances (contact dims reported, not gated)."""
    return {g: (r["per_group_max"][g] <= t) for g, t in tol.items() if t is not None}
