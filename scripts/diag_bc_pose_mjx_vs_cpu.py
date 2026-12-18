"""v0.4.2 diag: bc_pose closed loop on CPU vs MJX from the identical reset state (det actions, pose noise OFF in both,
so the only differences are the physics). Per-step coverage, sponge contact / force, grasp and plate drift.

  python scripts/diag_bc_pose_mjx_vs_cpu.py --cond A --seed 0 --steps 600 --out results/v0.4.2_ppo_pose/diag_A0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
NOISE_OFF = dict(plate_pose_obs=True, plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0, plate_pose_bias_pos=0.0)


def main():
    import gymnasium as gym
    import jax
    import jax.numpy as jp
    import hera
    from hera.actor_obs import actor_state
    from hera.mjx.env import HeraMJXEnv
    from hera.mjx.parity import cpu_reset_state
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_bc_cpu import load_actor
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="results/v0.4.2_plate_pose/params_bc_pose.pkl")
    ap.add_argument("--cond", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu, _ = load_actor(a.params)
    cfgp = CONDS[a.cond]
    cpu_env = gym.make(hera.ENV_ID, config=cfgp, **NOISE_OFF)
    cpu = cpu_env.unwrapped
    cpu_env.reset(seed=a.seed)                        # wrapper bookkeeping; cpu_reset_state re-resets, same seed
    st = cpu_reset_state(cpu, a.seed)
    obs_c = st["obs"]
    env = HeraMJXEnv(cfgp, shaping=None, zero_prev_action_obs=True, **NOISE_OFF)
    s = jax.jit(env.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                st["mass"], st["fric"])
    step = jax.jit(env.step_hs)
    hs = s.pipeline_state
    obs_m = np.asarray(s.obs["state"])
    rows = []
    done_c = done_m = False
    for t in range(a.steps):
        xc = actor_state(obs_c).copy(); xc[44:58] = 0.0
        ac = np.tanh(np.asarray(mu(jp.asarray(xc))[0]))
        am = np.tanh(np.asarray(mu(jp.asarray(obs_m))[0]))
        r = dict(t=t, obs_diff=float(np.abs(xc - obs_m).max()), act_diff=float(np.abs(ac - am).max()))
        if not done_c:
            obs_c, _, term, trunc, info = cpu_env.step(ac.astype(np.float32))
            r.update(cpu_cov=float(info["coverage"]), cpu_viol=info.get("safety_violation", ""),
                     cpu_sponge_fn=float(obs_c["contact"][7]),
                     cpu_drift_mm=float(np.linalg.norm(cpu.plate_pose_true()[:2] - st["plate_qpos"][:2]) * 1000))
            done_c = bool(term)
        if not done_m:
            hs, out = step(hs, jp.asarray(am))
            obs_m = np.asarray(out["obs"]["state"])
            pm = np.asarray(env.plate_pose_true(hs))
            r.update(mjx_cov=float(out["coverage"]), mjx_viol=int(out["vcode"]) if bool(out["violation"]) else 0,
                     mjx_sponge_fn=float(obs_m[65]), mjx_grasped=bool(out["feats"]["grasped"]),
                     mjx_drift_mm=float(np.linalg.norm(pm[:2] - st["plate_qpos"][:2]) * 1000))
            done_m = bool(out["terminated"])
        rows.append(r)
        if t % 50 == 0:
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        if done_c and done_m:
            break
    json.dump(dict(cond=a.cond, seed=a.seed, rows=rows), open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
