"""v0.4.3: bc_pose deterministic in MJX on the CPU eval's own reset states (seeds matched to eval_bc_cpu.py).

For each cell and seed the CPU env is reset (same config, same seed) and its exact reset state (plate pose, jittered
arm joints, dirt, plate mass / table friction) is loaded into the MJX env; all seeds of a cell run as one vmapped
batch for the full episode (600 steps), actions tanh(mu) with prev-action zeroed, plate-pose noise ON (the cfg's
defaults; the MJX noise stream is PRNGKey(seed), the same distribution as CPU but not the same samples).
Success is the v0.2 metric read at the termination step or the last step.

  python scripts/eval_bc_mjx_matched.py --cells A,C,C_rand --seeds 0-19 --calib cpu_match --out res.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


NOISE_OFF = dict(plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0, plate_pose_bias_pos=0.0)


def run_cell_cpu(cell, seeds, params, noise_off):
    """The same episodes on the CPU env (det, prev-action zeroed), for noise-off matched comparisons."""
    import gymnasium as gym
    import jax.numpy as jp
    import hera
    from eval_bc_cpu import load_actor
    from hera.actor_obs import actor_state
    mu, _ = load_actor(params)
    env = gym.make(hera.ENV_ID, config=CONDS[cell], plate_pose_obs=True, **(NOISE_OFF if noise_off else {}))
    u = env.unwrapped
    per, t0 = [], time.time()
    for s in seeds:
        obs, _ = env.reset(seed=s)
        for t in range(u.cfg.max_episode_steps):
            x = actor_state(obs).copy(); x[44:58] = 0.0
            obs, _, term, trunc, info = env.step(np.tanh(np.asarray(mu(jp.asarray(x))[0])).astype(np.float32))
            if term or trunc:
                break
        per.append(dict(seed=s, success=bool(info["is_success"]), coverage=float(info["coverage"]),
                        violation=info.get("safety_violation", "") or "",
                        max_drift_mm=float(1000 * info["max_plate_disp_pos"]), steps=t + 1))
    print(cell, "cpu", sum(p["success"] for p in per), "/", len(per), f"{time.time() - t0:.0f}s", flush=True)
    return per


def run_cell(cell, seeds, calib, params, chunk, noise_off=False):
    import gymnasium as gym
    import jax
    import jax.numpy as jp
    import hera
    from eval_bc_cpu import load_actor
    from hera.mjx.env import HeraMJXEnv
    from hera.mjx.parity import cpu_reset_state
    mu, _ = load_actor(params)
    nz = NOISE_OFF if noise_off else {}
    cpu_env = gym.make(hera.ENV_ID, config=CONDS[cell], plate_pose_obs=True, **nz)
    u = cpu_env.unwrapped
    sts = []
    for s in seeds:
        cpu_env.reset(seed=s)
        sts.append(cpu_reset_state(u, s))
    env = HeraMJXEnv(CONDS[cell], shaping=None, zero_prev_action_obs=True, calib=calib, plate_pose_obs=True, **nz)
    T = env.episode_length

    def reset1(pq, aq, c, mass, fric, key):
        return env.reset_from(pq, aq, c, mass, fric, pose_key=key)

    def policy(obs):
        return jp.tanh(jax.vmap(lambda o: mu(o)[0])(obs))

    @jax.jit
    def rollout(pq, aq, c, mass, fric, keys):
        s = jax.vmap(reset1)(pq, aq, c, mass, fric, keys)
        n = pq.shape[0]
        init = (s.pipeline_state, s.obs["state"], jp.zeros(n, bool), jp.zeros(n, bool), jp.zeros(n),
                jp.zeros(n, jp.int32), jp.zeros(n), jp.zeros(n, jp.int32), jp.zeros(n), jp.zeros(n))

        def body(carry, _):
            hs, obs, done, succ, cov, vc, drift, tend, grasp, scont = carry
            a = policy(obs)
            hs2, out = jax.vmap(env.step_hs)(hs, a)
            last = out["terminated"] | (hs2.steps >= T)
            newly = last & ~done
            succ = jp.where(newly, out["success"], succ)
            cov = jp.where(newly, out["coverage"], cov)
            vc = jp.where(newly, jp.where(out["violation"], out["vcode"], 0), vc)
            drift = jp.where(newly, hs2.max_disp_pos * 1000, drift)
            tend = jp.where(newly, hs2.steps, tend)
            grasp = grasp + jp.where(done, 0.0, out["feats"]["grasped"].astype(float))
            scont = scont + jp.where(done, 0.0, out["feats"]["sponge_contact"].astype(float))
            return (hs2, out["obs"]["state"], done | last, succ, cov, vc, drift, tend, grasp, scont), None

        carry, _ = jax.lax.scan(body, init, None, length=T)
        return carry[3:]

    per = []
    t0 = time.time()
    for i in range(0, len(seeds), chunk):
        idx = list(range(i, min(i + chunk, len(seeds))))
        st = [sts[j] for j in idx]
        args = (jp.asarray(np.stack([x["plate_qpos"] for x in st])), jp.asarray(np.stack([x["arm_q"] for x in st])),
                jp.asarray(np.stack([x["c"] for x in st])), jp.asarray([x["mass"] for x in st]),
                jp.asarray([x["fric"] for x in st]), jp.stack([jax.random.PRNGKey(seeds[j]) for j in idx]))
        succ, cov, vc, drift, tend, grasp, scont = [np.asarray(x) for x in rollout(*args)]
        for k, j in enumerate(idx):
            per.append(dict(seed=seeds[j], success=bool(succ[k]), coverage=float(cov[k]),
                            violation=HeraMJXEnv.VIOLATIONS[int(vc[k])], max_drift_mm=float(drift[k]),
                            steps=int(tend[k]), grasp_frac=float(grasp[k] / T), sponge_contact_frac=float(scont[k] / T)))
        print(cell, f"seeds {seeds[idx[0]]}-{seeds[idx[-1]]}", sum(p["success"] for p in per), "/", len(per),
              f"{time.time() - t0:.0f}s", flush=True)
    return _agg(cell, per, t0)


def _agg(cell, per, t0):
    return dict(cell=cell, n=len(per), successes=int(sum(p["success"] for p in per)),
                coverage_mean=float(np.mean([p["coverage"] for p in per])),
                median_max_drift_mm=float(np.median([p["max_drift_mm"] for p in per])),
                safety_stops=int(sum(p["violation"] != "" for p in per)),
                wall_s=time.time() - t0, episodes=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="A,C,C_rand")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--calib", default="cpu_match")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--params", default="results/v0.4.2_plate_pose/params_bc_pose.pkl")
    ap.add_argument("--noise-off", action="store_true", help="plate-pose obs noise off in both sims")
    ap.add_argument("--backend", default="mjx", choices=["mjx", "cpu"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calib = json.loads(a.calib) if a.calib.startswith("{") else (None if a.calib == "none" else a.calib)
    from hera.mjx.calib import resolve
    res = dict(params=a.params, backend=a.backend, noise_off=a.noise_off, calib_name=a.calib,
               calib=resolve(calib).as_dict() if a.backend == "mjx" else None, cells={})
    for cell in a.cells.split(","):
        if a.backend == "cpu":
            t0 = time.time()
            res["cells"][cell] = _agg(cell, run_cell_cpu(cell, parse_seeds(a.seeds), a.params, a.noise_off), t0)
        else:
            res["cells"][cell] = run_cell(cell, parse_seeds(a.seeds), calib, a.params, a.chunk, a.noise_off)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({c: (r["successes"], r["n"], round(r["coverage_mean"], 3), r["median_max_drift_mm"],
                          r["safety_stops"]) for c, r in res["cells"].items()}))


if __name__ == "__main__":
    main()
