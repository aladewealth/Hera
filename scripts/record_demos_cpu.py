"""HERA v0.4.1 step 4: record scripted-teacher demos in the CPU MuJoCo env (the reference env).

The v0.2 scripted controller (hera.controllers.stabilizer.BimanualScriptedController, privileged plate pose) acts in
the CPU gym env for conditions C / C_rand. Exactly as the v0.4 MJX demos (hera.mjx.bcppo.make_collect_fn, beta = 1):
  * label    = the clean teacher action
  * executed = clip(label + noise * N(0, 1) on the 12 arm dims, -1, 1); gripper dims (6, 13) not noised
  * obs      = the student's 70-dim actor obs: proprioception (58) + contact (12), recorded BEFORE the step
The controller is closed-loop on the env's Cartesian targets, so it corrects the injected noise (DART-style).
Demo seeds start at 1000 so they never overlap the eval seeds (0-19). Every episode is recorded; --keep-failed 0
(default) drops unsuccessful ones (v0.2 success metric, info["is_success"] at the last step) from the saved dataset.

  python scripts/record_demos_cpu.py --episodes 256 --conds C,C_rand --out /workspace/work/hera_demos/cpu_demos.npz
v0.4.2: --overhead-depth also records the overhead depth obs (config overhead_depth). Only the distinct frames are
stored (one per refresh, every `overhead_depth_every` steps) as `depth` (N, S, S) uint8, with `depth_idx` (per step)
pointing into it. The dynamics, teacher and noise are identical with the flag off or on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
ARM_MASK = np.array([1.0] * 6 + [0.0] + [1.0] * 6 + [0.0])


def record_episode(args):
    cond, seed, noise = args[:3]
    plate_pose = args[3] if len(args) > 3 else False
    depth_kw = args[4] if len(args) > 4 else {}
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController
    from hera.actor_obs import actor_state
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]),
                   **(dict(plate_pose_obs=True) if plate_pose else {}), **depth_kw)
    u = env.unwrapped
    obs, info = env.reset(seed=seed)
    ctl = BimanualScriptedController(env)
    rng = np.random.default_rng(777_000 + seed)
    S, A, E = [], [], []
    D, DI = [], []
    grasp = 0
    for t in range(u.cfg.max_episode_steps):
        s = actor_state(obs)
        if depth_kw:
            img = obs["overhead_depth"][..., 0]
            if not D or not np.array_equal(D[-1], img) or t % u.cfg.overhead_depth_every == 0:
                D.append(img)
            DI.append(len(D) - 1)
        a_t = np.asarray(ctl.act(), dtype=np.float64)
        a = np.clip(a_t + noise * rng.standard_normal(14) * ARM_MASK, -1.0, 1.0)
        S.append(s); A.append(a_t.astype(np.float32)); E.append(a.astype(np.float32))
        obs, r, term, trunc, info = env.step(a)
        grasp += bool(info["grasped"])
        if term or trunc:
            break
    T = u.cfg.max_episode_steps
    meta = dict(condition=cond, seed=seed, success=bool(info["is_success"]), coverage=float(info["coverage"]),
                steps=t + 1, safety_violation=u.violation or "", grasp_frac=grasp / T,
                max_drift_mm=1000 * float(u.max_disp_pos), final_state_ok=bool(info["final_state_ok"]),
                teacher_grasp_established=bool(ctl.grasp_established))
    env.close()
    if depth_kw:
        return meta, np.stack(S), np.stack(A), np.stack(E), np.stack(D), np.array(DI, np.int32)
    return meta, np.stack(S), np.stack(A), np.stack(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="C,C_rand")
    ap.add_argument("--episodes", type=int, default=256, help="per condition")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.1, help="std of noise on executed arm actions (v0.4: 0.1)")
    ap.add_argument("--keep-failed", type=int, default=0)
    ap.add_argument("--plate-pose", action="store_true", help="v0.4.2: record the noisy plate-pose obs too (75 dims)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--overhead-depth", action="store_true", help="v0.4.2: also record the overhead depth obs")
    ap.add_argument("--depth-size", type=int, default=64)
    ap.add_argument("--depth-every", type=int, default=4)
    a = ap.parse_args()
    dkw = dict(overhead_depth=True, overhead_depth_size=a.depth_size, overhead_depth_every=a.depth_every) \
        if a.overhead_depth else {}
    jobs = [(c, a.seed0 + i, a.noise, a.plate_pose, dkw) for c in a.conds.split(",") for i in range(a.episodes)]
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(record_episode, jobs, chunksize=4)
    wall = time.time() - t0
    keep = [r for r in res if a.keep_failed or r[0]["success"]]
    S = np.concatenate([r[1] for r in keep]); A = np.concatenate([r[2] for r in keep])
    E = np.concatenate([r[3] for r in keep])
    ep = np.concatenate([np.full(len(r[1]), i, np.int32) for i, r in enumerate(keep)])
    cond_id = np.concatenate([np.full(len(r[1]), a.conds.split(",").index(r[0]["condition"]), np.int8) for r in keep])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if dkw:
        offs = np.cumsum([0] + [len(r[4]) for r in keep])[:-1]
        extra = dict(depth=np.concatenate([r[4] for r in keep]),
                     depth_idx=np.concatenate([r[5] + o for r, o in zip(keep, offs)]).astype(np.int32))
    np.savez_compressed(out, state=S, action=A, executed=E, episode=ep, cond=cond_id, **extra)
    summ = dict(plate_pose=a.plate_pose, obs_dim=int(S.shape[1]), noise=a.noise,
                seeds=f"{a.seed0}..{a.seed0 + a.episodes - 1}", keep_failed=bool(a.keep_failed),
                wall_s=round(wall, 1), workers=a.workers, overhead_depth=dkw or None, kept_episodes=len(keep),
                kept_steps=int(len(S)),
                per_condition={})
    for c in a.conds.split(","):
        m = [r[0] for r in res if r[0]["condition"] == c]
        viol = {}
        for x in m:
            if x["safety_violation"]:
                viol[x["safety_violation"]] = viol.get(x["safety_violation"], 0) + 1
        summ["per_condition"][c] = dict(
            episodes=len(m), success=sum(x["success"] for x in m),
            coverage_mean=float(np.mean([x["coverage"] for x in m])),
            grasp_frac_mean=float(np.mean([x["grasp_frac"] for x in m])),
            teacher_grasp_established=sum(x["teacher_grasp_established"] for x in m),
            safety_stops=sum(bool(x["safety_violation"]) for x in m), violations=viol,
            max_drift_mm_mean=float(np.mean([x["max_drift_mm"] for x in m])),
            steps_mean=float(np.mean([x["steps"] for x in m])),
            failed_seeds=[x["seed"] for x in m if not x["success"]])
    print(json.dumps(summ, indent=1))
    if a.summary:
        Path(a.summary).write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
