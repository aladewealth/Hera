"""HERA v0.4.1 phase 1: CPU DAgger data collection (student rollouts labelled by the v0.2 scripted teacher).

The student is the no-previous-action BC actor (obs dims 44-57 zeroed, as scripts/eval_bc_cpu.py --no-prev-action).
For every episode the v0.2 scripted controller (hera.controllers.stabilizer.BimanualScriptedController, privileged
plate pose) is run alongside the student: ctl.act() is called on EVERY step, so its phase machine advances on the
real (student-driven) state, and its clean action is the label for the obs recorded before that step.

Executed action per step:
  * beta = 0   : pure student  a = tanh(mu + std * N(0,1))   (std = 0 for "det", 0.1 for "sto", as the eval)
  * beta = 0.5 : per step, teacher label with prob 0.5, otherwise the student action above

Teacher-recoverability (label filter): every --check-every steps the full env + controller is deep-copied and the
teacher alone runs from that state to the end of the episode. A checkpoint is "recoverable" if that takeover ends
with no safety stop, coverage >= 0.9 and a valid final state (both arms released and clear); "recoverable_strict"
additionally needs the full v0.2 success (plate drift within tolerance for the whole episode, including the drift the
student already caused). Labels of the steps from one checkpoint up to the next inherit its flags; the trainer
filters or downweights the non-recoverable ones.

Resumable: one .npz per episode in --out (skipped if present); each call stops after --max-wall seconds.

  python scripts/dagger_cpu.py --params params.pkl --round 1 --plan C_rand:sto:0:48,C:det:0:16 --out dir
  python scripts/dagger_cpu.py --summarize dir
v0.4.2: --cam-params P runs the overhead-depth student (hera/cam_policy.py) with the env flag overhead_depth on
(64x64, every 4 steps) and also stores the depth frames (`depth`, `depth_idx`). --merge-cam DIR --merge-out X.npz
packs the episodes into one training file for scripts/train_bc_cam.py --dagger (weight = recoverable label).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
PREV_A = slice(44, 58)
STO_STD = 0.1
_MU = None
_ENV_OVER = {}
_CAM = False
CAM_ENV_KW = dict(overhead_depth=True, overhead_depth_size=64, overhead_depth_every=4)


def _init(params, cam=False):
    global _MU, _ENV_OVER, _CAM
    _CAM = cam
    if cam:
        import pickle
        from hera.cam_policy import make_infer
        cp, cn = pickle.load(open(params, "rb"))
        _MU = make_infer(cp, cn)
        _ENV_OVER = dict(CAM_ENV_KW)
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_bc_cpu import load_actor
    from hera.actor_obs import plate_pose_overrides
    _MU, info = load_actor(params)
    _ENV_OVER = plate_pose_overrides(info["obs_dim"])     # v0.4.2: a 75-dim student gets the plate-pose obs


def _takeover(u, ctl):
    """Teacher alone from a deep copy of (env, controller) to the end of the episode."""
    u2, c2 = copy.deepcopy((u, ctl))
    info = None
    while True:
        _, _, term, trunc, info = u2.step(c2.act())
        if term or trunc:
            break
    return dict(ok=(not u2.violation) and info["coverage"] >= 0.9 and bool(info["final_state_ok"]),
                strict=bool(info["is_success"]), viol=u2.violation or "")


def run_episode(job):
    cond, mode, beta, seed, check_every, outp = job[:6]
    sync_release = bool(job[6]) if len(job) > 6 else False
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.actor_obs import actor_state
    from hera.controllers.dagger_labeller import DAggerLabeller
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]), **_ENV_OVER)
    u = env.unwrapped
    obs, info = env.reset(seed=seed)
    ctl = DAggerLabeller(env, sync_release=sync_release)
    D, DI = [], []
    rng = np.random.default_rng(424_242 + seed)
    T = u.cfg.max_episode_steps
    std = STO_STD if mode == "sto" else 0.0
    S, L, X, SRC = [], [], [], []
    chk_t, chk_ok, chk_strict, chk_viol = [], [], [], []
    grasp = 0
    t0 = time.time()
    for t in range(T):
        if t % check_every == 0:
            r = _takeover(u, ctl)
            chk_t.append(t); chk_ok.append(r["ok"]); chk_strict.append(r["strict"]); chk_viol.append(r["viol"])
        s = actor_state(obs)
        a_t = np.asarray(ctl.act(), dtype=np.float64)      # label (advances the teacher's phase on the real state)
        if _CAM:
            img = obs["overhead_depth"][..., 0]
            if not D or t % u.cfg.overhead_depth_every == 0:
                D.append(img.copy())
            DI.append(len(D) - 1)
            loc, _ = _MU(obs)
        else:
            sn = s.copy(); sn[PREV_A] = 0.0
            loc, _ = _MU(sn)
        a_s = np.tanh(np.asarray(loc, np.float64) + std * rng.standard_normal(14))
        use_teacher = beta > 0 and rng.random() < beta
        a = np.clip(a_t, -1, 1) if use_teacher else a_s
        S.append(s); L.append(a_t.astype(np.float32)); X.append(a.astype(np.float32)); SRC.append(use_teacher)
        obs, rew, term, trunc, info = env.step(a)
        grasp += bool(info["grasped"])
        if term or trunc:
            break
    n = len(S)
    idx = np.minimum(np.arange(n) // check_every, len(chk_t) - 1)
    ok = np.asarray(chk_ok)[idx]; strict = np.asarray(chk_strict)[idx]
    meta = dict(obs_dim=int(len(S[0])), sync_release=sync_release, condition=cond, mode=mode, beta=beta, seed=seed, steps=n, success=bool(info["is_success"]),
                coverage=float(info["coverage"]), safety_violation=u.violation or "", grasp_frac=grasp / T,
                max_drift_mm=1000 * float(u.max_disp_pos), max_plate_deviation=float(u.max_deviation),
                final_state_ok=bool(info["final_state_ok"]), teacher_phase_end=ctl.summary(),
                checkpoints=dict(t=chk_t, ok=chk_ok, strict=chk_strict, viol=chk_viol),
                labels_recoverable=int(ok.sum()), labels_strict=int(strict.sum()), wall_s=round(time.time() - t0, 1))
    tmp = outp + ".tmp.npz"
    np.savez_compressed(tmp, state=np.stack(S), label=np.stack(L), executed=np.stack(X),
                        teacher_step=np.asarray(SRC), recoverable=ok, recoverable_strict=strict,
                        cond=np.full(n, cond), meta=json.dumps(meta),
                        **(dict(depth=np.stack(D), depth_idx=np.asarray(DI, np.int32)) if _CAM else {}))
    Path(tmp).rename(outp)
    env.close()
    return meta


def summarize(d):
    rows = [json.loads(str(np.load(f)["meta"])) for f in sorted(Path(d).glob("ep_*.npz")) if not f.name.endswith(".tmp.npz")]
    out = dict(episodes=len(rows), labels=sum(r["steps"] for r in rows),
               labels_recoverable=sum(r["labels_recoverable"] for r in rows),
               labels_strict=sum(r["labels_strict"] for r in rows), groups={})
    for r in rows:
        k = f'{r["condition"]}:{r["mode"]}:beta{r["beta"]}'
        g = out["groups"].setdefault(k, dict(n=0, success=0, cov=[], drift=[], viol={}, labels=0, rec=0, strict=0,
                                             ckpt=0, ckpt_ok=0))
        g["n"] += 1; g["success"] += r["success"]; g["cov"].append(r["coverage"]); g["drift"].append(r["max_drift_mm"])
        g["labels"] += r["steps"]; g["rec"] += r["labels_recoverable"]; g["strict"] += r["labels_strict"]
        g["ckpt"] += len(r["checkpoints"]["ok"]); g["ckpt_ok"] += sum(r["checkpoints"]["ok"])
        if r["safety_violation"]:
            g["viol"][r["safety_violation"]] = g["viol"].get(r["safety_violation"], 0) + 1
    for g in out["groups"].values():
        g["cov"] = round(float(np.mean(g["cov"])), 3)
        g["drift_median_mm"] = round(float(np.median(g["drift"])), 1); del g["drift"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--plan", default="", help="cond:mode:beta:count,...")
    ap.add_argument("--check-every", type=int, default=60)
    ap.add_argument("--sync-release", action="store_true", help="v0.4.2 labeller end-of-episode re-sync")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-wall", type=float, default=95.0)
    ap.add_argument("--out")
    ap.add_argument("--summarize")
    ap.add_argument("--cam-params", default=None)
    ap.add_argument("--merge-cam", default=None)
    ap.add_argument("--merge-out", default=None)
    a = ap.parse_args()
    if a.merge_cam:
        S, L, D, DI, EP, W = [], [], [], [], [], []
        off = 0
        for i, f in enumerate(sorted(Path(a.merge_cam).glob("ep_*.npz"))):
            if f.name.endswith(".tmp.npz"):
                continue
            d = np.load(f)
            S.append(d["state"]); L.append(d["label"]); D.append(d["depth"]); DI.append(d["depth_idx"] + off)
            EP.append(np.full(len(d["state"]), i, np.int32)); W.append(d["recoverable"].astype(np.float32))
            off += len(d["depth"])
        np.savez(a.merge_out, state=np.concatenate(S), action=np.concatenate(L), depth=np.concatenate(D),
                 depth_idx=np.concatenate(DI), episode=np.concatenate(EP), weight=np.concatenate(W))
        print(dict(episodes=len(S), labels=int(sum(len(x) for x in S)), kept=float(np.concatenate(W).sum())))
        return
    if a.summarize:
        s = summarize(a.summarize)
        Path(a.summarize, "summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs, i = [], 0
    for item in a.plan.split(","):
        cond, mode, beta, cnt = item.split(":")
        for _ in range(int(cnt)):
            seed = 5000 + 1000 * a.round + i            # disjoint from eval (0-19) and demo seeds (1000-1255)
            p = out / f"ep_{seed}_{cond}_{mode}_b{beta}.npz"
            if not p.exists():
                jobs.append((cond, mode, float(beta), seed, a.check_every, str(p), a.sync_release))
            i += 1
    print(f"{len(jobs)} episodes to do", flush=True)
    if not jobs:
        return
    t0 = time.time()
    ctx = get_context("spawn")
    cam = a.cam_params is not None
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.cam_params if cam else a.params, cam)) as pool:
        it = pool.imap_unordered(run_episode, jobs)
        done = 0
        for m in it:
            done += 1
            print(json.dumps({k: m[k] for k in ("condition", "mode", "beta", "seed", "success", "coverage",
                                                "safety_violation", "labels_recoverable", "steps", "wall_s")}),
                  flush=True)
            if time.time() - t0 > a.max_wall:
                pool.terminate()
                break
    print(f"done {done} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
