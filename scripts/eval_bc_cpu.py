"""HERA v0.4.1 step 1: re-check a GPU (MJX)-trained policy in the CPU MuJoCo env (the reference env).

Loads a Brax params pickle (normalizer, policy, value) saved by scripts/train_bc_ppo.py, rebuilds the state-only
actor exactly as training did (hera.mjx.bcppo.make_networks, frozen normalizer from the pickle) and rolls it in
the CPU env (gym HERA-DualArm-PlateClean-v0) for conditions A / C / C_rand:

  * deterministic: a = tanh(mu)                       (brax's deterministic mode)
  * stochastic:    a = tanh(mu + 0.1 * eps)           (fixed low std 0.1 in pre-tanh space, NOT the learned std)

Success is the unchanged v0.2 metric read at the last step (info["is_success"]: coverage >= 90 %, plate stable the
whole episode, no safety violation, both arms in a valid final state). Grasp fraction = grasped steps / episode
length (600), the same normalisation as the MJX eval. Each episode gets one primary failure category.

Before rolling out, the actor obs layout is checked: the CPU obs (proprioception 58 + contact 12) is compared with
the MJX env's obs for the identical reset state (HeraMJXEnv.reset_from), per condition; a mismatch is reported.

  python scripts/eval_bc_cpu.py --params params_bc.pkl --conds A --modes det --seeds 0-9 --out /tmp/a.json
  python scripts/eval_bc_cpu.py --merge /tmp/a.json /tmp/b.json --out results/v0.4_bc_cpu_recheck.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
FIXED_STD = 0.1


class _ObsSpec:
    """Shape-only stand-in for the MJX env (make_networks only reads observation_size / action_size)."""
    observation_size = {"state": (70,), "privileged_state": (117,)}
    action_size = 14


def load_actor(params_path, hidden=(256, 256, 128), value_hidden=(512, 256, 256)):
    import jax
    import jax.numpy as jp
    from hera.mjx.bcppo import make_networks
    with open(params_path, "rb") as f:
        params = pickle.load(f)
    norm, pol = params[0], params[1]
    from hera.actor_obs import obs_spec
    obs_dim = int(np.shape(norm.mean["state"])[-1])
    net, _ = make_networks(obs_spec(obs_dim), hidden, value_hidden)

    @jax.jit
    def mu(state):
        logits = net.policy_network.apply(norm, pol, {"state": state[None]})
        loc, sraw = jp.split(logits[0], 2)
        return loc, jax.nn.softplus(sraw) + 0.001

    info = dict(norm_mean_state_shape=list(np.shape(norm.mean["state"])),
                norm_std_state_min=float(np.min(norm.std["state"])),
                norm_std_state_max=float(np.max(norm.std["state"])), norm_count=str(norm.count), obs_dim=obs_dim)
    return mu, info


def layout_check(cond, seeds=(0, 1)):
    """CPU obs vs MJX obs for the same reset state (shapes + max abs diff of the 70-dim actor obs)."""
    import gymnasium as gym
    import jax
    import jax.numpy as jp
    import hera  # noqa: F401
    from hera.mjx.env import HeraMJXEnv
    from hera.mjx.parity import cpu_reset_state
    cpu = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond])).unwrapped
    env = HeraMJXEnv(str(ROOT / CONDS[cond]), shaping=None)
    rf = jax.jit(env.reset_from)
    out = []
    for s in seeds:
        st = cpu_reset_state(cpu, s)
        s0 = rf(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]), st["mass"], st["fric"])
        c = np.concatenate([st["obs"]["proprioception"], st["obs"]["contact"]])
        m = np.asarray(s0.obs["state"])
        d = np.abs(c - m) if c.shape == m.shape else None
        out.append(dict(seed=s, cpu_shape=list(c.shape), mjx_shape=list(m.shape),
                        max_abs_diff=None if d is None else float(d.max()),
                        argmax_dim=None if d is None else int(d.argmax())))
    ok = all(o["max_abs_diff"] is not None and o["max_abs_diff"] < 1e-4 for o in out)
    return dict(condition=cond, ok=ok, per_seed=out,
                cpu_layout="proprio[q 12 | tanh(qd/5) 12 | grip 2 | ee pos+R[:,0]+R[:,1] 2x9 | prev_action 14] "
                           "+ contact[left 6 | sponge 6]")


def failure_category(cond, r):
    if r["success"]:
        return "success"
    v = r["safety_violation"]
    if v in ("plate_dropped", "plate_tilted"):
        return f"dropped plate (safety stop: {v})"
    if v:
        return f"safety stop: {v}"
    if cond != "A" and r["grasp_frac"] == 0.0:
        return "never grasped"
    if r["max_plate_deviation"] >= 1.0:
        return "plate not stabilized (drift over tolerance)"
    if r["coverage"] < 0.9:
        return "missed wipe coverage"
    if not r["final_state_ok"]:
        return "arms not released at end"
    return "other"


def run_episode(cond, seed, mode, mu, rng_seed=12345, env_overrides=None):
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.actor_obs import actor_state
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]), **(env_overrides or {}))
    u = env.unwrapped
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(rng_seed + 1000 * seed)
    T = u.cfg.max_episode_steps
    grasp_steps = sponge_steps = 0
    first_grasp = None
    learned_std = []
    t0 = time.time()
    steps = 0
    for t in range(T):
        s = actor_state(obs)
        loc, std = mu(obs) if getattr(mu, "wants_obs", False) else mu(s)
        loc = np.asarray(loc, dtype=np.float64)
        learned_std.append(float(np.mean(std)))
        if mode == "sto":
            loc = loc + FIXED_STD * rng.standard_normal(loc.shape)
        a = np.tanh(loc)
        obs, rew, term, trunc, info = env.step(a)
        steps += 1
        if info["grasped"]:
            grasp_steps += 1
            first_grasp = t if first_grasp is None else first_grasp
        if obs["contact"][6] > 0:
            sponge_steps += 1
        if term or trunc:
            break
    r = dict(seed=seed, condition=cond, mode=mode, success=bool(info["is_success"]),
             coverage=float(info["coverage"]), steps=steps,
             safety_violation=u.violation or "", safety_term=bool(u.violation),
             grasp_frac=grasp_steps / T, first_grasp_step=first_grasp,
             grasped_at_end=bool(info["grasped"]), sponge_contact_frac=sponge_steps / T,
             max_plate_deviation=float(u.max_deviation), max_drift_mm=1000 * float(u.max_disp_pos),
             max_yaw_deg=float(np.degrees(u.max_disp_yaw)),
             final_state_ok=bool(info["final_state_ok"]), final_state_reasons=list(info["final_state_reasons"]),
             learned_std_mean=float(np.mean(learned_std)), wall_s=round(time.time() - t0, 1))
    r["failure"] = failure_category(cond, r)
    env.close()
    return r


def aggregate(rows):
    n = len(rows)
    cov = np.array([r["coverage"] for r in rows])
    viol = {}
    fails = {}
    for r in rows:
        if r["safety_violation"]:
            viol[r["safety_violation"]] = viol.get(r["safety_violation"], 0) + 1
        fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    return dict(n=n, success=sum(r["success"] for r in rows), coverage_mean=float(cov.mean()),
                coverage_std=float(cov.std()), coverage_ge_90=int((cov >= 0.9).sum()),
                grasp_frac_mean=float(np.mean([r["grasp_frac"] for r in rows])),
                ever_grasped=sum(r["first_grasp_step"] is not None for r in rows),
                safety_terminations=sum(r["safety_term"] for r in rows), violations=viol,
                final_state_ok=sum(r["final_state_ok"] for r in rows),
                max_drift_mm_mean=float(np.mean([r["max_drift_mm"] for r in rows])), failures=fails)


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params")
    ap.add_argument("--conds", default="A,C,C_rand")
    ap.add_argument("--modes", default="det,sto")
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--layout-check", action="store_true")
    ap.add_argument("--merge", nargs="*")
    ap.add_argument("--no-prev-action", action="store_true",
                    help="v0.4.1 step-4 ablation: zero the previous-action obs dims (44-57) before the actor")
    ap.add_argument("--cam-params", default=None,
                    help="v0.4.2: overhead-depth + proprio actor (hera/cam_policy.py, params_cam.pkl); "
                         "the env gets overhead_depth=True (64x64, every 4 steps)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.merge:
        rows, layout, meta = [], [], {}
        for p in a.merge:
            d = json.load(open(p))
            rows += d.get("episodes", [])
            layout += d.get("layout_check", [])
            meta.update(d.get("meta", {}))
        cells = {}
        for r in rows:
            cells.setdefault(r["condition"], {}).setdefault(r["mode"], []).append(r)
        agg = {c: {m: aggregate(sorted(v, key=lambda r: r["seed"])) for m, v in ms.items()} for c, ms in cells.items()}
        json.dump(dict(meta=meta, layout_check=layout, aggregate=agg,
                       episodes=sorted(rows, key=lambda r: (r["condition"], r["mode"], r["seed"]))),
                  open(out, "w"), indent=1)
        print(json.dumps(agg, indent=1))
        return

    res = dict(meta={}, layout_check=[], episodes=[])
    if a.layout_check:
        for c in a.conds.split(","):
            res["layout_check"].append(layout_check(c))
            print(json.dumps(res["layout_check"][-1]), flush=True)
    env_kw = None
    if a.cam_params:
        from hera.cam_policy import make_infer
        cp, cn = pickle.load(open(a.cam_params, "rb"))
        mu = make_infer(cp, cn)
        env_kw = dict(overhead_depth=True, overhead_depth_size=64, overhead_depth_every=4)
        res["meta"] = dict(params=str(a.cam_params), policy="cam (overhead depth 64x64 + proprio w/o prev-action)",
                           env_kw=env_kw, fixed_std_sto=FIXED_STD, action_det="tanh(mu)",
                           action_sto="tanh(mu + 0.1*N(0,1))", episode_length=600,
                           success_metric="v0.2 (info.is_success at last step)", env="CPU MuJoCo gym env")
    if a.params or a.cam_params:
        if a.params:
            mu, ninfo = load_actor(a.params)
        if a.params and a.no_prev_action:
            _mu = mu

            def mu(s):
                s = s.copy()
                s[44:58] = 0.0
                return _mu(s)
            ninfo["no_prev_action"] = True
        if a.params:
            from hera.actor_obs import plate_pose_overrides
            env_kw = plate_pose_overrides(ninfo["obs_dim"])
            res["meta"] = dict(params=str(a.params), env_overrides=env_kw, fixed_std_sto=FIXED_STD,
                               normalizer=ninfo, action_det="tanh(mu)", action_sto="tanh(mu + 0.1*N(0,1))",
                               episode_length=600, success_metric="v0.2 (info.is_success at last step)",
                               env="CPU MuJoCo gym env")
        for c in a.conds.split(","):
            for m in a.modes.split(","):
                for s in parse_seeds(a.seeds):
                    r = run_episode(c, s, m, mu, env_overrides=env_kw)
                    res["episodes"].append(r)
                    print(json.dumps({k: r[k] for k in ("condition", "mode", "seed", "success", "coverage",
                                                        "grasp_frac", "safety_violation", "failure", "steps",
                                                        "wall_s")}), flush=True)
                    json.dump(res, open(out, "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
