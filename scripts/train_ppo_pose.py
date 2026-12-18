"""HERA v0.4.2: constrained PPO fine-tune from bc_pose (plate-pose actor obs) on MJX, C + C_rand mixed.

GPU (Kaggle T4), guarded to --total-hours:
  python scripts/train_ppo_pose.py --out /kaggle/working/hera_v042_ppo
CPU smoke (proves every stage runs; says nothing about learning):
  python scripts/train_ppo_pose.py --smoke --out /tmp/ppo_pose_smoke

Constraints (the v0.4.1 PPO plan, after v0.4's PPO left BC and learned to cover by colliding):
  * actor initialised from bc_pose, with bc_pose's frozen normalizer (75-dim actor obs, prev-action dims zeroed);
  * policy std clamped to [--std-min, --std-max] (0.1-0.2) inside the network (hera.mjx.bcppo.clamp_std_networks);
  * KL(pi || pi_bc_pose) weight decays from --kl-coef but never below --kl-min (> 0);
  * arm_collision: safety termination (as always) + extra penalty --w-arm-collision, and a larger generic safety
    penalty (--safety-penalty) so terminating early never beats holding;
  * critic warm-up: actor frozen for --critic-warmup-iters iterations (fresh privileged critic);
  * plate-stillness reward during the hold (left grasped or sponge on plate): plate xy speed, yaw rate, displacement.
Training env: condition C config with rand_prob=0.5 (each reset C or C_rand). Evaluation: brax's Evaluator on separate
A / C / C_rand envs (v0.2 success metric unchanged), det + sto, for bc_pose (MJX baseline) and the PPO checkpoints.
GPU numbers are MJX-only: every policy must be re-checked with scripts/eval_bc_cpu.py --no-prev-action on CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from hera.mjx import compat  # noqa: E402,F401
from hera.mjx.bcppo import FTConfig, clamp_std_networks, make_networks, ppo_finetune  # noqa: E402
from hera.mjx.env import HeraMJXEnv, Shaping  # noqa: E402
from hera.mjx.evaluation import TABLE_HEADER, clear_evaluators, evaluate_both, table_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
BC_POSE = "results/v0.4.2_plate_pose/params_bc_pose.pkl"


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/hera_v042_ppo")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--init", default=BC_POSE)
    p.add_argument("--episode-length", type=int, default=600)
    p.add_argument("--rand-prob", type=float, default=0.5)
    p.add_argument("--ppo-minutes", type=float, default=75.0)
    p.add_argument("--total-hours", type=float, default=1.75, help="global guard (GPU budget ~2 h)")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--unroll-length", type=int, default=20)
    p.add_argument("--num-minibatches", type=int, default=16)
    p.add_argument("--updates-per-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--entropy-cost", type=float, default=0.0, help="std is clamped, entropy bonus off")
    p.add_argument("--std-min", type=float, default=0.1)
    p.add_argument("--std-max", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=1.0)
    p.add_argument("--kl-min", type=float, default=0.3)
    p.add_argument("--kl-decay-frac", type=float, default=0.5)
    p.add_argument("--critic-warmup-iters", type=int, default=60)
    p.add_argument("--safety-penalty", type=float, default=10.0, help="v0.2 default 1.0; training reward only")
    p.add_argument("--w-arm-collision", type=float, default=10.0)
    p.add_argument("--w-still-v", type=float, default=0.02)
    p.add_argument("--w-still-w", type=float, default=0.01)
    p.add_argument("--w-still-d", type=float, default=0.02)
    p.add_argument("--eval-episodes", type=int, default=32)
    p.add_argument("--ft-eval-episodes", type=int, default=64)
    p.add_argument("--ft-eval-minutes", type=float, default=6.0)
    p.add_argument("--eval-conds", default="A,C,C_rand")
    p.add_argument("--policy-hidden", default="256,256,128")
    p.add_argument("--value-hidden", default="512,256,256")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.smoke:
        a.episode_length, a.num_envs, a.unroll_length, a.num_minibatches, a.updates_per_batch = 40, 8, 5, 4, 1
        a.critic_warmup_iters, a.eval_episodes, a.ft_eval_episodes, a.eval_conds = 1, 4, 4, "C"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    stages = {}

    def stage(name, t):
        stages[name] = round(time.time() - t, 1)
        (out / "stages.json").write_text(json.dumps(stages, indent=1))
        print(f"[ppo_pose] stage {name}: {stages[name]:.0f}s (total {(time.time() - T0) / 60:.1f} min)")

    print(f"[ppo_pose] jax {jax.__version__} backend={jax.default_backend()} devices={jax.devices()}")
    sh = Shaping(w_still_v=a.w_still_v, w_still_w=a.w_still_w, w_still_d=a.w_still_d,
                 w_arm_collision=a.w_arm_collision)
    obs_kw = dict(plate_pose_obs=True, zero_prev_action_obs=True)
    L = a.episode_length
    train_env = HeraMJXEnv(str(ROOT / CONDS["C"]), shaping=sh, episode_length=L, rand_prob=a.rand_prob,
                           safety_penalty=a.safety_penalty, **obs_kw)
    eval_envs = {c: HeraMJXEnv(str(ROOT / CONDS[c]), shaping=None, episode_length=L, **obs_kw)
                 for c in a.eval_conds.split(",")}
    assert train_env.observation_size == {"state": (75,), "privileged_state": (117,)}
    with open(ROOT / a.init if not Path(a.init).is_absolute() else a.init, "rb") as f:
        norm, pol, val = pickle.load(f)
    assert tuple(np.shape(norm.mean["state"])) == (75,), np.shape(norm.mean["state"])
    ph = tuple(int(x) for x in a.policy_hidden.split(","))
    vh = tuple(int(x) for x in a.value_hidden.split(","))
    if a.smoke:
        ph, vh = ph, (32, 32)
    from brax.training.agents.ppo import networks as ppo_networks
    net0, _ = make_networks(train_env, ph, vh)
    net = clamp_std_networks(net0, a.std_min, a.std_max)
    make_policy = ppo_networks.make_inference_fn(net)
    if a.smoke:
        val = net.value_network.init(jax.random.PRNGKey(1))
    bc_params = (norm, pol, val)
    cfg = dict(vars(a), jax=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
               shaping=sh.as_dict(), obs="75 = base 70 (prev-action 44-57 zeroed) + plate pose 5 (5 mm/2 deg + 3 mm bias)",
               train_env="condition C config, rand_prob mix of C / C_rand")
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1))

    def save(name, params):
        with open(out / f"params_{name}.pkl", "wb") as f:
            pickle.dump(jax.device_get(params), f)

    evals = {}

    def eval_all(label, params):
        t = time.time()
        rows = {}
        for c, e in eval_envs.items():
            r, _ = evaluate_both(e, make_policy, params, a.eval_episodes, episode_length=L)
            rows[c] = r
            for mode in ("deterministic", "stochastic"):
                print("[ppo_pose] " + table_row(f"{label} / {c} / {mode[:3]}", r[mode]))
        evals[label] = rows
        (out / "evals.json").write_text(json.dumps(evals, indent=1))
        stage(f"eval_{label}", t)

    # ---------------------------------------------- 1. MJX baseline: bc_pose as is (std clamped for the sto rows)
    eval_all("bc_pose", bc_params)

    # ---------------------------------------------- 2. PPO
    t = time.time()
    budget = None if a.smoke else min(a.ppo_minutes * 60, a.total_hours * 3600 - (time.time() - T0) - 15 * 60)
    fc = FTConfig(num_envs=a.num_envs, unroll_length=a.unroll_length, num_minibatches=a.num_minibatches,
                  num_updates_per_batch=a.updates_per_batch, learning_rate=a.lr, value_learning_rate=a.value_lr,
                  entropy_cost=a.entropy_cost, kl_coef=a.kl_coef, kl_decay_frac=a.kl_decay_frac, kl_min=a.kl_min,
                  critic_warmup_iters=a.critic_warmup_iters, num_eval_envs=a.ft_eval_episodes, episode_length=L,
                  seed=a.seed, iters_per_log=1 if a.smoke else 10, eval_every_iters=2,
                  eval_every_minutes=0.0 if a.smoke else a.ft_eval_minutes)
    print(f"[ppo_pose] PPO budget {None if budget is None else round(budget / 60, 1)} min, {fc.to_json()}")
    rows = []
    ckpts = []
    fcsv = open(out / "ft_metrics.csv", "w", newline="")
    writer = None

    def progress(row):
        nonlocal writer
        rows.append(row)
        if writer is None:
            keys_ = sorted({k for r in rows for k in r})
            writer = csv.DictWriter(fcsv, fieldnames=keys_ + ["eval/coverage", "eval/success", "eval/safety_term",
                                                              "eval/grasp_frac", "eval/return_v02"],
                                    extrasaction="ignore")
            writer.writeheader()
        writer.writerow(row); fcsv.flush()
        if "eval/success" in row:
            ckpts.append(dict(iter=row["iter"], success=row["eval/success"], safety=row["eval/safety_term"],
                              coverage=row["eval/coverage"], kl_bc=row.get("kl_bc")))
            (out / "checkpoints.json").write_text(json.dumps(ckpts, indent=1))

    total_iters = 4 if a.smoke else 10 ** 7
    params, _ = ppo_finetune(train_env, net, make_policy, bc_params, fc, total_iters, log=print,
                             time_budget_s=budget, progress=progress,
                             checkpoint=lambda p_, it_: save(f"ppo_it{it_:05d}", p_))
    fcsv.close()
    save("ppo_final", params)
    stage("ppo", t)

    # ---------------------------------------------- 3. eval final + best in-training checkpoint (mixed C/C_rand eval)
    actor_ck = [c for c in ckpts if c["iter"] > a.critic_warmup_iters]
    best = max(actor_ck, key=lambda c: (c["success"] - c["safety"], -c["iter"])) if actor_ck else None
    eval_all("ppo_final", params)
    if best is not None:
        with open(out / f"params_ppo_it{best['iter']:05d}.pkl", "rb") as f:
            bp = pickle.load(f)
        save("ppo_best", bp)
        if time.time() - T0 < a.total_hours * 3600 - 5 * 60 or a.smoke:
            eval_all(f"ppo_best_it{best['iter']}", bp)
    md = [f"HERA v0.4.2 PPO from bc_pose (MJX, {a.eval_episodes} episodes per cell, same reset states per policy; "
          f"v0.2 success metric). MJX only: re-check on CPU before claiming.", "", TABLE_HEADER]
    for label, rs in evals.items():
        for c, r in rs.items():
            for mode in ("deterministic", "stochastic"):
                md.append(table_row(f"{label} / {c} / {mode[:3]}", r[mode]))
    md += ["", f"best in-training checkpoint: {best}", "", "Stage wall times (s): " + json.dumps(stages)]
    (out / "final_eval.md").write_text("\n".join(md) + "\n")
    (out / "final_eval.json").write_text(json.dumps(dict(evals=evals, best=best, stages=stages), indent=1))
    print("\n".join(md))
    print(f"[ppo_pose] done in {(time.time() - T0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
