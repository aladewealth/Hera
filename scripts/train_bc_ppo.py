"""HERA v0.4, experiment C: scripted teacher demos -> BC (+DAgger) -> eval -> PPO fine-tune -> final eval -> mp4.

GPU (Kaggle T4), ~3.3 h guarded:
  python scripts/train_bc_ppo.py --out /kaggle/working/hera_v04
CPU smoke (proves every stage runs end to end; says nothing about learning):
  python scripts/train_bc_ppo.py --smoke --out /tmp/hera_v04_smoke

Outputs (out dir): run_config.json, stages.json (wall time per stage), demo_summary.json, bc_history.csv,
dagger.json, ft_metrics.csv, evals.json (every policy x condition x det/stoch), final_eval.{json,md},
params_{bc,bc_dagger,ft_<phase>}.pkl, eval_rollout_<cond>.mp4.

Design notes:
  * ONE student for the free-plate conditions: BC trains on C + C_rand demos (--bc-conds). Condition A demos are
    generated and scored (teacher sanity) but not cloned by default: in A the teacher parks the left arm, in C it
    grips, and the state-only student cannot tell A from C at t=0 (same home pose, plate pose unobserved), so mixing
    them would teach it to average two incompatible behaviours. A is still evaluated (transfer) and can be
    fine-tuned with --ft-phases ...,A:10.
  * The success metric is v0.2's, unchanged; evaluation is brax's own Evaluator (hera/mjx/evaluation.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from hera.mjx import compat  # noqa: E402,F401
from hera.mjx.bcppo import (FTConfig, bc_heldout_mse, collect, concat, fit_normalizer, init_params,  # noqa: E402
                            make_collect_fn, make_networks, ppo_finetune, train_bc)
from hera.mjx.env import HeraMJXEnv, Shaping  # noqa: E402
from hera.mjx.evaluation import TABLE_HEADER, clear_evaluators, evaluate_both, table_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONDITION_CONFIGS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
                     "C_rand": "configs/condition_C_randomized.json"}


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/hera_v04")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--demo-conds", default="A,C,C_rand")
    p.add_argument("--bc-conds", default="C,C_rand")
    p.add_argument("--eval-conds", default="A,C,C_rand")
    p.add_argument("--episode-length", type=int, default=600)
    p.add_argument("--demo-episodes", type=int, default=256, help="per condition")
    p.add_argument("--demo-batch", type=int, default=128, help="envs per batched rollout")
    p.add_argument("--demo-noise", type=float, default=0.1, help="std of noise on executed teacher arm actions "
                   "(labels stay clean)")
    p.add_argument("--bc-steps", type=int, default=20000)
    p.add_argument("--bc-batch", type=int, default=4096)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--target-std", type=float, default=0.25)
    p.add_argument("--grip-std-floor", type=float, default=0.3, help="v0.4.1: normalizer std floor on the gripper "
                   "obs dims 24-25 (global state floor stays 0.1)")
    p.add_argument("--bc-obs-noise", type=float, default=0.02, help="v0.4.1: std of Gaussian noise on the raw actor "
                   "obs during BC/DAgger updates (0 = off)")
    p.add_argument("--dagger-iters", type=int, default=3)
    p.add_argument("--dagger-episodes", type=int, default=128, help="per condition per iteration")
    p.add_argument("--dagger-beta", type=float, default=0.5, help="teacher-action probability at iteration 1; "
                   "halves every iteration")
    p.add_argument("--dagger-steps", type=int, default=8000, help="BC steps after each DAgger aggregation")
    p.add_argument("--ft-phases", default="C:60,C_rand:45", help="cond:minutes,... (A optional, e.g. A:10)")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--unroll-length", type=int, default=20)
    p.add_argument("--num-minibatches", type=int, default=16)
    p.add_argument("--updates-per-batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--entropy-cost", type=float, default=1e-3)
    p.add_argument("--kl-coef", type=float, default=1.0)
    p.add_argument("--kl-decay-frac", type=float, default=0.6)
    p.add_argument("--critic-warmup-iters", type=int, default=40)
    p.add_argument("--eval-episodes", type=int, default=20, help="final eval episodes per condition and mode")
    p.add_argument("--ft-eval-episodes", type=int, default=32)
    p.add_argument("--ft-eval-minutes", type=float, default=6.0, help="eval + checkpoint cadence during PPO")
    p.add_argument("--total-hours", type=float, default=3.3, help="global guard; PPO phases shrink to fit")
    p.add_argument("--reserve-minutes", type=float, default=20.0, help="kept for final eval + render")
    p.add_argument("--policy-hidden", default="256,256,128")
    p.add_argument("--value-hidden", default="512,256,256")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--render-cond", default="C")
    p.add_argument("--render-style", default="showcase", choices=["showcase", "basic"])
    a = p.parse_args(argv)
    if a.smoke:
        a.demo_conds, a.bc_conds, a.eval_conds = "C", "C", "C"
        a.episode_length, a.demo_episodes, a.demo_batch = 40, 8, 8
        a.bc_steps, a.bc_batch, a.dagger_iters, a.dagger_episodes, a.dagger_steps = 200, 256, 1, 8, 100
        a.ft_phases, a.num_envs, a.unroll_length, a.num_minibatches, a.updates_per_batch = "C:2", 8, 5, 4, 1
        a.critic_warmup_iters, a.eval_episodes, a.ft_eval_episodes = 1, 4, 4
        a.policy_hidden, a.value_hidden, a.render_style = "32,32", "32,32", "basic"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    low_mem = a.smoke or jax.default_backend() == "cpu"     # 8 GB CPU boxes OOM'd on piled-up compiled programs
    T0 = time.time()
    stages = {}

    def stage(name, t):
        stages[name] = round(time.time() - t, 1)
        (out / "stages.json").write_text(json.dumps(stages, indent=1))
        print(f"[v04] stage {name}: {stages[name]:.0f}s (total {(time.time() - T0) / 60:.1f} min)")

    print(f"[v04] jax {jax.__version__} backend={jax.default_backend()} devices={jax.devices()}")
    cfg = dict(vars(a), jax=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
               shaping=Shaping().as_dict())
    (out / "run_config.json").write_text(json.dumps(cfg, indent=1))
    ph = tuple(int(x) for x in a.policy_hidden.split(","))
    vh = tuple(int(x) for x in a.value_hidden.split(","))
    L = a.episode_length
    conds = sorted(set(a.demo_conds.split(",")) | set(a.eval_conds.split(",")) | set(a.bc_conds.split(","))
                   | {x.split(":")[0] for x in a.ft_phases.split(",") if x}, key=list(CONDITION_CONFIGS).index)
    envs = {c: HeraMJXEnv(str(ROOT / CONDITION_CONFIGS[c]), shaping=Shaping(), episode_length=L) for c in conds}
    e0 = envs[conds[0]]
    net, make_policy = make_networks(e0, ph, vh)
    key = jax.random.PRNGKey(a.seed)
    key, k0 = jax.random.split(key)
    norm0, pol0, val0 = init_params(net, e0, k0)
    collect_fns = {}

    def cfn(c):
        if c not in collect_fns:
            collect_fns[c] = make_collect_fn(envs[c], make_policy, L)
        return collect_fns[c]

    def save(name, params):
        with open(out / f"params_{name}.pkl", "wb") as f:
            pickle.dump(jax.device_get(params), f)

    evals = {}

    def eval_all(label, params, record_cond=None):
        t = time.time()
        rows = {}
        roll = None
        for c in a.eval_conds.split(","):
            r, rr = evaluate_both(envs[c], make_policy, params, a.eval_episodes, episode_length=L,
                                  record=(c == record_cond))
            rows[c] = r
            if rr is not None:
                roll = rr
            for mode in ("deterministic", "stochastic"):
                print("[v04] " + table_row(f"{label} / {c} / {mode[:3]}", r[mode]))
        evals[label] = rows
        (out / "evals.json").write_text(json.dumps(evals, indent=1))
        stage(f"eval_{label}", t)
        return rows, roll

    # ------------------------------------------------------------------ 1. demos
    t = time.time()
    demos, demo_summary = {}, {}
    for c in a.demo_conds.split(","):
        key, k = jax.random.split(key)
        ds, summ = collect(envs[c], make_policy, (norm0, pol0, val0), a.demo_episodes, a.demo_batch, k, 1.0, L,
                           collect_fn=cfn(c), tag=f"[demo {c}]", noise=a.demo_noise)
        demo_summary[c] = summ
        if c in a.bc_conds.split(","):
            demos[c] = ds
    (out / "demo_summary.json").write_text(json.dumps(demo_summary, indent=1))
    stage("demo_gen", t)

    # ------------------------------------------------------------------ 2. normalizer + BC
    t = time.time()
    norm = fit_normalizer(e0, list(demos.values()), grip_std_floor=a.grip_std_floor)
    data = concat(list(demos.values()))
    n = len(data["state"])
    perm = np.random.default_rng(a.seed).permutation(n)
    hold = perm[: max(1, n // 20)]
    train_idx = perm[max(1, n // 20):]
    tr = {k: v[train_idx] for k, v in data.items()}
    ho = {k: v[hold] for k, v in data.items()}
    key, k = jax.random.split(key)
    pol, hist = train_bc(net, pol0, norm, tr, a.bc_steps, a.bc_batch, a.bc_lr, k, target_std=a.target_std,
                         log_every=min(500, max(1, a.bc_steps // 4)), tag="[bc]", obs_noise=a.bc_obs_noise)
    bc_rows = [dict(stage="bc", **h) for h in hist]
    ho_mse = bc_heldout_mse(net, pol, norm, ho)
    print(f"[v04] BC held-out mse {ho_mse['mse']:.4f} per dim {ho_mse['mse_per_dim']}")
    bc_params = (norm, pol, val0)
    save("bc", bc_params)
    stage("bc_train", t)
    eval_all("bc", bc_params)

    # ------------------------------------------------------------------ 3. DAgger
    dagger_log = dict(bc_heldout=ho_mse, iterations=[])
    agg = [tr]
    for i in range(a.dagger_iters):
        t = time.time()
        beta = a.dagger_beta * 0.5 ** i
        it_log = dict(iteration=i + 1, beta=beta, rollouts={})
        for c in a.bc_conds.split(","):
            key, k = jax.random.split(key)
            ds, summ = collect(envs[c], make_policy, (norm, pol, val0), a.dagger_episodes, a.demo_batch, k, beta, L,
                               collect_fn=cfn(c), tag=f"[dagger {i + 1} {c}]", noise=a.demo_noise)
            agg.append(ds)
            it_log["rollouts"][c] = summ
        data = concat(agg)
        key, k = jax.random.split(key)
        pol, hist = train_bc(net, pol, norm, data, a.dagger_steps, a.bc_batch, a.bc_lr * 0.5, k,
                             target_std=a.target_std, log_every=min(500, max(1, a.dagger_steps // 4)),
                             tag=f"[dagger {i + 1}]", obs_noise=a.bc_obs_noise)
        bc_rows += [dict(stage=f"dagger{i + 1}", **h) for h in hist]
        it_log["heldout_demo_mse"] = bc_heldout_mse(net, pol, norm, ho)["mse"]
        it_log["dataset_steps"] = int(len(data["state"]))
        dagger_log["iterations"].append(it_log)
        (out / "dagger.json").write_text(json.dumps(dagger_log, indent=1))
        stage(f"dagger_{i + 1}", t)
    del agg, data
    with open(out / "bc_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bc_rows[0].keys())); w.writeheader(); w.writerows(bc_rows)
    dagger_params = (norm, pol, val0)
    save("bc_dagger", dagger_params)
    if a.dagger_iters:
        eval_all("bc_dagger", dagger_params)
    del demos
    collect_fns.clear()
    if low_mem:
        jax.clear_caches()

    # ------------------------------------------------------------------ 4. PPO fine-tune
    params = dagger_params
    ft_rows = []
    fcsv = open(out / "ft_metrics.csv", "w", newline="")
    writer = None
    phases = [(x.split(":")[0], float(x.split(":")[1])) for x in a.ft_phases.split(",") if x]
    for pi, (c, minutes) in enumerate(phases):
        t = time.time()
        remaining = a.total_hours * 3600 - (time.time() - T0) - a.reserve_minutes * 60 \
            - 60 * sum(m for _, m in phases[pi + 1:]) * 0.5
        budget = min(minutes * 60, max(60.0, remaining)) if not a.smoke else None
        fc = FTConfig(num_envs=a.num_envs, unroll_length=a.unroll_length, num_minibatches=a.num_minibatches,
                      num_updates_per_batch=a.updates_per_batch, learning_rate=a.lr, value_learning_rate=a.value_lr,
                      entropy_cost=a.entropy_cost, kl_coef=a.kl_coef, kl_decay_frac=a.kl_decay_frac,
                      critic_warmup_iters=a.critic_warmup_iters if pi == 0 else max(1, a.critic_warmup_iters // 4),
                      num_eval_envs=a.ft_eval_episodes, episode_length=L, seed=a.seed + pi,
                      iters_per_log=1 if a.smoke else 10, eval_every_iters=2,
                      eval_every_minutes=0.0 if a.smoke else a.ft_eval_minutes)
        print(f"[v04] PPO fine-tune {c}: budget {budget if budget is None else round(budget / 60, 1)} min, "
              f"{fc.to_json()}")

        def progress(row, _c=c):
            nonlocal writer
            row = dict(phase=_c, **row)
            ft_rows.append(row)
            if writer is None:
                keys_ = sorted({k for r in ft_rows for k in r}, key=lambda k: (k != "phase", k))
                writer = csv.DictWriter(fcsv, fieldnames=keys_ + ["eval/coverage", "eval/success",
                                                                  "eval/safety_term", "eval/grasp_frac",
                                                                  "eval/return_v02"], extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row); fcsv.flush()

        total_iters = 4 if a.smoke else 10 ** 7
        params, _ = ppo_finetune(envs[c], net, make_policy, params, fc, total_iters, log=print,
                                 time_budget_s=budget, progress=progress,
                                 checkpoint=lambda p_, it_, _c=c: save(f"ft_{_c}_latest", p_))
        save(f"ft_{c}", params)
        stage(f"ppo_{c}", t)
        if low_mem:                                 # on a GPU host keep compiled evaluators (recompiles cost minutes)
            jax.clear_caches()
            clear_evaluators()
        eval_all(f"ppo_{c}", params, record_cond=None)
    fcsv.close()

    # ------------------------------------------------------------------ 5. final table + video
    t = time.time()
    final_label = f"ppo_{phases[-1][0]}" if phases else ("bc_dagger" if a.dagger_iters else "bc")
    evals["final"] = evals[final_label]
    roll = None
    if not a.no_render and a.render_cond in envs:
        from hera.mjx.evaluation import record_rollout
        roll = record_rollout(envs[a.render_cond], make_policy, params, jax.random.PRNGKey(10_000), L, True)
    md = [f"HERA v0.4 results ({a.eval_episodes} episodes per cell, same reset states for every policy; v0.2 "
          f"success metric). 'final' = {final_label}.", "", TABLE_HEADER]
    for label, rows in evals.items():
        if label == "final":
            continue
        for c, r in rows.items():
            for mode in ("deterministic", "stochastic"):
                md.append(table_row(f"{label} / {c} / {mode[:3]}", r[mode]))
    md += ["", "Teacher (scripted, privileged, in MJX; demo episodes, own reset states):", "",
           "| condition | episodes | success | coverage % | safety terms | grasp established |", "|---|---|---|---|---|---|"]
    for c, s in demo_summary.items():
        md.append(f"| {c} | {s['episodes']} | {s['success']}/{s['episodes']} | {100 * s['coverage_mean']:.1f} ± "
                  f"{100 * s['coverage_std']:.1f} | {s['safety_terminations']} | {s['teacher_grasp_established']:.2f} |")
    md += ["", "Stage wall times (s): " + json.dumps(stages)]
    (out / "final_eval.md").write_text("\n".join(md) + "\n")
    (out / "final_eval.json").write_text(json.dumps(dict(final=evals["final"], label=final_label,
                                                         teacher=demo_summary, stages=stages), indent=1))
    if roll is not None and not a.no_render:
        try:
            from hera.mjx.train import render_rollout
            pth = render_rollout(a.render_cond, roll, str(out / f"eval_rollout_{a.render_cond}.mp4"),
                                 style=a.render_style)
            print(f"[v04] rendered {pth}")
        except Exception as e:                      # rendering is optional (needs offscreen GL)
            print(f"[v04] rendering skipped: {e!r}")
    stage("final_eval_render", t)
    print("\n".join(md))
    print(f"[v04] done in {(time.time() - T0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
