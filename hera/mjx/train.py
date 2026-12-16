"""HERA v0.3: PPO curriculum on MJX with Brax (state-only actor, asymmetric critic).

Phases (each warm-starts from the previous phase's normalizer, policy and value params):
  1. A       pinned plate (condition A)
  2. C       free plate, the left arm must learn to grip it (condition C)
  3. C_rand  condition C + plate_randomized (pose, mass, friction, initial dirt)

Each phase is sized to a wall-clock budget: a short throughput benchmark measures env steps/s on the device, the
phase's num_timesteps is set from it, and a time guard stops a phase that runs over (keeping its latest params).
Outputs (out_dir): metrics.csv, run_config.json, <phase>/params_<step>.pkl (+ Brax/orbax checkpoints),
eval_<phase>.json, final_eval.{json,md}, and optionally eval_rollout_<cond>.mp4.

The evaluation success metric is v0.2's, unchanged: coverage >= 90 % AND plate within tolerance for the whole
episode AND no safety violation AND both arms in a valid final state, read at the end of a full episode.
Shaping terms only change the training reward; their weights are logged in run_config.json.
"""
from __future__ import annotations

import csv
import dataclasses
import functools
import json
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from hera.mjx import compat  # noqa: F401  (jax.device_put_replicated shim for Brax)
from hera.mjx.env import HeraMJXEnv, Shaping

ROOT = Path(__file__).resolve().parents[2]
CONDITION_CONFIGS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
                     "C_rand": "configs/condition_C_randomized.json"}
CSV_FIELDS = ["phase", "step", "wall_s", "phase_wall_s", "sps", "return", "coverage", "success", "success_any",
              "safety_term", "plate_drift_mm", "plate_yaw_deg", "grasp_frac", "sponge_contact_frac",
              "final_state_ok", "r_clean", "r_stability", "r_energy", "r_safety", "s_reach", "s_grasp",
              "s_contact", "s_clear", "s_success", "episode_length"]


@dataclass
class PhaseSpec:
    name: str
    minutes: float          # wall-clock budget for training this phase
    max_timesteps: int      # hard cap on env steps


@dataclass
class TrainConfig:
    out_dir: str = "runs/hera_v03"
    phases: list = field(default_factory=lambda: [
        PhaseSpec("A", 30, 60_000_000), PhaseSpec("C", 65, 120_000_000), PhaseSpec("C_rand", 45, 80_000_000)])
    num_envs: int = 2048
    episode_length: int = 600
    unroll_length: int = 10
    batch_size: int = 512
    num_minibatches: int = 32
    num_updates_per_batch: int = 4
    learning_rate: float = 3e-4
    entropy_cost: float = 5e-3
    discounting: float = 0.99
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.2
    max_grad_norm: float = 1.0
    reward_scaling: float = 1.0
    policy_hidden: tuple = (256, 256, 128)
    value_hidden: tuple = (512, 256, 256)
    init_noise_std: float = 0.6
    num_eval_envs: int = 128
    eval_every_minutes: float = 8.0     # sets num_evals (also the checkpoint cadence)
    final_eval_seeds: int = 10
    seed: int = 0
    ppo_overhead: float = 0.7           # fraction of raw env throughput PPO reaches (network + SGD cost)
    shaping: Shaping = field(default_factory=Shaping)
    mjx_iterations: int = 8
    mjx_ls_iterations: int = 8
    render: bool = True
    render_condition: str = "C"
    render_style: str = "showcase"
    init_params: str | None = None      # warm-start the first phase from a params_*.pkl (resume a curriculum)
    skip_final_eval: bool = False       # per-phase evals still run
    max_devices: int = 1                # 1 = single GPU (the multi-device pmap path with the compat shim is untested)
    smoke: bool = False                 # tiny CPU end-to-end run: proves the code path, not learning

    def to_json(self):
        d = dataclasses.asdict(self)
        d["shaping"] = self.shaping.as_dict()
        return d


class _StopPhase(Exception):
    pass


def make_env(cond: str, tc: TrainConfig, shaping=True) -> HeraMJXEnv:
    return HeraMJXEnv(str(ROOT / CONDITION_CONFIGS[cond]), shaping=tc.shaping if shaping else None,
                      episode_length=tc.episode_length, iterations=tc.mjx_iterations,
                      ls_iterations=tc.mjx_ls_iterations)


def benchmark_sps(env: HeraMJXEnv, num_envs: int, steps: int = 20) -> float:
    """Raw env steps/s for a vmapped, jitted step at num_envs (after compile)."""
    keys = jax.random.split(jax.random.PRNGKey(123), num_envs)
    reset = jax.jit(jax.vmap(env.reset))
    s = reset(keys)

    @jax.jit
    def roll(s, k):
        def body(c, kk):
            a = jax.random.uniform(kk, (num_envs, env.action_size), minval=-0.3, maxval=0.3)
            return jax.vmap(env.step)(c, a), ()
        s, _ = jax.lax.scan(body, s, jax.random.split(k, steps))
        return s

    s = roll(s, jax.random.PRNGKey(0)); jax.block_until_ready(s.reward)
    t = time.time()
    s = roll(s, jax.random.PRNGKey(1)); jax.block_until_ready(s.reward)
    return num_envs * steps / (time.time() - t)


def evaluate(env: HeraMJXEnv, make_policy, params, seeds, record_env: int | None = 0):
    """Deterministic policy, one full episode per seed (vmapped). Returns per-seed results (+ a recorded rollout).
    v0.2 semantics: a safety violation ends the episode (failure); otherwise success is read at the last step."""
    policy = make_policy(params, deterministic=True)
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray([10_000 + s for s in seeds]))
    n = len(seeds)
    T = env.episode_length

    @jax.jit
    def run(keys):
        s0 = jax.vmap(env.reset)(keys)
        hs0 = s0.pipeline_state
        init = dict(done=jp.zeros(n, bool), cov=jp.mean(hs0.c, -1), success=jp.zeros(n, bool),
                    success_any=jp.zeros(n, bool), vcode=jp.zeros(n, jp.int32), steps=jp.zeros(n, jp.int32),
                    drift=jp.zeros(n), yaw=jp.zeros(n), fs_ok=jp.zeros(n, bool), grasp=jp.zeros(n),
                    ret=jp.zeros(n))

        def body(carry, k):
            s, r = carry
            act, _ = policy(s.obs, k)
            ns = jax.vmap(env.step)(s, act)
            live = ~r["done"]
            hs = ns.pipeline_state
            m = ns.metrics
            last = (ns.done > 0) | (hs.steps >= T)
            upd = lambda new, old: jp.where(live, new, old)
            r2 = dict(done=r["done"] | (live & last),
                      cov=upd(jp.mean(hs.c, -1), r["cov"]),
                      success=upd(m["success_final"] > 0, r["success"]) if True else None,
                      success_any=r["success_any"] | (live & (m["success_first"] > 0)),
                      vcode=upd(m["violation_code"].astype(jp.int32), r["vcode"]),
                      steps=upd(hs.steps, r["steps"]),
                      drift=upd(hs.max_disp_pos, r["drift"]), yaw=upd(hs.max_disp_yaw, r["yaw"]),
                      fs_ok=upd(m["final_state_ok"] > 0, r["fs_ok"]),
                      grasp=r["grasp"] + live * m["grasp_frac"],
                      ret=r["ret"] + live * ns.reward)
            ns = jax.tree.map(lambda a, b: jp.where(live.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), ns, s)
            rec = (hs.data.qpos[record_env or 0], hs.c[record_env or 0])
            return (ns, r2), rec

        (_, r), rec = jax.lax.scan(body, (s0, init), jax.random.split(jax.random.PRNGKey(7), T))
        return r, rec

    r, (qpos_traj, c_traj) = run(keys)
    r = jax.device_get(r)
    per = []
    for i, sd in enumerate(seeds):
        per.append(dict(seed=int(sd), coverage=float(r["cov"][i]), success=bool(r["success"][i]),
                        success_any=bool(r["success_any"][i]),
                        safety_violation=HeraMJXEnv.VIOLATIONS[int(r["vcode"][i])],
                        steps=int(r["steps"][i]), max_drift_mm=1000 * float(r["drift"][i]),
                        max_yaw_deg=float(np.degrees(r["yaw"][i])), final_state_ok=bool(r["fs_ok"][i]),
                        grasp_frac=float(r["grasp"][i]), episode_return=float(r["ret"][i])))
    agg = dict(n=n, success=sum(p["success"] for p in per), success_any=sum(p["success_any"] for p in per),
               coverage_mean=float(np.mean([p["coverage"] for p in per])),
               coverage_std=float(np.std([p["coverage"] for p in per])),
               safety_terminations=sum(bool(p["safety_violation"]) for p in per),
               max_drift_mm_mean=float(np.mean([p["max_drift_mm"] for p in per])),
               return_mean=float(np.mean([p["episode_return"] for p in per])))
    rollout = dict(qpos=np.asarray(qpos_traj), c=np.asarray(c_traj), steps=per[record_env or 0]["steps"])
    return dict(aggregate=agg, per_seed=per), rollout


def render_rollout(cond: str, rollout: dict, out_path: str, style: str = "showcase", camera: str | None = None,
                   every: int = 2) -> str:
    """Replays an MJX rollout's qpos/cleanliness in the CPU model (same qpos layout) and writes an mp4."""
    import imageio.v2 as imageio
    import mujoco
    from hera.envs.plate_clean_env import HERADualArmPlateCleanEnv
    kw = dict(visual_style=style) if style == "showcase" else {}
    cam = camera or ("hera_cinematic" if style == "showcase" else "hera_view")
    env = HERADualArmPlateCleanEnv(config=str(ROOT / CONDITION_CONFIGS[cond]), render_mode="rgb_array",
                                   render_camera=cam, **kw)
    env.reset(seed=0)
    u = env
    n = int(rollout["steps"])
    w = imageio.get_writer(out_path, fps=int(round(1 / u.cfg.control_dt / every)), codec="libx264",
                           ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "23"])
    for t in range(0, n, every):
        u.data.qpos[:] = rollout["qpos"][t]
        u.data.qvel[:] = 0
        mujoco.mj_forward(u.model, u.data)
        u.c = np.asarray(rollout["c"][t], float)
        if style == "showcase":
            u._c_disp = u.c.copy(); u._update_grime_display()
        else:
            u._recolor()
        w.append_data(env.render())
    w.close()
    env.close()
    return out_path


def _row(phase, step, metrics, t_start, t_phase):
    g = lambda k: float(metrics.get(f"eval/episode_{k}", np.nan))
    return {"phase": phase, "step": int(step), "wall_s": round(time.time() - t_start, 1),
            "phase_wall_s": round(time.time() - t_phase, 1), "sps": float(metrics.get("training/sps", np.nan)),
            "return": float(metrics.get("eval/episode_reward", np.nan)), "coverage": g("coverage_final"),
            "success": g("success_final"), "success_any": g("success_first"), "safety_term": g("safety_term"),
            "plate_drift_mm": g("plate_drift_mm"), "plate_yaw_deg": g("plate_yaw_deg"),
            "grasp_frac": g("grasp_frac"), "sponge_contact_frac": g("sponge_contact_frac"),
            "final_state_ok": g("final_state_ok"), "r_clean": g("r_clean"), "r_stability": g("r_stability"),
            "r_energy": g("r_energy"), "r_safety": g("r_safety"), "s_reach": g("s_reach"), "s_grasp": g("s_grasp"),
            "s_contact": g("s_contact"), "s_clear": g("s_clear"), "s_success": g("s_success"),
            "episode_length": float(metrics.get("eval/avg_episode_length", np.nan))}


def _free_memory():
    import gc
    jax.clear_caches()
    gc.collect()


def _save_params(path: Path, params):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(jax.device_get(params), f)


def load_params(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def make_network_factory(tc: TrainConfig):
    from brax.training.agents.ppo import networks as ppo_networks
    return functools.partial(ppo_networks.make_ppo_networks, policy_obs_key="state",
                             value_obs_key="privileged_state", policy_hidden_layer_sizes=tuple(tc.policy_hidden),
                             value_hidden_layer_sizes=tuple(tc.value_hidden), init_noise_std=tc.init_noise_std)


def train_curriculum(tc: TrainConfig, log=print):
    from brax.training.agents.ppo import train as ppo

    out = Path(tc.out_dir); out.mkdir(parents=True, exist_ok=True)
    devices = jax.devices()
    log(f"[hera] jax {jax.__version__} backend={jax.default_backend()} devices={devices}")
    run_cfg = tc.to_json()
    run_cfg.update(jax_version=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in devices])
    csv_path = out / "metrics.csv"
    new_csv = not csv_path.exists()
    fcsv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
    if new_csv:
        writer.writeheader(); fcsv.flush()
    t_start = time.time()
    params = load_params(tc.init_params) if tc.init_params else None
    if params is not None:
        log(f"[hera] warm start from {tc.init_params}")
    network_factory = make_network_factory(tc)
    phase_reports = []
    make_policy = None
    for spec in tc.phases:
        spec = spec if isinstance(spec, PhaseSpec) else PhaseSpec(**spec)
        env = make_env(spec.name, tc)
        t_phase = time.time()
        sps = benchmark_sps(env, tc.num_envs, steps=4 if tc.smoke else 20)
        env_steps_per_iter = tc.batch_size * tc.unroll_length * tc.num_minibatches
        budget = int(sps * tc.ppo_overhead * spec.minutes * 60)
        num_timesteps = max(env_steps_per_iter, min(spec.max_timesteps, budget))
        num_evals = max(2, int(round(spec.minutes / tc.eval_every_minutes)) + 1)
        log(f"[hera] phase {spec.name}: raw env sps {sps:,.0f} at {tc.num_envs} envs -> num_timesteps "
            f"{num_timesteps:,} (budget {spec.minutes} min, cap {spec.max_timesteps:,}), num_evals {num_evals}")
        latest = {}
        pdir = out / spec.name

        def policy_params_fn(step, mk, p, _pdir=pdir, _latest=latest):
            _latest["params"], _latest["step"], _latest["make_policy"] = p, step, mk
            _save_params(_pdir / f"params_{int(step):012d}.pkl", p)

        def progress_fn(step, metrics, _name=spec.name, _t=t_phase, _spec=spec):
            row = _row(_name, step, metrics, t_start, _t)
            writer.writerow(row); fcsv.flush()
            log(f"[hera] {_name} step {int(step):>11,} | ret {row['return']:8.3f} | cov {row['coverage']:.3f} | "
                f"succ {row['success']:.2f} | safety {row['safety_term']:.2f} | drift {row['plate_drift_mm']:6.1f} mm"
                f" | grasp {row['grasp_frac']:.2f} | sps {row['sps']:,.0f} | {row['phase_wall_s']:.0f}s")
            if time.time() - _t > _spec.minutes * 60 * 1.05 and not tc.smoke:
                raise _StopPhase()

        ckpt_dir = (pdir / "orbax").resolve()
        kwargs = dict(
            environment=env, num_timesteps=num_timesteps, episode_length=tc.episode_length, num_envs=tc.num_envs,
            learning_rate=tc.learning_rate, entropy_cost=tc.entropy_cost, discounting=tc.discounting,
            unroll_length=tc.unroll_length, batch_size=tc.batch_size, num_minibatches=tc.num_minibatches,
            num_updates_per_batch=tc.num_updates_per_batch, normalize_observations=True,
            reward_scaling=tc.reward_scaling, clipping_epsilon=tc.clipping_epsilon, gae_lambda=tc.gae_lambda,
            max_grad_norm=tc.max_grad_norm, bootstrap_on_timeout=False, network_factory=network_factory,
            seed=tc.seed, num_evals=num_evals, num_resets_per_eval=1, num_eval_envs=tc.num_eval_envs, deterministic_eval=True,
            progress_fn=progress_fn, policy_params_fn=policy_params_fn, restore_params=params,
            save_checkpoint_path=str(ckpt_dir), max_devices_per_host=tc.max_devices)
        stopped = False
        try:
            try:
                make_policy, params, _ = ppo.train(**kwargs)
            except _StopPhase:
                raise
            except Exception as e:                  # orbax checkpointing is optional; our pickles are the record
                if "checkpoint" in repr(e).lower() or "orbax" in repr(e).lower():
                    log(f"[hera] brax checkpointing failed ({e!r}); retrying without it (pickles still saved)")
                    kwargs["save_checkpoint_path"] = None
                    make_policy, params, _ = ppo.train(**kwargs)
                else:
                    raise
        except _StopPhase:
            stopped = True
            params, make_policy = latest["params"], latest["make_policy"]
            log(f"[hera] phase {spec.name}: time budget reached at step {latest['step']:,}; keeping latest params")
        _save_params(pdir / "params_final.pkl", params)
        # per-phase deterministic eval on its own condition (shaping off: v0.2 reward)
        ev_env = make_env(spec.name, tc, shaping=False)
        res, rollout = evaluate(ev_env, make_policy, params, list(range(tc.final_eval_seeds)))
        res.update(phase=spec.name, stopped_by_time=stopped, num_timesteps=num_timesteps, raw_env_sps=sps,
                   phase_wall_s=time.time() - t_phase)
        (out / f"eval_{spec.name}.json").write_text(json.dumps(res, indent=1))
        log(f"[hera] phase {spec.name} eval ({tc.final_eval_seeds} seeds, deterministic): {res['aggregate']}")
        phase_reports.append(res)
        run_cfg["phase_reports"] = [dict(phase=r["phase"], num_timesteps=r["num_timesteps"],
                                         raw_env_sps=r["raw_env_sps"], phase_wall_s=r["phase_wall_s"],
                                         stopped_by_time=r["stopped_by_time"]) for r in phase_reports]
        (out / "run_config.json").write_text(json.dumps(run_cfg, indent=1, default=str))
        del env, ev_env, rollout
        _free_memory()                              # compiled phase programs pile up otherwise (OOM on 8 GB hosts)
    fcsv.close()
    if tc.skip_final_eval:
        log(f"[hera] done (final eval skipped) in {(time.time() - t_start) / 60:.1f} min -> {out}")
        return {}

    # final eval: the final policy on every condition
    final = {}
    rollouts = {}
    for cond in CONDITION_CONFIGS:
        ev_env = make_env(cond, tc, shaping=False)
        res, rollout = evaluate(ev_env, make_policy, params, list(range(tc.final_eval_seeds)))
        final[cond] = res
        rollouts[cond] = rollout
        del ev_env
        _free_memory()
        log(f"[hera] final eval {cond}: {res['aggregate']}")
    (out / "final_eval.json").write_text(json.dumps(final, indent=1))
    md = ["| condition | success (v0.2) | success at any step | coverage % | safety terms | max drift mm | return |",
          "|---|---|---|---|---|---|---|"]
    for cond, r in final.items():
        a = r["aggregate"]
        md.append(f"| {cond} | {a['success']}/{a['n']} | {a['success_any']}/{a['n']} | "
                  f"{100 * a['coverage_mean']:.1f} ± {100 * a['coverage_std']:.1f} | {a['safety_terminations']} | "
                  f"{a['max_drift_mm_mean']:.1f} | {a['return_mean']:.2f} |")
    (out / "final_eval.md").write_text("\n".join(md) + "\n")
    log("\n".join(md))
    np.savez_compressed(out / "eval_rollouts.npz", **{f"{k}_{kk}": v for k, r in rollouts.items()
                                                     for kk, v in r.items()})
    if tc.render:
        try:
            p = render_rollout(tc.render_condition, rollouts[tc.render_condition],
                               str(out / f"eval_rollout_{tc.render_condition}.mp4"), style=tc.render_style)
            log(f"[hera] rendered {p}")
        except Exception as e:                      # rendering is optional (needs offscreen GL)
            log(f"[hera] rendering skipped: {e!r}")
    log(f"[hera] done in {(time.time() - t_start) / 60:.1f} min -> {out}")
    return final
