"""HERA v0.4 evaluation: the final eval IS brax's own evaluator, on exactly the stack PPO trains on.

The v0.3 discrepancy (README "v0.3 results"): the in-training eval read ~100 % coverage on A with no safety stops,
the final eval 64.6 % with 10/10 safety stops. Diagnosis (scripts/diag_eval_parity.py,
results/v0.4_eval_parity_diag.json): on identical params and reset keys the v0.3 ``evaluate`` loop reproduces brax's
in-training evaluator, so the rollout math was not the bug. The bug was what was being compared:
``final_eval`` scored only the LAST curriculum policy (after C_rand) on every condition, so its "A" row was the
C_rand policy on a pinned plate, not the A-phase policy behind the ~100 % in-training number; it also used a
different episode sample (10 seeds vs brax's 128 eval envs), reported deterministic actions only, and was a second
hand-written harness that no test tied to brax's.

v0.4:
  * scoring uses ``brax.training.acting.Evaluator`` itself (per-episode metrics via ``aggregate_episodes=False``)
    on ``envs.training.wrap`` (Vmap + Episode + AutoReset + EvalWrapper), with the same episode length, params tuple
    (normalizer, policy, value) and ``make_policy`` as training, and a fixed key so every policy sees the same
    reset states;
  * every policy is reported on every condition, deterministic (tanh of the mean) AND stochastic (what PPO trained);
  * the v0.2 success metric is unchanged (computed in the env: coverage >= 90 %, plate stable all episode, no safety
    violation, both arms in a valid final state, read at the last step);
  * ``tests/test_eval_parity.py``: after a tiny brax PPO run, evaluate_policy on the reconstructed in-training key
    reproduces the in-training ``eval/episode_*`` metrics.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np


def wrap_like_brax_eval(env, episode_length: int, action_repeat: int = 1):
    """The env exactly as brax PPO's evaluator sees it (minus the batch size, which comes from the reset keys)."""
    from brax import envs
    return envs.training.EvalWrapper(envs.training.wrap(env, episode_length=episode_length,
                                                        action_repeat=action_repeat))


def brax_eval_keys(key, num_eval_envs: int):
    """The reset keys brax's Evaluator.run_evaluation derives from its key (for reproducing an in-training eval)."""
    key, unroll_key = jax.random.split(key)
    return jax.random.split(unroll_key, num_eval_envs), unroll_key


def summarize(episode_metrics, episode_steps, seeds=None, violations=None):
    """Per-episode records + aggregate from EvalWrapper-accumulated metrics (sums over the live part of an episode;
    the *_final metrics and violation_code are non-zero only on the last step, so their sums are last-step values).
    episode_steps may be None (brax's Evaluator only reports the mean length)."""
    from hera.mjx.env import HeraMJXEnv
    violations = violations or HeraMJXEnv.VIOLATIONS
    m = {k: np.asarray(v, dtype=np.float64) for k, v in jax.device_get(episode_metrics).items()}
    n = len(m["coverage_final"])
    steps = None if episode_steps is None else np.asarray(jax.device_get(episode_steps))
    seeds = list(range(n)) if seeds is None else list(seeds)
    ret_v02 = m["r_clean"] + m["r_stability"] + m["r_energy"] + m["r_safety"]
    per = []
    for i in range(n):
        vc = int(round(m["violation_code"][i]))
        per.append(dict(seed=int(seeds[i]), coverage=float(m["coverage_final"][i]),
                        success=bool(m["success_final"][i] > 0.5), success_any=bool(m["success_first"][i] > 0.5),
                        safety_violation=violations[vc] if 0 <= vc < len(violations) else f"code{vc}",
                        safety_term=bool(m["safety_term"][i] > 0.5),
                        steps=None if steps is None else int(steps[i]),
                        max_drift_mm=float(m["plate_drift_mm"][i]), max_yaw_deg=float(m["plate_yaw_deg"][i]),
                        final_state_ok=bool(m["final_state_ok"][i] > 0.5), grasp_frac=float(m["grasp_frac"][i]),
                        sponge_contact_frac=float(m["sponge_contact_frac"][i]),
                        return_v02=float(ret_v02[i]), return_train=float(m["reward"][i])))
    cov = np.array([p["coverage"] for p in per])
    agg = dict(n=n, success=int(sum(p["success"] for p in per)),
               success_any=int(sum(p["success_any"] for p in per)),
               coverage_mean=float(cov.mean()), coverage_std=float(cov.std()),
               safety_terminations=int(sum(p["safety_term"] for p in per)),
               final_state_ok=int(sum(p["final_state_ok"] for p in per)),
               max_drift_mm_mean=float(np.mean([p["max_drift_mm"] for p in per])),
               grasp_frac_mean=float(np.mean([p["grasp_frac"] for p in per])),
               return_v02_mean=float(ret_v02.mean()),
               return_train_mean=float(np.mean(m["reward"])),
               violations={v: int(sum(p["safety_violation"] == v for p in per)) for v in
                           sorted({p["safety_violation"] for p in per if p["safety_violation"]})})
    if steps is not None:
        agg["episode_steps_mean"] = float(steps.mean())
    return dict(aggregate=agg, per_seed=per)


_EVALUATORS = {}


def get_evaluator(env, make_policy, num_eval_envs: int, episode_length: int, deterministic: bool, key):
    """brax.training.acting.Evaluator on brax's training wrapper stack (the exact object ppo.train evaluates with),
    cached per (env, make_policy, n, length, mode) so its jitted unroll compiles once and is reused across params."""
    from brax import envs as benvs
    from brax.training import acting
    ck = (id(env), id(make_policy), num_eval_envs, episode_length, bool(deterministic))
    if ck not in _EVALUATORS:
        wenv = benvs.training.wrap(env, episode_length=episode_length, action_repeat=1)
        pf = lambda p, _d=bool(deterministic): make_policy(p, deterministic=_d)
        _EVALUATORS[ck] = (acting.Evaluator(wenv, pf, num_eval_envs=num_eval_envs, episode_length=episode_length,
                                            action_repeat=1, key=key), env, make_policy)
    return _EVALUATORS[ck][0]


def clear_evaluators():
    _EVALUATORS.clear()


def evaluate_policy(env, make_policy, params, num_episodes: int = 10, key=None, deterministic=True,
                    episode_length=None, record: bool = False, seed: int = 0):
    """v0.4 final eval: brax's own Evaluator (per-episode metrics, aggregate_episodes=False) on the training wrapper
    stack, with a fixed key so every policy is scored on the same reset states. Returns (results, rollout|None).
    The optional recorded rollout (for the mp4) is a separate replay pass of episode 0 (see record_rollout)."""
    L = int(episode_length or env.episode_length)
    key = jax.random.PRNGKey(10_000 + seed) if key is None else key
    ev = get_evaluator(env, make_policy, num_episodes, L, deterministic, key)
    ev._key = key                                     # same reset keys for every call (Evaluator advances it)
    m = ev.run_evaluation(params, {}, aggregate_episodes=False)
    em = {k[len("eval/episode_"):]: v for k, v in m.items()
          if k.startswith("eval/episode_") and not k.endswith("_std")}
    res = summarize(em, None)
    res["aggregate"]["episode_steps_mean"] = float(m["eval/avg_episode_length"])
    res["deterministic"] = bool(deterministic)
    res["eval_key_seed"] = int(seed)
    rollout = record_rollout(env, make_policy, params, key, L, deterministic) if record else None
    return res, rollout


def record_rollout(env, make_policy, params, key, episode_length, deterministic=True, record_env: int = 0):
    """Replays episode `record_env` of an evaluation (same reset key) and records qpos + cleanliness for rendering.
    A separately compiled program: contact-rich rollouts can diverge numerically from the scoring pass, so the
    video is illustrative; the numbers come from evaluate_policy."""
    from brax.training import acting
    reset_keys, unroll_key = brax_eval_keys(key, record_env + 1)
    eenv = wrap_like_brax_eval(env, episode_length)
    policy = make_policy(params, deterministic=deterministic)

    @jax.jit
    def run(rk, pk):
        s0 = eenv.reset(rk)

        def f(carry, _):
            state, k = carry
            k, nk = jax.random.split(k)
            active = state.info["eval_metrics"].active_episodes[record_env]   # read first: EvalWrapper.step
            ns, _ = acting.actor_step(eenv, state, policy, k)                 # deletes it from the input's info
            hs = ns.pipeline_state
            return (ns, nk), (hs.data.qpos[record_env], hs.c[record_env], active)

        (sT, _), out = jax.lax.scan(f, (s0, pk), (), length=episode_length)
        return out, sT.info["eval_metrics"].episode_steps[record_env]

    (qpos, c, active), steps = run(reset_keys, unroll_key)
    return dict(qpos=np.asarray(qpos), c=np.asarray(c), steps=int(steps))


def evaluate_both(env, make_policy, params, num_episodes=10, episode_length=None, record=False, seed=0):
    """Deterministic and stochastic results on the same reset keys."""
    det, roll = evaluate_policy(env, make_policy, params, num_episodes, deterministic=True,
                                episode_length=episode_length, record=record, seed=seed)
    sto, _ = evaluate_policy(env, make_policy, params, num_episodes, deterministic=False,
                             episode_length=episode_length, seed=seed)
    return dict(deterministic=det, stochastic=sto), roll


def table_row(label, res):
    a = res["aggregate"]
    v = ",".join(f"{k}:{n}" for k, n in a["violations"].items()) or "-"
    return (f"| {label} | {a['success']}/{a['n']} | {a['success_any']}/{a['n']} | "
            f"{100 * a['coverage_mean']:.1f} ± {100 * a['coverage_std']:.1f} | {a['safety_terminations']} ({v}) | "
            f"{a['final_state_ok']} | {a['max_drift_mm_mean']:.1f} | {a['grasp_frac_mean']:.2f} | "
            f"{a['return_v02_mean']:.2f} |")


TABLE_HEADER = ("| policy / condition / mode | success (v0.2) | success any step | coverage % | safety terms | "
                "final state ok | max drift mm | grasp frac | v0.2 return |\n|---|---|---|---|---|---|---|---|---|")


def brax_ppo_evaluator_key(seed: int, eval_index: int, process_id: int = 0):
    """The Evaluator key state right before the eval_index-th in-training evaluation of
    brax.training.agents.ppo.train (0 = the initial eval at step 0 when num_evals > 1), brax 0.14's key schedule.
    evaluate_policy(..., key=this, num_episodes=num_eval_envs) then scores exactly the episodes brax scored."""
    key = jax.random.PRNGKey(seed)
    _, local_key = jax.random.split(key)
    local_key = jax.random.fold_in(local_key, process_id)
    _, _, k = jax.random.split(local_key, 3)
    for _ in range(eval_index):
        k, _ = jax.random.split(k)
    return k
