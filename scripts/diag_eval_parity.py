"""v0.4 eval-parity diagnosis: same params, three harnesses.

  (1) the metric brax PPO logged in-training (progress_fn, eval index 1 = after training),
  (2) hera.mjx.evaluation.evaluate_policy on the reconstructed in-training reset keys (v0.4 final eval),
  (3) the v0.3 train.evaluate loop on the same reset keys (old final eval),
plus the v0.3 "final eval" design flaw: a different policy (last curriculum phase) scored on every condition.

CPU, tiny: proves (or disproves) harness parity, says nothing about learning.
  python scripts/diag_eval_parity.py --cond A --out results/v0.4_eval_parity_diag.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from hera.mjx import compat  # noqa: E402,F401
from hera.mjx.evaluation import brax_eval_keys, brax_ppo_evaluator_key, evaluate_policy  # noqa: E402
from hera.mjx.train import TrainConfig, make_env, make_network_factory  # noqa: E402


def old_eval_with_keys(env, make_policy, params, keys):
    """v0.3 train.evaluate's rollout loop, verbatim except that it takes reset keys instead of seeds."""
    policy = make_policy(params, deterministic=True)
    n, T = keys.shape[0], env.episode_length

    @jax.jit
    def run(keys):
        s0 = jax.vmap(env.reset)(keys)
        hs0 = s0.pipeline_state
        init = dict(done=jp.zeros(n, bool), cov=jp.mean(hs0.c, -1), success=jp.zeros(n, bool),
                    vcode=jp.zeros(n, jp.int32), steps=jp.zeros(n, jp.int32))

        def body(carry, k):
            s, r = carry
            act, _ = policy(s.obs, k)
            ns = jax.vmap(env.step)(s, act)
            live = ~r["done"]
            hs, m = ns.pipeline_state, ns.metrics
            last = (ns.done > 0) | (hs.steps >= T)
            upd = lambda new, old: jp.where(live, new, old)
            r2 = dict(done=r["done"] | (live & last), cov=upd(jp.mean(hs.c, -1), r["cov"]),
                      success=upd(m["success_final"] > 0, r["success"]),
                      vcode=upd(m["violation_code"].astype(jp.int32), r["vcode"]), steps=upd(hs.steps, r["steps"]))
            ns = jax.tree.map(lambda a, b: jp.where(live.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), ns, s)
            return (ns, r2), ()

        (_, r), _ = jax.lax.scan(body, (s0, init), jax.random.split(jax.random.PRNGKey(7), T))
        return r

    r = jax.device_get(run(keys))
    return dict(coverage_mean=float(np.mean(r["cov"])), success=int(np.sum(r["success"])),
                safety_terminations=int(np.sum(r["vcode"] > 0)), steps_mean=float(np.mean(r["steps"])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cond", default="A")
    p.add_argument("--episode-length", type=int, default=30)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-eval-envs", type=int, default=8)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    from brax.training.agents.ppo import train as ppo
    t0 = time.time()
    tc = TrainConfig(episode_length=a.episode_length, policy_hidden=(32, 32), value_hidden=(32, 32))
    env = make_env(a.cond, tc)
    logged, saved = [], []
    seed = 3
    cache = Path(f"/tmp/hera_diag_{a.cond}_{a.episode_length}.pkl")
    import pickle
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics
    if cache.exists():
        params, logged = pickle.loads(cache.read_bytes())
        net = make_network_factory(tc)(env.observation_size, env.action_size,
                                       preprocess_observations_fn=running_statistics.normalize)
        make_policy = ppo_networks.make_inference_fn(net)
    else:
      make_policy, params, _ = ppo.train(
        environment=env, num_timesteps=a.num_envs * 5 * 4 * 2, episode_length=a.episode_length,
        num_envs=a.num_envs, unroll_length=5, batch_size=a.num_envs, num_minibatches=4, num_updates_per_batch=1,
        normalize_observations=True, network_factory=make_network_factory(tc), seed=seed, num_evals=2,
        num_eval_envs=a.num_eval_envs, deterministic_eval=True, learning_rate=3e-3,
        progress_fn=lambda s, m: logged.append((int(s), {k: float(v) for k, v in m.items()})),
        policy_params_fn=lambda s, mk, pr: saved.append((int(s), pr)))
      cache.write_bytes(pickle.dumps((jax.device_get(params), logged)))
    print(f"[diag] trained in {time.time() - t0:.0f}s; logged evals at steps {[s for s, _ in logged]}", flush=True)
    step, intrain = logged[-1]
    ek = brax_ppo_evaluator_key(seed, len(logged) - 1)
    keys, _ = brax_eval_keys(ek, a.num_eval_envs)
    new, _ = evaluate_policy(env, make_policy, params, a.num_eval_envs, key=ek, deterministic=True,
                             episode_length=a.episode_length)
    eval_env = make_env(a.cond, tc, shaping=False)
    old = old_eval_with_keys(eval_env, make_policy, params, keys)
    na = new["aggregate"]
    out = dict(
        condition=a.cond, episode_length=a.episode_length, step=step,
        in_training=dict(coverage=intrain["eval/episode_coverage_final"],
                         safety_term=intrain["eval/episode_safety_term"],
                         success=intrain["eval/episode_success_final"], reward=intrain["eval/episode_reward"],
                         avg_len=intrain["eval/avg_episode_length"]),
        v04_final_eval=dict(coverage=na["coverage_mean"], safety_term=na["safety_terminations"] / na["n"],
                            success=na["success"] / na["n"],
                            reward=float(np.mean([q["return_train"] for q in new["per_seed"]])),
                            avg_len=na["episode_steps_mean"]),
        v04_reward_exact=bool(abs(float(np.mean([q["return_train"] for q in new["per_seed"]]))
                              - intrain["eval/episode_reward"]) < 1e-4),
        v03_final_eval_same_keys=old)
    # saturating policy: push the Gaussian means far out so deterministic actions hit +-1 and trip safety limits;
    # compare brax's own Evaluator with the v0.4 and v0.3 harnesses on identical reset keys
    from brax.training import acting
    from brax import envs as benvs
    norm, pol, val = params
    rng = np.random.default_rng(0)
    pol = jax.tree.map(lambda x: x, pol)
    last = sorted(pol["params"].keys(), key=lambda k: int(k.split("_")[-1]))[-1]
    b = np.asarray(pol["params"][last]["bias"]).copy()
    b[:14] = rng.choice([-3.0, 3.0], size=14)
    pol["params"][last]["bias"] = jp.asarray(b)
    sat = (norm, pol, val)
    ekey = jax.random.PRNGKey(11)
    ev = acting.Evaluator(benvs.training.wrap(env, episode_length=a.episode_length, action_repeat=1),
                          lambda p_: make_policy(p_, deterministic=True), num_eval_envs=a.num_eval_envs,
                          episode_length=a.episode_length, action_repeat=1, key=ekey)
    bm = ev.run_evaluation(sat, {})
    keys2, pkey2 = brax_eval_keys(ekey, a.num_eval_envs)
    new2, _ = evaluate_policy(env, make_policy, sat, a.num_eval_envs, key=ekey, deterministic=True,
                              episode_length=a.episode_length)
    old2 = old_eval_with_keys(eval_env, make_policy, sat, keys2)
    n2 = new2["aggregate"]
    out["saturated_policy"] = dict(
        brax_evaluator=dict(coverage=float(bm["eval/episode_coverage_final"]),
                            safety_term=float(bm["eval/episode_safety_term"]),
                            avg_len=float(bm["eval/avg_episode_length"]), reward=float(bm["eval/episode_reward"])),
        v04_final_eval=dict(coverage=n2["coverage_mean"], safety_term=n2["safety_terminations"] / n2["n"],
                            avg_len=n2["episode_steps_mean"],
                            reward=float(np.mean([q["return_train"] for q in new2["per_seed"]])),
                            violations=n2["violations"]),
        v03_final_eval_same_keys=old2)
    out["wall_s"] = time.time() - t0
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
