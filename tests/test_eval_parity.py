"""v0.4 regression tests: final eval == brax's in-training eval on the same params; JAX teacher sanity.

Needs the MJX stack; skipped otherwise. Slow on CPU (JIT compiles, ~5 min for the parity test).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")
pytest.importorskip("brax")

import jax.numpy as jp  # noqa: E402

from hera.mjx import compat  # noqa: E402,F401
from hera.mjx.evaluation import brax_ppo_evaluator_key, evaluate_policy  # noqa: E402
from hera.mjx.train import TrainConfig, make_env, make_network_factory  # noqa: E402

L = 24          # tiny episodes: proves the harness, not the policy


def test_final_eval_reproduces_in_training_eval():
    from brax.training.agents.ppo import train as ppo
    tc = TrainConfig(episode_length=L, policy_hidden=(16, 16), value_hidden=(16, 16))
    env = make_env("C", tc)
    logged = []
    seed, n_eval = 5, 6
    make_policy, params, _ = ppo.train(
        environment=env, num_timesteps=8 * 4 * 4 * 2, episode_length=L, num_envs=8, unroll_length=4, batch_size=8,
        num_minibatches=4, num_updates_per_batch=1, normalize_observations=True,
        network_factory=make_network_factory(tc), seed=seed, num_evals=2, num_eval_envs=n_eval,
        deterministic_eval=True, learning_rate=3e-3,
        progress_fn=lambda s, m: logged.append({k: float(v) for k, v in m.items()}))
    intrain = logged[-1]
    res, _ = evaluate_policy(env, make_policy, params, n_eval, key=brax_ppo_evaluator_key(seed, len(logged) - 1),
                             deterministic=True, episode_length=L)
    per = res["per_seed"]
    assert len(per) == n_eval
    np.testing.assert_allclose(np.mean([p["return_train"] for p in per]), intrain["eval/episode_reward"],
                               rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res["aggregate"]["coverage_mean"], intrain["eval/episode_coverage_final"], atol=1e-6)
    np.testing.assert_allclose(res["aggregate"]["safety_terminations"] / n_eval, intrain["eval/episode_safety_term"],
                               atol=1e-6)
    np.testing.assert_allclose(res["aggregate"]["episode_steps_mean"], intrain["eval/avg_episode_length"], atol=1e-6)
    # stochastic mode runs on the same reset states and is reported separately
    sto, _ = evaluate_policy(env, make_policy, params, n_eval, deterministic=False, episode_length=L)
    assert sto["deterministic"] is False and sto["aggregate"]["n"] == n_eval


def test_teacher_runs_batched_and_labels_in_range():
    from hera.mjx.teacher import L_APPROACH, JaxTeacher
    env = make_env("C", TrainConfig(episode_length=L))
    teacher = JaxTeacher(env)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)

    @jax.jit
    def run(keys):
        s = jax.vmap(env.reset)(keys)
        ts = jax.vmap(teacher.init)(jp.arange(3))

        def f(c, _):
            s, ts = c
            a, ts = jax.vmap(teacher.act)(s.pipeline_state, ts)
            return (jax.vmap(env.step)(s, a), ts), a
        (s, ts), acts = jax.lax.scan(f, (s, ts), (), length=8)
        return acts, ts

    acts, ts = run(keys)
    acts = np.asarray(acts)
    assert acts.shape == (8, 3, 14) and np.all(np.isfinite(acts)) and np.all(np.abs(acts) <= 1.0)
    assert np.all(acts[:, :, 6] == 1.0)           # left gripper open while approaching the lip
    assert np.all(acts[:, :, 13] == -1.0)         # sponge gripper always closed
    assert np.all(np.asarray(ts.left) == L_APPROACH)   # 8 steps is too short to reach the lip
