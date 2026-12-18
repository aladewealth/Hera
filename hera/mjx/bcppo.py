"""HERA v0.4, experiment C: behaviour cloning from the privileged scripted teacher, DAgger, then PPO fine-tuning.

Pipeline (each piece is a function; ``scripts/train_bc_ppo.py`` chains them):
  1. ``collect``         batched MJX rollouts on the Brax training/eval wrapper stack. The JAX teacher
                         (``hera.mjx.teacher``) labels every visited state; the executed action is the teacher's with
                         probability beta, else the student's (beta = 1: pure demos; beta < 1: DAgger).
  2. ``fit_normalizer``  observation normalizer (Brax running_statistics, both obs keys) from demo + DAgger data.
                         It is then FROZEN for the rest of the pipeline (BC, DAgger, PPO fine-tune), so PPO cannot
                         shift the BC actor's inputs under it.
  3. ``train_bc``        the state-only actor (Brax's tanh-Gaussian MLP, same sizes as PPO's): MSE between tanh(mean)
                         and the teacher action, plus a small term pulling the policy std to ``target_std``.
  4. DAgger              roll the student out (beta-mixed with the teacher), relabel with the teacher, aggregate,
                         retrain. Needed because the student never sees the plate pose or the teacher's phase.
  5. ``ppo_finetune``    PPO (Brax's loss: clipped surrogate + value + entropy, GAE) from the BC actor, with
                         (a) a critic warm-up: the first ``critic_warmup_iters`` iterations update only the value net
                         (the privileged critic starts from scratch), and (b) a KL(pi || pi_BC) regularizer whose
                         weight decays linearly to 0 over ``kl_decay_frac`` of training.
Evaluation always goes through ``hera.mjx.evaluation`` (v0.2 success metric, unchanged).
"""
from __future__ import annotations

import dataclasses
import functools
import time
from dataclasses import dataclass

import jax
import jax.numpy as jp
import numpy as np
import optax

from hera.mjx.evaluation import summarize, wrap_like_brax_eval
from hera.mjx.teacher import JaxTeacher


# ---------------------------------------------------------------------------------------------- networks / params
def make_networks(env, policy_hidden, value_hidden):
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    net = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_obs_key="state", value_obs_key="privileged_state", policy_hidden_layer_sizes=tuple(policy_hidden),
        value_hidden_layer_sizes=tuple(value_hidden))
    return net, ppo_networks.make_inference_fn(net)


def clamp_std_networks(net, std_min: float, std_max: float):
    """v0.4.2: same networks, but the policy's Gaussian std (softplus(raw) + 0.001, brax's NormalTanhDistribution) is
    clamped to [std_min, std_max] by rewriting the raw std logits. Used for PPO fine-tuning (exploration stays low,
    as the BC policy was trained near it); the mean head is untouched, so deterministic actions are unchanged."""
    pn = net.policy_network

    def apply(*args, **kw):
        logits = pn.apply(*args, **kw)
        loc, s = jp.split(logits, 2, axis=-1)
        y = jp.clip(jax.nn.softplus(s) + 0.001, std_min, std_max) - 0.001
        return jp.concatenate([loc, y + jp.log(-jp.expm1(-y))], axis=-1)

    return net.replace(policy_network=dataclasses.replace(pn, apply=apply))


def init_params(net, env, key):
    from brax.training.acme import running_statistics, specs
    kp, kv = jax.random.split(key)
    obs_spec = {k: specs.Array(v, jp.dtype("float32")) for k, v in env.observation_size.items()}
    norm = running_statistics.init_state(obs_spec)
    return norm, net.policy_network.init(kp), net.value_network.init(kv)


GRIP_DIMS = (24, 25)          # gripper finger obs in the 70-dim actor state (also the first 70 dims of the critic obs)
GRIP_STD_FLOOR = 0.3          # v0.4.1: the right gripper is ~constant in demos (std hit the 0.1 floor), so a small
                              # sim difference (CPU -0.70 vs MJX -0.90) became a ~2-sigma jump; 0.3 keeps any gripper
                              # reading in [-1, 1] within ~7 normalised units of the demo mean


def fit_normalizer(env, datasets, std_floor_state: float = 0.1, std_floor_priv: float = 0.05,
                   grip_std_floor: float = GRIP_STD_FLOOR):
    """Normalizer over both obs keys from collected data (list of dicts with 'state', 'priv').
    grip_std_floor: extra per-dim std floor on the gripper dims (GRIP_DIMS) of both keys; <= the global floor = off."""
    from brax.training.acme import running_statistics, specs
    obs_spec = {k: specs.Array(v, jp.dtype("float32")) for k, v in env.observation_size.items()}
    norm = running_statistics.init_state(obs_spec)
    for ds in datasets:
        n = len(ds["state"])
        for i in range(0, n, 65536):
            batch = {"state": jp.asarray(ds["state"][i:i + 65536]),
                     "privileged_state": jp.asarray(ds["priv"][i:i + 65536])}
            norm = running_statistics.update(norm, batch)
    # Floor the std. The normalizer is frozen after this, and dims that are (nearly) constant in the teacher's data
    # (e.g. a contact flag the teacher never triggers) would otherwise blow up to huge normalized values on the
    # states a student or PPO visits. Actor obs are bounded in [-1, 1] by construction, so |normalized| <= ~20.
    floors = {"state": std_floor_state, "privileged_state": std_floor_priv}
    out = {}
    for k, v in norm.std.items():
        f = jp.full(v.shape, floors[k], v.dtype)
        f = f.at[jp.asarray(GRIP_DIMS)].set(jp.maximum(floors[k], grip_std_floor))
        out[k] = jp.maximum(v, f)
    return norm.replace(std=out)


# ---------------------------------------------------------------------------------------------- data collection
_ARM_DIMS = jp.array([1.0] * 6 + [0.0] + [1.0] * 6 + [0.0])


def make_collect_fn(env, make_policy, episode_length: int, teacher: JaxTeacher | None = None):
    """Jitted (params|None-like, reset_keys, key, beta) -> (data dict, episode metrics, episode steps).
    beta: probability (per step, per env) that the TEACHER's action is executed; the label is always the teacher's.
    params is always passed (use any valid params when beta = 1; the student is still evaluated but unused)."""
    teacher = teacher or JaxTeacher(env)
    eenv = wrap_like_brax_eval(env, episode_length)

    @jax.jit
    def run(params, reset_keys, key, beta, noise):
        policy = make_policy(params, deterministic=True)
        s0 = eenv.reset(reset_keys)
        n = reset_keys.shape[0]
        ts0 = jax.vmap(teacher.init)(jp.arange(n))

        def f(carry, _):
            state, ts, k = carry
            k, k1, k2, k3 = jax.random.split(k, 4)
            hs = state.pipeline_state
            a_t, ts2 = jax.vmap(teacher.act)(hs, ts)
            a_s, _ = policy(state.obs, k1)
            use_t = jax.random.uniform(k2, (n, 1)) < beta
            # DART-style noise on the executed teacher action (not the label; grippers excluded): decorrelates the
            # previous-action part of the observation from the label (BC "copycat" shortcut) and shows the student
            # small recoveries
            eps = noise * jax.random.normal(k3, a_t.shape) * _ARM_DIMS
            a = jp.where(use_t, jp.clip(a_t + eps, -1.0, 1.0), a_s)
            active = state.info["eval_metrics"].active_episodes
            rec = dict(state=state.obs["state"], priv=state.obs["privileged_state"], action=a_t, active=active,
                       phase_l=ts.left, phase_r=ts.right)
            ns = eenv.step(state, a)
            return (ns, ts2, k), rec

        (sT, tsT, _), data = jax.lax.scan(f, (s0, ts0, key), (), length=episode_length)
        em = sT.info["eval_metrics"]
        return data, em.episode_metrics, em.episode_steps, tsT.grasp_established

    return run


def collect(env, make_policy, params, num_episodes: int, batch: int, key, beta: float, episode_length: int,
            collect_fn=None, log=print, tag="", noise: float = 0.0):
    """Runs num_episodes episodes in chunks of `batch` envs. Returns (dataset of active steps, summary)."""
    run = collect_fn or make_collect_fn(env, make_policy, episode_length)
    out = {k: [] for k in ("state", "priv", "action")}
    per = []
    gest = []
    t0 = time.time()
    done = 0
    while done < num_episodes:
        key, kr, kc = jax.random.split(key, 3)
        rk = jax.random.split(kr, batch)
        data, em, steps, ge = run(params, rk, kc, jp.float32(beta), jp.float32(noise))
        data = jax.device_get(data)
        act = data["active"].astype(bool)                       # (T, B)
        for k in out:
            out[k].append(np.asarray(data[k])[act])
        res = summarize(em, steps)
        per += res["per_seed"]
        gest += list(np.asarray(ge))
        done += batch
    ds = {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}
    per = per[:num_episodes]
    cov = np.array([p["coverage"] for p in per])
    summ = dict(episodes=len(per), steps=int(len(ds["state"])), beta=float(beta), noise=float(noise),
                success=int(sum(p["success"] for p in per)), coverage_mean=float(cov.mean()),
                coverage_std=float(cov.std()), safety_terminations=int(sum(p["safety_term"] for p in per)),
                teacher_grasp_established=float(np.mean(gest[:num_episodes])), wall_s=time.time() - t0)
    log(f"[bc] collect{tag}: {summ}")
    return ds, summ


def concat(dsets):
    return {k: np.concatenate([d[k] for d in dsets]) for k in dsets[0]}


# ---------------------------------------------------------------------------------------------- behaviour cloning
def bc_loss_fn(net, target_std: float, std_weight: float):
    def loss(policy_params, norm, obs_state, act):
        logits = net.policy_network.apply(norm, policy_params, {"state": obs_state})
        loc, sraw = jp.split(logits, 2, axis=-1)
        mse = jp.mean((jp.tanh(loc) - jp.clip(act, -1, 1)) ** 2)
        std = jax.nn.softplus(sraw) + 0.001
        l_std = jp.mean((std - target_std) ** 2)
        return mse + std_weight * l_std, dict(mse=mse, std=jp.mean(std))
    return loss


BC_OBS_NOISE = 0.02           # v0.4.1 default: std of Gaussian noise on the raw actor obs (all dims lie in [-1, 1])


def train_bc(net, policy_params, norm, ds, steps: int, batch_size: int, lr: float, key, target_std=0.25,
             std_weight=0.1, log=print, log_every=500, tag="", obs_noise: float = BC_OBS_NOISE):
    """Adam on minibatches sampled uniformly from ds. Returns (policy_params, history).
    obs_noise: std of Gaussian noise added to the sampled raw actor obs each step (0 = off); the label is unchanged.
    Makes the actor robust to small obs offsets such as CPU/MJX contact differences."""
    loss = bc_loss_fn(net, target_std, std_weight)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr, weight_decay=1e-5))
    ost = opt.init(policy_params)
    S = jp.asarray(ds["state"]); A = jp.asarray(ds["action"])
    n = S.shape[0]

    @jax.jit
    def chunk(pp, ost, k):
        def one(c, kk):
            pp, ost = c
            ki, kn = jax.random.split(kk)
            idx = jax.random.randint(ki, (batch_size,), 0, n)
            s_b = S[idx] + obs_noise * jax.random.normal(kn, (batch_size, S.shape[1]), S.dtype)
            (l, aux), g = jax.value_and_grad(loss, has_aux=True)(pp, norm, s_b, A[idx])
            up, ost = opt.update(g, ost, pp)
            return (optax.apply_updates(pp, up), ost), (l, aux["mse"], aux["std"])
        (pp, ost), (l, mse, std) = jax.lax.scan(one, (pp, ost), jax.random.split(k, log_every))
        return pp, ost, jp.mean(l), jp.mean(mse), jp.mean(std)

    hist = []
    t0 = time.time()
    for i in range(max(1, steps // log_every)):
        key, k = jax.random.split(key)
        policy_params, ost, l, mse, std = chunk(policy_params, ost, k)
        hist.append(dict(step=(i + 1) * log_every, loss=float(l), mse=float(mse), std=float(std),
                         wall_s=round(time.time() - t0, 1)))
        log(f"[bc] train{tag} step {(i + 1) * log_every:>6} | loss {float(l):.4f} | mse {float(mse):.4f} | "
            f"std {float(std):.3f} | n={n}")
    return policy_params, hist


def bc_heldout_mse(net, policy_params, norm, ds, max_n=200_000):
    S = jp.asarray(ds["state"][:max_n]); A = jp.asarray(ds["action"][:max_n])
    logits = jax.jit(lambda pp: net.policy_network.apply(norm, pp, {"state": S}))(policy_params)
    loc, _ = jp.split(logits, 2, axis=-1)
    err = (jp.tanh(loc) - jp.clip(A, -1, 1)) ** 2
    return dict(mse=float(jp.mean(err)), mse_per_dim=[round(float(x), 4) for x in jp.mean(err, 0)])


# ---------------------------------------------------------------------------------------------- PPO fine-tune
@dataclass
class FTConfig:
    num_envs: int = 1024
    unroll_length: int = 20
    num_minibatches: int = 16
    num_updates_per_batch: int = 4
    learning_rate: float = 1e-4
    value_learning_rate: float = 3e-4
    entropy_cost: float = 1e-3
    discounting: float = 0.99
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.2
    max_grad_norm: float = 1.0
    reward_scaling: float = 1.0
    critic_warmup_iters: int = 30      # value-only updates first (actor frozen)
    kl_coef: float = 1.0               # initial weight of KL(pi || pi_BC)
    kl_decay_frac: float = 0.6         # fraction of the actor-update iterations over which kl_coef decays to 0
    kl_min: float = 0.0                # v0.4.2: floor on the KL weight (the decay stops here; 0 = v0.4 behaviour)
    iters_per_log: int = 10
    eval_every_iters: int = 50         # used when eval_every_minutes <= 0
    eval_every_minutes: float = 6.0    # wall-clock eval cadence (each eval also writes a checkpoint)
    num_eval_envs: int = 64
    episode_length: int = 600
    seed: int = 0

    def to_json(self):
        return dataclasses.asdict(self)


def _gauss_kl(logits_p, logits_q):
    """KL(N_p || N_q) of the pre-tanh Gaussians, summed over action dims (brax's tanh-normal parameterisation)."""
    lp, sp = jp.split(logits_p, 2, axis=-1)
    lq, sq = jp.split(logits_q, 2, axis=-1)
    sp = jax.nn.softplus(sp) + 0.001
    sq = jax.nn.softplus(sq) + 0.001
    return jp.sum(jp.log(sq / sp) + (sp ** 2 + (lp - lq) ** 2) / (2 * sq ** 2) - 0.5, axis=-1)


def ppo_finetune(env, net, make_policy, params, fc: FTConfig, total_iters: int, eval_env=None, log=print,
                 time_budget_s: float | None = None, progress=None, checkpoint=None):
    """PPO from params=(norm, policy, value). The normalizer stays frozen. Returns (params, history)."""
    from brax import envs as benvs
    from brax.training import acting, types
    from brax.training.agents.ppo import losses as ppo_losses
    from brax.training.agents.ppo.losses import PPONetworkParams
    from hera.mjx.evaluation import evaluate_policy

    norm, pol0, val0 = params
    bc_policy = jax.tree.map(jp.array, pol0)                    # frozen anchor
    tenv = benvs.training.wrap(env, episode_length=fc.episode_length, action_repeat=1)
    key = jax.random.PRNGKey(fc.seed)
    key, ke = jax.random.split(key)
    env_state = jax.jit(tenv.reset)(jax.random.split(ke, fc.num_envs))
    p_opt = optax.chain(optax.clip_by_global_norm(fc.max_grad_norm), optax.adam(fc.learning_rate))
    v_opt = optax.chain(optax.clip_by_global_norm(fc.max_grad_norm), optax.adam(fc.value_learning_rate))
    pp, vp = pol0, val0
    p_ost, v_ost = p_opt.init(pp), v_opt.init(vp)
    actor_iters = max(1, total_iters - fc.critic_warmup_iters)
    decay_iters = max(1, int(fc.kl_decay_frac * actor_iters))

    def loss_fn(pp, vp, data, k, kl_w):
        l, m = ppo_losses.compute_ppo_loss(
            PPONetworkParams(policy=pp, value=vp), norm, data, k, net, entropy_cost=fc.entropy_cost,
            discounting=fc.discounting, reward_scaling=fc.reward_scaling, gae_lambda=fc.gae_lambda,
            clipping_epsilon=fc.clipping_epsilon, normalize_advantage=True)
        obs = data.observation
        lg = net.policy_network.apply(norm, pp, obs)
        lb = jax.lax.stop_gradient(net.policy_network.apply(norm, bc_policy, obs))
        kl = jp.mean(_gauss_kl(lg, lb))
        m = dict(m, kl_bc=kl)
        return l + kl_w * kl, m

    grad_fn = jax.grad(loss_fn, argnums=(0, 1), has_aux=True)
    steps_per_iter = fc.num_envs * fc.unroll_length

    @jax.jit
    def iteration(pp, vp, p_ost, v_ost, env_state, k, actor_on, kl_w):
        k, ku, ks = jax.random.split(k, 3)
        policy = make_policy((norm, pp, vp))
        env_state, data = acting.generate_unroll(tenv, env_state, policy, ku, fc.unroll_length,
                                                 extra_fields=("truncation", "episode_metrics", "episode_done"))
        data = jax.tree.map(lambda x: jp.swapaxes(x, 0, 1), data)          # (B, T, ...)
        ep_done = data.extras["state_extras"]["episode_done"]
        ep_m = data.extras["state_extras"]["episode_metrics"]
        n_done = jp.maximum(jp.sum(ep_done), 1.0)
        roll = {f"train/{name}": jp.sum(v * ep_done) / n_done for name, v in ep_m.items()
                if name in ("coverage_final", "success_final", "safety_term", "sum_reward", "grasp_frac", "length")}
        roll["train/episodes_done"] = jp.sum(ep_done)

        def epoch(c, kk):
            pp, vp, p_ost, v_ost = c
            kp, kg = jax.random.split(kk)
            perm = lambda x: jp.reshape(jax.random.permutation(kp, x), (fc.num_minibatches, -1) + x.shape[1:])
            mb = jax.tree.map(perm, data)

            def mstep(c2, d):
                pp, vp, p_ost, v_ost, kk2 = c2
                kk2, kl_ = jax.random.split(kk2)
                (gp, gv), m = grad_fn(pp, vp, d, kl_, kl_w)
                gp = jax.tree.map(lambda g: g * actor_on, gp)
                up, p_ost2 = p_opt.update(gp, p_ost, pp)
                pp2 = jax.tree.map(lambda a, b: jp.where(actor_on > 0, a, b), optax.apply_updates(pp, up), pp)
                p_ost2 = jax.tree.map(lambda a, b: jp.where(actor_on > 0, a, b), p_ost2, p_ost)
                uv, v_ost = v_opt.update(gv, v_ost, vp)
                return (pp2, optax.apply_updates(vp, uv), p_ost2, v_ost, kk2), m

            (pp, vp, p_ost, v_ost, _), m = jax.lax.scan(mstep, (pp, vp, p_ost, v_ost, kg), mb)
            return (pp, vp, p_ost, v_ost), m

        (pp, vp, p_ost, v_ost), m = jax.lax.scan(epoch, (pp, vp, p_ost, v_ost),
                                                 jax.random.split(ks, fc.num_updates_per_batch))
        m = jax.tree.map(jp.mean, m)
        return pp, vp, p_ost, v_ost, env_state, k, {**m, **roll}

    ev_env = eval_env or env
    hist = []
    t0 = time.time()
    t_actor = None
    t_eval = time.time()
    acc = []
    it = 0
    for it in range(total_iters):
        actor_on = jp.float32(it >= fc.critic_warmup_iters)
        a_it = max(0, it - fc.critic_warmup_iters)
        if it >= fc.critic_warmup_iters and t_actor is None:
            t_actor = time.time()
        # KL weight decays linearly to 0 over kl_decay_frac of the actor phase, measured in iterations or in the
        # wall-clock budget, whichever runs out first
        prog = a_it / decay_iters
        if time_budget_s is not None and t_actor is not None:
            actor_budget = max(1.0, time_budget_s - (t_actor - t0))
            prog = max(prog, (time.time() - t_actor) / (fc.kl_decay_frac * actor_budget))
        kl_w = jp.float32(max(fc.kl_min, fc.kl_coef * max(0.0, 1.0 - prog)))
        pp, vp, p_ost, v_ost, env_state, key, m = iteration(pp, vp, p_ost, v_ost, env_state, key, actor_on, kl_w)
        acc.append(m)
        last = it == total_iters - 1
        over = time_budget_s is not None and time.time() - t0 > time_budget_s
        if (it + 1) % fc.iters_per_log == 0 or last or over:
            mm = jax.device_get(acc); acc = []
            row = {k: float(np.mean([x[k] for x in mm])) for k in mm[0]}
            row.update(iter=it + 1, env_steps=(it + 1) * steps_per_iter, wall_s=round(time.time() - t0, 1),
                       actor_on=float(actor_on), kl_w=float(kl_w))
            due = (time.time() - t_eval > 60 * fc.eval_every_minutes) if fc.eval_every_minutes > 0 \
                else (it + 1) % fc.eval_every_iters == 0
            if due or last or over:
                t_eval = time.time()
                res, _ = evaluate_policy(ev_env, make_policy, (norm, pp, vp), fc.num_eval_envs, deterministic=True,
                                         episode_length=fc.episode_length, seed=1)
                a = res["aggregate"]
                row.update({"eval/coverage": a["coverage_mean"], "eval/success": a["success"] / a["n"],
                            "eval/safety_term": a["safety_terminations"] / a["n"],
                            "eval/grasp_frac": a["grasp_frac_mean"], "eval/return_v02": a["return_v02_mean"]})
                if checkpoint:
                    checkpoint((norm, pp, vp), it + 1)
            hist.append(row)
            if progress:
                progress(row)
            log("[ft] it {iter:>5} | steps {env_steps:>10,} | {wall_s:6.0f}s | actor {actor_on:.0f} kl_w {kl_w:.3f} "
                "| train cov {c:.3f} succ {s:.2f} safety {sf:.2f} | kl_bc {kl:.3f} | v_loss {vl:.4f}{ev}".format(
                    c=row.get("train/coverage_final", np.nan), s=row.get("train/success_final", np.nan),
                    sf=row.get("train/safety_term", np.nan), kl=row.get("kl_bc", np.nan),
                    vl=row.get("v_loss", np.nan),
                    ev="" if "eval/coverage" not in row else
                    f" || eval cov {row['eval/coverage']:.3f} succ {row['eval/success']:.2f} "
                    f"safety {row['eval/safety_term']:.2f}", **row))
        if over:
            log(f"[ft] time budget reached at iter {it + 1}")
            break
    return (norm, pp, vp), hist
