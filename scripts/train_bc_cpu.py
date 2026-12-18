"""HERA v0.4.1 step 4: behaviour cloning on CPU-recorded demos (scripts/record_demos_cpu.py), CPU JAX only.

Same actor as v0.4 (hera.mjx.bcppo.make_networks: Brax tanh-Gaussian MLP 256-256-128 on the 70-dim "state" obs,
frozen running_statistics normalizer) and the same loss (hera.mjx.bcppo.bc_loss_fn: MSE(tanh(mu), teacher label)
+ 0.1 * (std - 0.25)^2), with the v0.4.1 hardening: gripper std floor 0.3 (dims 24-25) and Gaussian obs noise 0.02
on every sampled minibatch. Only successful demo episodes are used (v0.2 metric). Held-out split is by EPISODE
(5 %), not by step, so held-out MSE is not inflated by near-duplicate neighbouring steps.

Resumable in chunks (the sandbox caps one command at ~2 min): each call trains --chunk-steps more steps and saves
state to --work; the final params pickle (norm, policy, value) has the layout scripts/eval_bc_cpu.py loads.

  python scripts/train_bc_cpu.py --demos d1.npz:d1.json,... --work /tmp/bc --chunk-steps 2000 --total-steps 20000
Variants (step-4 diagnostic): --no-prev-action zeroes the previous-action obs dims (44-57) in train and eval.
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

PREV_A = slice(44, 58)


class _ObsSpec:
    observation_size = {"state": (70,), "privileged_state": (117,)}
    action_size = 14


def obs_spec_for(dim):
    from hera.actor_obs import obs_spec
    return obs_spec(dim)


def load_demos(specs, seed, holdout_frac=0.05, no_prev_action=False):
    S, A, EP = [], [], []
    ep_off = 0
    for spec in specs.split(","):
        npz, js = spec.split(":")
        d = np.load(npz)
        summ = json.load(open(js))
        (cond, pc), = summ["per_condition"].items()
        seed0 = int(summ["seeds"].split("..")[0])
        failed = set(pc["failed_seeds"])
        ok_eps = [i for i in range(pc["episodes"]) if (seed0 + i) not in failed] if summ["keep_failed"] \
            else list(range(int(d["episode"].max()) + 1))
        m = np.isin(d["episode"], ok_eps)
        S.append(d["state"][m]); A.append(d["action"][m]); EP.append(d["episode"][m] + ep_off)
        ep_off += pc["episodes"]
    S, A, EP = np.concatenate(S), np.concatenate(A), np.concatenate(EP)
    if no_prev_action:
        S[:, PREV_A] = 0.0
    eps = np.unique(EP)
    rng = np.random.default_rng(seed)
    ho_eps = rng.choice(eps, max(1, int(round(holdout_frac * len(eps)))), replace=False)
    ho = np.isin(EP, ho_eps)
    return dict(state=S[~ho], action=A[~ho]), dict(state=S[ho], action=A[ho]), \
        dict(episodes=int(len(eps)), heldout_episodes=int(len(ho_eps)), train_steps=int((~ho).sum()),
             heldout_steps=int(ho.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--total-steps", type=int, default=20000)
    ap.add_argument("--chunk-steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--target-std", type=float, default=0.25)
    ap.add_argument("--obs-noise", type=float, default=0.02)
    ap.add_argument("--grip-std-floor", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--no-prev-action", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-wall", type=float, default=85.0, help="stop this call after ~this many seconds")
    a = ap.parse_args()

    import jax
    import jax.numpy as jp
    import optax
    from hera.mjx.bcppo import bc_loss_fn, fit_normalizer, init_params, make_networks

    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    tr, ho, dinfo = load_demos(a.demos, a.seed, no_prev_action=a.no_prev_action)
    spec = obs_spec_for(int(tr["state"].shape[1]))
    net, _ = make_networks(spec, (256, 256, 128), (512, 256, 256))
    loss = bc_loss_fn(net, a.target_std, 0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(a.lr, weight_decay=1e-5))
    ck = work / "state.pkl"
    if ck.exists():
        st = pickle.load(open(ck, "rb"))
    else:
        norm0, pol0, val0 = init_params(net, spec, jax.random.PRNGKey(a.seed))
        # privileged obs is not recorded on CPU (the actor never reads it): zeros, floored std; only "state" matters
        norm = fit_normalizer(spec, [dict(state=tr["state"], priv=np.zeros((len(tr["state"]), 117), np.float32))],
                              grip_std_floor=a.grip_std_floor)
        st = dict(norm=norm, pol=pol0, val=val0, ost=opt.init(pol0), key=jax.random.PRNGKey(a.seed + 1), step=0,
                  hist=[], data=dinfo, args=vars(a))
    norm = st["norm"]
    S = jp.asarray(tr["state"]); A = jp.asarray(tr["action"]); n = S.shape[0]
    Sh = jp.asarray(ho["state"]); Ah = jp.asarray(ho["action"])
    E = a.eval_every

    @jax.jit
    def chunk(pp, ost, k):
        def one(c, kk):
            pp, ost = c
            ki, kn = jax.random.split(kk)
            idx = jax.random.randint(ki, (a.batch,), 0, n)
            s_b = S[idx] + a.obs_noise * jax.random.normal(kn, (a.batch, S.shape[1]), S.dtype)
            if a.no_prev_action:
                s_b = s_b.at[:, PREV_A].set(0.0)
            (l, aux), g = jax.value_and_grad(loss, has_aux=True)(pp, norm, s_b, A[idx])
            up, ost = opt.update(g, ost, pp)
            return (optax.apply_updates(pp, up), ost), (l, aux["mse"], aux["std"])
        (pp, ost), (l, mse, std) = jax.lax.scan(one, (pp, ost), jax.random.split(k, E))
        return pp, ost, jp.mean(l), jp.mean(mse), jp.mean(std)

    @jax.jit
    def ho_mse(pp):
        loc, _ = jp.split(net.policy_network.apply(norm, pp, {"state": Sh}), 2, axis=-1)
        err = (jp.tanh(loc) - jp.clip(Ah, -1, 1)) ** 2
        return jp.mean(err), jp.mean(err, 0)

    t0 = time.time()
    target = min(a.total_steps, st["step"] + a.chunk_steps)
    def save():
        pickle.dump(st, open(ck, "wb"))
        pickle.dump((st["norm"], st["pol"], st["val"]), open(work / "params_bc.pkl", "wb"))
        json.dump(dict(data=st["data"], args=st["args"], hist=st["hist"]), open(work / "bc_history.json", "w"),
                  indent=1)

    while st["step"] < target and time.time() - t0 < a.max_wall:
        st["key"], k = jax.random.split(st["key"])
        st["pol"], st["ost"], l, mse, std = chunk(st["pol"], st["ost"], k)
        st["step"] += E
        h, hd = ho_mse(st["pol"])
        row = dict(step=st["step"], loss=float(l), train_mse=float(mse), std=float(std), heldout_mse=float(h),
                   heldout_mse_per_dim=[round(float(x), 5) for x in hd], wall_s=round(time.time() - t0, 1))
        st["hist"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "heldout_mse_per_dim"}), flush=True)
        save()
    save()


if __name__ == "__main__":
    main()
