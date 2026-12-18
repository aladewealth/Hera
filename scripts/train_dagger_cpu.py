"""HERA v0.4.1 phase 1: train the DAgger student on (original demos + aggregated DAgger labels), CPU JAX only.

Student = the no-previous-action actor (obs dims 44-57 zeroed in train and eval). Each round warm-starts from the
previous round's params (round 1 from bc_noprev) and keeps bc_noprev's frozen normalizer (fitted on the demos), so
the obs scaling never moves between rounds. Loss = the v0.4 BC loss (MSE(tanh(mu), label) + 0.1 (std - 0.25)^2) with
obs noise 0.02, labels from the state-synchronised teacher (scripts/dagger_cpu.py).

Sampling per minibatch: --demo-frac of the rows from the original 494 demo episodes (uniform), the rest from the
aggregated DAgger rows of every round so far, drawn with probability proportional to a per-row weight:
  w = 1 if the teacher could recover from that state (takeover check), --w-unrecoverable otherwise (0 = filtered),
  times --w-crand for C_rand rows.
Held-out MSE is reported on the demo held-out episodes (same split as bc_noprev) and on held-out DAgger episodes.

  python scripts/train_dagger_cpu.py --init params_bc_noprev.pkl --dagger r1,r2 --work /tmp/d1 --total-steps 6000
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
sys.path.insert(0, str(ROOT / "scripts"))

PREV_A = slice(44, 58)


def load_dagger(dirs, w_unrec, w_crand, seed, holdout_frac=0.05, conds=None):
    S, A, W, EP, info = [], [], [], [], dict(rows=0, recoverable=0, recoverable_strict=0, episodes=0)
    k = 0
    for d in dirs.split(","):
        for f in sorted(Path(d).glob("ep_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            if conds and str(z["cond"][0]) not in conds:
                continue
            s = z["state"].copy(); s[:, PREV_A] = 0.0
            rec = z["recoverable"].astype(bool)
            w = np.where(rec, 1.0, w_unrec)
            if "C_rand" in f.name:
                w = w * w_crand
            S.append(s); A.append(z["label"]); W.append(w); EP.append(np.full(len(s), k))
            info["rows"] += len(s); info["recoverable"] += int(rec.sum())
            info["recoverable_strict"] += int(z["recoverable_strict"].sum()); info["episodes"] += 1
            k += 1
    S, A, W, EP = np.concatenate(S), np.concatenate(A), np.concatenate(W).astype(np.float64), np.concatenate(EP)
    rng = np.random.default_rng(seed)
    ho_eps = rng.choice(k, max(1, int(round(holdout_frac * k))), replace=False)
    ho = np.isin(EP, ho_eps)
    info["filtered_rows"] = int((W[~ho] == 0).sum())
    return dict(state=S[~ho], action=A[~ho], w=W[~ho]), dict(state=S[ho], action=A[ho], w=W[ho]), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=open("/workspace/work/hera_demos/demos.spec").read().strip()
                    if Path("/workspace/work/hera_demos/demos.spec").exists() else None)
    ap.add_argument("--init", required=True, help="params pickle (norm, policy, value) to warm-start from")
    ap.add_argument("--dagger", required=True, help="comma-separated DAgger episode dirs (all rounds so far)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--total-steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--demo-frac", type=float, default=0.5)
    ap.add_argument("--w-unrecoverable", type=float, default=0.0)
    ap.add_argument("--w-crand", type=float, default=1.0)
    ap.add_argument("--conds", default="", help="only use DAgger episodes of these conditions (e.g. C)")
    ap.add_argument("--obs-noise", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo-seed", type=int, default=0, help="held-out split seed of the demos (= the BC run)")
    ap.add_argument("--max-wall", type=float, default=95.0)
    a = ap.parse_args()

    import jax
    import jax.numpy as jp
    import optax
    from hera.mjx.bcppo import bc_loss_fn, make_networks
    from train_bc_cpu import _ObsSpec, load_demos

    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    cache = work / "data_cache.pkl"                   # loading + decompressing the demos takes ~1 min on 2 cores
    if cache.exists():
        dtr, dho, dinfo, gtr, gho, ginfo = pickle.load(open(cache, "rb"))
    else:
        t0 = time.time()
        dtr, dho, dinfo = load_demos(a.demos, a.demo_seed, no_prev_action=True)   # same split as the BC run
        gtr, gho, ginfo = load_dagger(a.dagger, a.w_unrecoverable, a.w_crand, a.seed,
                                       conds=a.conds.split(",") if a.conds else None)
        pickle.dump((dtr, dho, dinfo, gtr, gho, ginfo), open(cache, "wb"), protocol=4)
        print(f"data loaded + cached in {time.time() - t0:.0f}s: {ginfo}", flush=True)
        return                                         # train in the next call (fresh time budget)
    from hera.actor_obs import obs_spec
    assert dtr["state"].shape[1] == gtr["state"].shape[1], (dtr["state"].shape, gtr["state"].shape)
    net, _ = make_networks(obs_spec(int(dtr["state"].shape[1])), (256, 256, 128), (512, 256, 256))
    loss = bc_loss_fn(net, 0.25, 0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(a.lr, weight_decay=1e-5))
    ck = work / "state.pkl"
    if ck.exists():
        st = pickle.load(open(ck, "rb"))
    else:
        norm, pol, val = pickle.load(open(a.init, "rb"))
        st = dict(norm=norm, pol=pol, val=val, ost=opt.init(pol), key=jax.random.PRNGKey(a.seed + 7), step=0,
                  hist=[], data=dict(demos=dinfo, dagger=ginfo), args=vars(a))
    norm = st["norm"]
    nd = int(round(a.batch * a.demo_frac)); ng = a.batch - nd
    DS, DA = jp.asarray(dtr["state"]), jp.asarray(dtr["action"])
    GS, GA = jp.asarray(gtr["state"]), jp.asarray(gtr["action"])
    cdf = np.cumsum(gtr["w"]); cdf = jp.asarray(cdf / cdf[-1])      # weighted sampling by inverse CDF
    HS = {"demo": (jp.asarray(dho["state"]), jp.asarray(dho["action"])),
          "dagger_rec": (jp.asarray(gho["state"][gho["w"] > 0]), jp.asarray(gho["action"][gho["w"] > 0]))}
    E = a.eval_every

    @jax.jit
    def chunk(pp, ost, k):
        def one(c, kk):
            pp, ost = c
            k1, k2, k3 = jax.random.split(kk, 3)
            i1 = jax.random.randint(k1, (nd,), 0, DS.shape[0])
            i2 = jp.clip(jp.searchsorted(cdf, jax.random.uniform(k2, (ng,))), 0, GS.shape[0] - 1)
            s_b = jp.concatenate([DS[i1], GS[i2]])
            a_b = jp.concatenate([DA[i1], GA[i2]])
            s_b = s_b + a.obs_noise * jax.random.normal(k3, s_b.shape, s_b.dtype)
            s_b = s_b.at[:, PREV_A].set(0.0)
            (l, aux), g = jax.value_and_grad(loss, has_aux=True)(pp, norm, s_b, a_b)
            up, ost = opt.update(g, ost, pp)
            return (optax.apply_updates(pp, up), ost), (l, aux["mse"])
        (pp, ost), (l, mse) = jax.lax.scan(one, (pp, ost), jax.random.split(k, E))
        return pp, ost, jp.mean(l), jp.mean(mse)

    @jax.jit
    def mse_of(pp, S, A):
        loc, _ = jp.split(net.policy_network.apply(norm, pp, {"state": S}), 2, axis=-1)
        return jp.mean((jp.tanh(loc) - jp.clip(A, -1, 1)) ** 2)

    def save():
        pickle.dump(st, open(ck, "wb"))
        pickle.dump((st["norm"], st["pol"], st["val"]), open(work / "params.pkl", "wb"))
        json.dump(dict(data=st["data"], args=st["args"], hist=st["hist"]), open(work / "history.json", "w"), indent=1)

    if not st["hist"]:
        st["hist"].append(dict(step=0, **{f"heldout_{k}": float(mse_of(st["pol"], *v)) for k, v in HS.items()}))
        print(json.dumps(st["hist"][-1]), flush=True)
    t0 = time.time()
    while st["step"] < a.total_steps and time.time() - t0 < a.max_wall:
        st["key"], k = jax.random.split(st["key"])
        st["pol"], st["ost"], l, m = chunk(st["pol"], st["ost"], k)
        st["step"] += E
        row = dict(step=st["step"], loss=float(l), train_mse=float(m),
                   **{f"heldout_{k}": float(mse_of(st["pol"], *v)) for k, v in HS.items()},
                   wall_s=round(time.time() - t0, 1))
        st["hist"].append(row)
        print(json.dumps(row), flush=True)
        save()
    save()
    print(json.dumps(st["data"]))


if __name__ == "__main__":
    main()
