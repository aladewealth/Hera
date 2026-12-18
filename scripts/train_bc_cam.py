"""HERA v0.4.2: BC of the overhead-depth + proprio actor (hera/cam_policy.py) on CPU demos with depth frames
(scripts/record_demos_cpu.py --overhead-depth). Same loss as v0.4/v0.4.1 BC: MSE(tanh(mu), teacher label)
+ 0.1 * (std - 0.25)^2; obs noise 0.02 on the raw state; random-shift image aug; held-out split by episode (5 %).
Only successful demo episodes are in the files (recorder default). Resumable in chunks like train_bc_cpu.py.

  python scripts/train_bc_cam.py --demos a.npz,b.npz --work DIR --total-steps 8000 --max-wall 100
Optional DAgger data (scripts/dagger_cam.py output): --dagger x.npz --dagger-frac 0.3 (label weights honoured).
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
from hera.cam_policy import KEEP, PREV_A, fit_norm, make_model, make_residual_model, random_shift, residual_from_bc  # noqa: E402,E501


def load(paths, seed, holdout_frac=0.05, residual=False):
    S, A, D, DI, EP, W = [], [], [], [], [], []
    ep_off = d_off = 0
    for p in paths.split(","):
        d = np.load(p)
        if residual:
            x = d["state"].copy(); x[:, PREV_A] = 0.0; S.append(x)
        else:
            S.append(d["state"][:, KEEP])
        A.append(d["action"])
        D.append(d["depth"]); DI.append(d["depth_idx"] + d_off); EP.append(d["episode"] + ep_off)
        W.append(d["weight"] if "weight" in d else np.ones(len(d["state"]), np.float32))
        ep_off += int(d["episode"].max()) + 1; d_off += len(d["depth"])
    S, A, D, DI, EP, W = map(np.concatenate, (S, A, D, DI, EP, W))
    eps = np.unique(EP)
    rng = np.random.default_rng(seed)
    ho = np.isin(EP, rng.choice(eps, max(1, int(round(holdout_frac * len(eps)))), replace=False))
    return dict(S=S, A=A, D=D, DI=DI, W=W, ho=ho, n_eps=len(eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--dagger", default=None)
    ap.add_argument("--dagger-frac", type=float, default=0.3)
    ap.add_argument("--init", default=None, help="warm start from a params pickle (keeps its normaliser)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--residual-from", default=None,
                    help="bc_noprev params pickle: warm-started residual arch (hera/cam_policy.py)")
    ap.add_argument("--total-steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--obs-noise", type=float, default=0.02)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-wall", type=float, default=100.0)
    a = ap.parse_args()

    import jax
    import jax.numpy as jp
    import optax

    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    res = bool(a.residual_from) or (a.init is not None and pickle.load(open(a.init, "rb"))[1].get("arch") == "residual")
    dm = load(a.demos, a.seed, residual=res)
    dg = load(a.dagger, a.seed + 7, residual=res) if a.dagger else None
    model = make_residual_model() if res else make_model()
    SD = 70 if res else 56
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(a.lr, weight_decay=1e-5))
    ck = work / "state.pkl"
    if ck.exists():
        st = pickle.load(open(ck, "rb"))
    else:
        if a.init:
            p0, norm = pickle.load(open(a.init, "rb"))
        elif a.residual_from:
            p0, norm = residual_from_bc(a.residual_from, jax.random.PRNGKey(a.seed))
        else:
            norm = fit_norm(dm["S"][~dm["ho"]])
            p0 = model.init(jax.random.PRNGKey(a.seed), jp.zeros((1, 56)), jp.zeros((1, 64, 64, 1)))
        st = dict(params=p0, norm=norm, ost=opt.init(p0), key=jax.random.PRNGKey(a.seed + 1), step=0, hist=[],
                  args=vars(a), data=dict(demo_eps=dm["n_eps"], demo_train_steps=int((~dm["ho"]).sum()),
                                          dagger_steps=None if dg is None else int(len(dg["S"]))))
    mean, std = jp.asarray(st["norm"]["mean"]), jp.asarray(st["norm"]["std"])

    def dev(d, m):
        return dict(S=jp.asarray(d["S"][m]), A=jp.asarray(d["A"][m]), DI=jp.asarray(d["DI"][m]),
                    W=jp.asarray(d["W"][m]), D=jp.asarray(d["D"]))
    TR = dev(dm, ~dm["ho"]); HO = dev(dm, dm["ho"])
    DG = dev(dg, ~dg["ho"]) if dg else None

    def loss_fn(p, s, img, act, w):
        out = model.apply(p, (s - mean) / std, img)
        loc, sraw = jp.split(out, 2, axis=-1)
        se = jp.mean((jp.tanh(loc) - jp.clip(act, -1, 1)) ** 2, -1)
        mse = jp.sum(w * se) / jp.maximum(jp.sum(w), 1.0)
        sd = jax.nn.softplus(sraw) + 0.001
        return mse + 0.1 * jp.mean((sd - 0.25) ** 2), mse

    def sample(src, k, n):
        ki, kn, ks = jax.random.split(k, 3)
        idx = jax.random.randint(ki, (n,), 0, src["S"].shape[0])
        s = src["S"][idx] + a.obs_noise * jax.random.normal(kn, (n, SD))
        if res:
            s = s.at[:, PREV_A].set(0.0)
        img = src["D"][src["DI"][idx]].astype(jp.float32)[..., None] / 255.0
        return s, random_shift(ks, img), src["A"][idx], src["W"][idx]

    nd = int(round(a.batch * a.dagger_frac)) if DG else 0

    # NB: one jitted step per Python iteration. A lax.scan over steps puts the convs inside an XLA while loop,
    # which on CPU falls off the fast conv path (a 100-step chunk did not finish in 9 min; this runs ~0.15 s/step).
    @jax.jit
    def train_step(p, ost, k):
        k1, k2 = jax.random.split(k)
        s, img, act, w = sample(TR, k1, a.batch - nd)
        if nd:
            s2, i2, a2, w2 = sample(DG, k2, nd)
            s, img, act, w = (jp.concatenate([x, y]) for x, y in ((s, s2), (img, i2), (act, a2), (w, w2)))
        (l, mse), g = jax.value_and_grad(loss_fn, has_aux=True)(p, s, img, act, w)
        up, ost = opt.update(g, ost, p)
        return optax.apply_updates(p, up), ost, l, mse

    def chunk(p, ost, k):
        ls, ms = [], []
        for kk in jax.random.split(k, a.chunk):
            p, ost, l, mse = train_step(p, ost, kk)
            ls.append(l); ms.append(mse)
        return p, ost, float(np.mean(ls)), float(np.mean(ms))

    @jax.jit
    def ho_batch(p, s, di, act):
        img = HO["D"][di].astype(jp.float32)[..., None] / 255.0
        out = model.apply(p, (s - mean) / std, img)
        loc, _ = jp.split(out, 2, axis=-1)
        return jp.sum((jp.tanh(loc) - jp.clip(act, -1, 1)) ** 2, 0)

    def ho_mse(p, stride=5):
        n = HO["S"].shape[0]; tot = 0.0; cnt = 0
        for i in range(0, n, 1024 * stride):
            sl = slice(i, min(n, i + 1024 * stride), stride)
            tot = tot + ho_batch(p, HO["S"][sl], HO["DI"][sl], HO["A"][sl]); cnt += HO["S"][sl].shape[0]
        return np.asarray(tot) / cnt

    def save():
        pickle.dump(st, open(ck, "wb"))
        pickle.dump((st["params"], st["norm"]), open(work / "params_cam.pkl", "wb"))
        json.dump(dict(args=st["args"], data=st["data"], hist=st["hist"]), open(work / "history.json", "w"), indent=1)

    t0 = time.time()
    while st["step"] < a.total_steps and time.time() - t0 < a.max_wall:
        st["key"], k = jax.random.split(st["key"])
        st["params"], st["ost"], l, mse = chunk(st["params"], st["ost"], k)
        st["step"] += a.chunk
        row = dict(step=st["step"], loss=float(l), train_mse=float(mse), wall_s=round(time.time() - t0, 1))
        if st["step"] % 1000 == 0 or st["step"] >= a.total_steps:
            hd = ho_mse(st["params"])
            row.update(heldout_mse=float(hd.mean()), heldout_mse_per_dim=[round(float(x), 5) for x in hd])
        st["hist"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "heldout_mse_per_dim"}), flush=True)
        save()
    save()


if __name__ == "__main__":
    main()
