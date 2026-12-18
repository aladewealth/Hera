"""v0.4.2 diagnostic: when does the teacher label the LEFT gripper closed (label dim 6 < 0), demos vs DAgger rollouts?

Fraction of steps per 100-step time bin. DAgger rows are restricted to teacher-recoverable labels (the ones the
trainer keeps).

  python scripts/diag_dagger_hold_labels.py --demos demos.spec --dagger dir --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BINS = list(range(0, 600, 100))


def frac_closed(lbl, t, mask=None):
    m = np.ones(len(lbl), bool) if mask is None else mask
    return [round(float((lbl[(t >= b) & (t < b + 100) & m, 6] < 0).mean()), 3) for b in BINS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--dagger", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = dict(bins=[f"{b}-{b + 99}" for b in BINS], demos={}, dagger={})
    for spec in Path(a.demos).read_text().strip().split(","):
        npz = spec.split(":")[0]
        d = np.load(npz)
        ep = d["episode"]
        t = np.concatenate([np.arange((ep == e).sum()) for e in np.unique(ep)])
        out["demos"][Path(npz).stem] = frac_closed(d["action"], t)
    groups = {}
    for f in sorted(Path(a.dagger).glob("ep_*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        k = "_".join(f.stem.split("_")[2:])            # e.g. C_rand_sto_b0.5
        groups.setdefault(k, []).append((z["label"], np.arange(len(z["label"])), z["recoverable"].astype(bool)))
    for k, rows in groups.items():
        L = np.concatenate([r[0] for r in rows]); T = np.concatenate([r[1] for r in rows])
        R = np.concatenate([r[2] for r in rows])
        out["dagger"][k] = dict(episodes=len(rows), closed_frac_recoverable=frac_closed(L, T, R))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
