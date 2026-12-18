"""Run the DAgger labeller alone as a controller (seeds 0..n-1 on C and C_rand) and report v0.2 success.

  python scripts/labeller_alone_check.py --seeds 10 --sync-release --out labeller_alone.json
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONDS = {"C": "configs/condition_C.json", "C_rand": "configs/condition_C_randomized.json"}


def one(job):
    cond, seed, sync = job
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.dagger_labeller import DAggerLabeller
    env = gym.make(hera.ENV_ID, config=str(ROOT / CONDS[cond]))
    env.reset(seed=seed)
    ctl = DAggerLabeller(env, sync_release=sync)
    while True:
        _, _, term, trunc, info = env.step(ctl.act())
        if term or trunc:
            break
    return dict(cond=cond, seed=seed, success=bool(info["is_success"]), coverage=float(info["coverage"]),
                violation=env.unwrapped.violation or "", sync_events=ctl.summary()["sync_events"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sync-release", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(c, s, a.sync_release) for c in CONDS for s in range(a.seeds)]
    with Pool(2) as p:
        rows = p.map(one, jobs)
    summ = {c: sum(r["success"] for r in rows if r["cond"] == c) for c in CONDS}
    Path(a.out).write_text(json.dumps(dict(sync_release=a.sync_release, seeds=a.seeds, success=summ, episodes=rows),
                                      indent=1))
    print(summ)


if __name__ == "__main__":
    main()
