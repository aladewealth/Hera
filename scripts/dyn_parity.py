"""v0.4.1: CPU vs MJX dynamic actor-obs parity sweep (identical actions, full 70-dim obs every step).

  python scripts/dyn_parity.py --conds A C C_rand --modes teacher random --seeds 0 --steps 60 --out results/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["A", "C", "C_rand"])
    ap.add_argument("--modes", nargs="+", default=["teacher", "random"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--old-cpu-model", action="store_true",
                    help="CPU env with finger-finger self contact (<= v0.4 physics)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hera.mjx.dynparity import GROUPS, check, run_dynamic
    from hera.mjx.env import HeraMJXEnv
    rows = []
    for cond in a.conds:
        env = HeraMJXEnv(str(ROOT / CONDS[cond]), shaping=None)
        for mode in a.modes:
            for seed in a.seeds:
                ov = dict(exclude_finger_self_contact=False) if a.old_cpu_model else None
                r = run_dynamic(str(ROOT / CONDS[cond]), seed, a.steps, mode, env=env, cpu_overrides=ov)
                g = r["diffs"][:, GROUPS["grip"]]
                row = dict(cond=cond, mode=mode, seed=seed, steps=r["steps"], ended=r["ended"],
                           per_group_max={k: round(v, 4) for k, v in r["per_group_max"].items()},
                           grip_max_first10=round(float(g[:10].max()), 4), top_dims=r["top_dims"],
                           verdict=check(r),
                           grip_trace_cpu=np.round(r["cpu"][:, 24:26], 3)[::5].tolist(),
                           grip_trace_mjx=np.round(r["mjx"][:, 24:26], 3)[::5].tolist())
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("cond", "mode", "seed", "steps", "ended", "per_group_max",
                                                      "grip_max_first10", "top_dims", "verdict")}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
