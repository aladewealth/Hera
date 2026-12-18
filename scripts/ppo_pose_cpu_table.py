"""v0.4.2 PPO: CPU recheck table, bc_pose vs PPO checkpoints (per cell: success / coverage / grasp / safety stops /
median max drift mm, plus primary failures). Writes results/v0.4.2_ppo_pose/cpu_recheck_summary.json and prints markdown."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
P = R / "v0.4.2_ppo_pose"
POLICIES = {
    "bc_pose": [R / "v0.4.2_plate_pose/eval_bc_pose.json",
                R / "v0.4.2_plate_pose/eval_bc_pose_C_rand_det_seeds20-39.json",
                P / "cpu_bc_pose_det_seeds40-59.json"],
    "ppo_it70": [P / "cpu_ppo_it70_det.json", P / "cpu_ppo_it70_sto.json",
                 P / "cpu_ppo_it70_C_rand_det_seeds20-39.json", P / "cpu_ppo_it70_det_seeds40-59.json"],
    "ppo_final": [P / "cpu_ppo_final_det.json", P / "cpu_ppo_final_sto.json",
                  P / "cpu_ppo_final_C_rand_det_seeds20-39.json", P / "cpu_ppo_final_det_seeds40-59.json"],
}
CELLS = [("A", "det", "0-19"), ("A", "sto", "0-19"), ("C", "det", "0-19"), ("C", "sto", "0-19"),
         ("C_rand", "det", "0-19"), ("C_rand", "sto", "0-19"), ("C_rand", "det", "20-39"),
         ("C", "det", "40-59"), ("C_rand", "det", "40-59")]


def seeds(s):
    a, b = s.split("-")
    return set(range(int(a), int(b) + 1))


def main():
    out = {}
    for pol, files in POLICIES.items():
        eps = {}
        for f in files:
            if f.exists():
                for e in json.load(open(f))["episodes"]:
                    eps[(e["condition"], e["mode"], e["seed"])] = e
        cells = {}
        for c, m, s in CELLS:
            es = [eps[k] for k in sorted(eps) if k[0] == c and k[1] == m and k[2] in seeds(s)]
            if not es:
                continue
            fails = collections.Counter(e["failure"] for e in es if not e["success"])
            cells[f"{c} {m} {s}"] = dict(
                n=len(es), success=sum(e["success"] for e in es),
                coverage=float(np.mean([e["coverage"] for e in es])),
                grasp=float(np.mean([e["grasp_frac"] for e in es])),
                safety_stops=sum(bool(e["safety_violation"]) for e in es),
                drift_mm_median=float(np.median([e["max_drift_mm"] for e in es])),
                failures=dict(fails.most_common()))
        out[pol] = cells
    json.dump(out, open(P / "cpu_recheck_summary.json", "w"), indent=1)
    pols = list(out)
    print("| cell | " + " | ".join(pols) + " |")
    print("|---|" + "---|" * len(pols))
    for c, m, s in CELLS:
        k = f"{c} {m} {s}"
        row = []
        for p in pols:
            x = out[p].get(k)
            row.append("-" if x is None else f"{x['success']}/{x['n']}, {100 * x['coverage']:.1f}, {x['grasp']:.2f}, "
                       f"{x['safety_stops']}, {x['drift_mm_median']:.0f}")
        print(f"| {k} | " + " | ".join(row) + " |")
    print()
    for p in pols:
        for k, x in out[p].items():
            if x["failures"]:
                print(f"{p} {k}: {x['failures']}")


if __name__ == "__main__":
    main()
