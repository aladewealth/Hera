"""v0.4.2: merge per-cell eval_bc_cpu.py outputs and print a markdown table (success / cov % / grasp / stops /
median max drift mm) plus the primary-failure breakdown per cell.

  python scripts/pose_eval_table.py --merge name=dir1 name2=dir2 --out summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CELLS = [(c, m) for c in ("A", "C", "C_rand") for m in ("det", "sto")]


def load_dir(d):
    rows = []
    for f in sorted(Path(d).glob("*.json")):
        if f.name.startswith(("merged", "summary")):
            continue
        try:
            rows += json.load(open(f)).get("episodes", [])
        except Exception:
            pass
    return rows


def cell_stats(rows):
    if not rows:
        return None
    fails, viol = {}, {}
    for r in rows:
        if not r["success"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
        if r["safety_violation"]:
            viol[r["safety_violation"]] = viol.get(r["safety_violation"], 0) + 1
    return dict(n=len(rows), success=sum(r["success"] for r in rows),
                coverage=100 * float(np.mean([r["coverage"] for r in rows])),
                grasp=float(np.mean([r["grasp_frac"] for r in rows])),
                stops=sum(bool(r["safety_violation"]) for r in rows), violations=viol,
                drift_median_mm=float(np.median([r["max_drift_mm"] for r in rows])), failures=fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", nargs="+", required=True, help="name=dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    summ = {}
    for item in a.merge:
        name, d = item.split("=")
        rows = load_dir(d)
        summ[name] = {f"{c} {m}": cell_stats([r for r in rows if r["condition"] == c and r["mode"] == m])
                      for c, m in CELLS}
    names = list(summ)
    print("| cell | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for c, m in CELLS:
        k = f"{c} {m}"
        cells = []
        for n in names:
            s = summ[n][k]
            cells.append("-" if s is None else
                         f'{s["success"]}/{s["n"]}, {s["coverage"]:.1f}, {s["grasp"]:.2f}, {s["stops"]}, '
                         f'{s["drift_median_mm"]:.0f}')
        print(f"| {k} | " + " | ".join(cells) + " |")
    for n in names:
        print(f"\n{n}:")
        for k, s in summ[n].items():
            if s:
                print(f"  {k}: fails {s['failures']} viol {s['violations']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(summ, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
