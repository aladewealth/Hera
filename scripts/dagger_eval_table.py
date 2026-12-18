"""Merge one eval dir (A.json, C.json, Crd.json, Crs.json from scripts/eval_bc_cpu.py) and print a compact table.
   Run from the repo root: python scripts/dagger_eval_table.py DIR"""
import json,sys,subprocess,numpy as np
# usage: tab.py OUTDIR  -> merges and prints compact table
d=sys.argv[1]
subprocess.run(["python","scripts/eval_bc_cpu.py","--merge",f"{d}/A.json",f"{d}/C.json",f"{d}/Crd.json",f"{d}/Crs.json","--out",f"{d}/merged.json"],capture_output=True)
m=json.load(open(f"{d}/merged.json"))
for c in ["A","C","C_rand"]:
  for mo in ["det","sto"]:
    g=m["aggregate"][c][mo]; eps=[e for e in m["episodes"] if e["condition"]==c and e["mode"]==mo]
    print(f'{c:6s} {mo} {g["success"]:2d}/20 cov {100*g["coverage_mean"]:.1f} grasp {g["grasp_frac_mean"]:.2f} stops {g["safety_terminations"]} {g["violations"]} drift_med {np.median([e["max_drift_mm"] for e in eps]):.0f}mm fails {g["failures"]}')
