"""CPU MuJoCo vs MJX parity for HERA v0.3 (see hera/mjx/parity.py for what is checked).

  python scripts/mjx_parity.py                                  # A, C, C_rand x seeds 0-2 -> results/v0.3_mjx_parity.json
  python scripts/mjx_parity.py --conditions C --seeds 0 --out /tmp/p.json

Tolerances (not bit-exact; the MJX scene has simplified collisions):
  initial observation |diff| < 1e-4; coverage monotonic and reward sign consistent in both backends;
  scripted-controller success must agree; final coverage within 5 points; plate drift within 10 mm.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hera.mjx.env import HeraMJXEnv  # noqa: E402
from hera.mjx.parity import TOL, run_pair, verdict  # noqa: E402

CONFIGS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
           "C_rand": "configs/condition_C_randomized.json"}
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", default="A,C,C_rand")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out", default=str(ROOT / "results" / "v0.3_mjx_parity.json"))
    p.add_argument("--calib", default=None, help="v0.4.3 MJX contact calibration (hera.mjx.calib preset, e.g. cpu_match)")
    a = p.parse_args()
    out = Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else {"tolerances": TOL, "runs": []}
    for cond in a.conditions.split(","):
        env = HeraMJXEnv(str(ROOT / CONFIGS[cond]), shaping=None, calib=a.calib)   # one env (one jit) per condition
        for seed in [int(s) for s in a.seeds.split(",")]:
            t = time.time()
            r = run_pair(str(ROOT / CONFIGS[cond]), seed, env=env)
            r["condition"] = cond
            r["config"] = CONFIGS[cond]
            r["verdict"] = verdict(r)
            results["runs"] = [x for x in results["runs"] if not (x["condition"] == cond and x["seed"] == seed)]
            results["runs"].append(r)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, indent=1))
            c, m = r["cpu"], r["mjx"]
            print(f"{cond} seed {seed}: cpu cov {c['coverage']:.3f} succ {c['success']} drift {c['max_drift_mm']:.1f}mm"
                  f" | mjx cov {m['coverage']:.3f} succ {m['success']} drift {m['max_drift_mm']:.1f}mm "
                  f"viol '{m['violation']}' | {r['verdict']} | {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
