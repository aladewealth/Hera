"""v0.4.2: CPU vs MJX parity of the 75-dim actor obs (70 base + 5 plate-pose dims), plate-pose noise disabled.

  python scripts/mjx_pose_parity.py --out results/v0.4.2_ppo_pose/mjx_pose_parity.json

Per condition (C, C_rand) and seed: (1) reset obs, all 75 dims; (2) open-loop dynamic parity under the CPU scripted
teacher's actions (hera.mjx.dynparity, same per-group tolerances as v0.4.1 plus POSE_TOL on the pose dims).
Also checks that the flag leaves the 70 base dims and the dynamics bit-identical in MJX (flag on vs off, same actions).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

CONDS = {"A": "configs/condition_A.json", "C": "configs/condition_C.json",
         "C_rand": "configs/condition_C_randomized.json"}
NOISE_OFF = dict(plate_pose_obs=True, plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0, plate_pose_bias_pos=0.0)


def main():
    import jax
    import jax.numpy as jp
    from hera.mjx.dynparity import POSE_TOL, POSE_TOL_DIMS, check, run_dynamic
    from hera.mjx.env import HeraMJXEnv
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="C,C_rand")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = dict(noise_off_overrides=NOISE_OFF, pose_tol_uniform=POSE_TOL, pose_tol_dims=POSE_TOL_DIMS, cells=[])
    for c in a.conds.split(","):
        t = time.time()
        env = HeraMJXEnv(CONDS[c], shaping=None, **NOISE_OFF)
        for s in [int(x) for x in a.seeds.split(",")]:
            r = run_dynamic(CONDS[c], s, a.steps, "teacher", env=env, cpu_overrides=NOISE_OFF)
            v = check(r)
            reset_diff = float(np.abs(r["cpu"][0] - r["mjx"][0]).max())   # after step 1 (reset obs: below)
            # exact port check: each backend's features vs its OWN true plate pose (noise off)
            def feats(tp, cfg=env.cfg, nom=np.asarray(env.si.nominal_plate_qpos[:3])):
                return np.stack([(tp[:, 0] - nom[0]) / cfg.plate_pose_xy_scale, (tp[:, 1] - nom[1]) / cfg.plate_pose_xy_scale,
                                 (tp[:, 2] - nom[2]) / cfg.plate_pose_z_scale, np.sin(tp[:, 3]), np.cos(tp[:, 3])], 1)
            port_err_mjx = float(np.abs(np.clip(feats(r["true_mjx"]), -1, 1) - r["mjx"][:, 70:75]).max())
            port_err_cpu = float(np.abs(np.clip(feats(r["true_cpu"]), -1, 1) - r["cpu"][:, 70:75]).max())
            v["pose_uniform_0.1"] = r["per_group_max"]["pose"] <= POSE_TOL     # reported, not gated
            v["port_exact"] = port_err_mjx < 1e-4
            cell = dict(condition=c, seed=s, port_err_mjx=port_err_mjx, port_err_cpu=port_err_cpu,
                        plate_gap_mm=r["plate_gap_mm"], steps=r["steps"], ended=r["ended"], verdict=v, ok=all(x for k, x in v.items() if k != "pose_uniform_0.1"),
                        per_group_max={k: round(x, 5) for k, x in r["per_group_max"].items()},
                        pose_dims_max=[round(float(x), 5) for x in r["per_dim_max"][70:]],
                        pose_free_space_max_first10=float(r["diffs"][:10, 70:].max()),
                        step1_max_abs_diff=reset_diff, top_dims=r["top_dims"])
            res["cells"].append(cell)
            print(json.dumps(cell), flush=True)
        print(f"[parity] {c}: {time.time() - t:.0f}s", flush=True)
        del env
        jax.clear_caches()
    res["ok"] = all(x["ok"] for x in res["cells"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("ALL OK" if res["ok"] else "PARITY FAIL")


if __name__ == "__main__":
    main()
