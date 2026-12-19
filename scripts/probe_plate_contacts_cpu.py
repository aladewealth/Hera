"""v0.4.3 probe: which CPU contacts touch the plate during bc_pose closed loop (noise off), and how hard."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import gymnasium as gym, mujoco, numpy as np, jax.numpy as jp
import hera
from hera.actor_obs import actor_state
from eval_bc_cpu import load_actor
mu, _ = load_actor("results/v0.4.2_plate_pose/params_bc_pose.pkl")
cond = sys.argv[1] if len(sys.argv) > 1 else "C"
cfgp = {"C": "configs/condition_C.json", "C_rand": "configs/condition_C_randomized.json"}[cond]
env = gym.make(hera.ENV_ID, config=cfgp, plate_pose_obs=True, plate_pose_noise_pos=0.0, plate_pose_noise_yaw=0.0,
               plate_pose_bias_pos=0.0)
u = env.unwrapped; m, d = u.model, u.data
pb = u.ids.plate_body
tot = {}
for seed in [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,3").split(",")]:
    obs, _ = env.reset(seed=seed)
    for t in range(600):
        x = actor_state(obs).copy(); x[44:58] = 0
        obs, _, term, trunc, info = env.step(np.tanh(np.asarray(mu(jp.asarray(x))[0])).astype(np.float32))
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if pb not in (b1, b2):
                continue
            pg, og = (c.geom1, c.geom2) if b1 == pb else (c.geom2, c.geom1)
            pn = "lip" if m.geom(pg).name.startswith("lip") else m.geom(pg).name
            on = m.geom(og).name or f"{m.body(m.geom_bodyid[og]).name}:mesh{og}"
            if on == "table":
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            k = f"{pn}<->{on}"
            e = tot.setdefault(k, dict(steps=set(), fsum=0.0, fmax=0.0))
            e["steps"].add((seed, t)); e["fsum"] += abs(f6[0]); e["fmax"] = max(e["fmax"], abs(f6[0]))
        if term or trunc:
            break
    print(cond, seed, "success", info["is_success"], "drift", round(1000 * info["max_plate_disp_pos"], 1), flush=True)
for k, e in sorted(tot.items(), key=lambda kv: -kv[1]["fsum"]):
    print(f"{k:55s} steps {len(e['steps']):5d}  mean|fn| {e['fsum'] / max(len(e['steps']), 1):6.2f}  max {e['fmax']:6.1f}")
