"""v0.4.3: per-term CPU vs MJX diagnosis on fixed action replays, for one or more MJX contact calibrations.

Modes
  teacher : the CPU scripted teacher's actions (recorded closed loop on CPU) replayed OPEN LOOP in both sims
  bc      : bc_pose closed loop in each sim from the identical reset (det actions, pose noise off)
  bcrep   : bc_pose's CPU actions (recorded closed loop on CPU) replayed open loop in MJX

Per step: sponge-plate normal force (N) and contact count, force-window / tangential-speed / footprint gates, cells
cleaned, coverage, plate xy drift (mm), left pad force, grasp flag, plate-table normal force, plate z.

  python scripts/mjx_calib_diag.py --cond C --seed 0 --mode teacher --steps 300 --calibs "default;cpu_match" \
      --out results/v0.4.3_mjx_calibration/diag_teacher_C0.json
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
KEYS = ("fn", "n", "win", "vtan", "ninside", "cleaned", "cov", "drift", "pad", "grasp", "ptab", "pz", "yaw")


def _r0(st):
    w, x, y, z = st["plate_qpos"][3:7]
    return (2 * (x * y + w * z), 1 - 2 * (y * y + z * z))      # (R10, R00) of the reset quaternion


def cpu_diag(u, st, cov_prev):
    import mujoco
    cfg, d, ids, m = u.cfg, u.data, u.ids, u.model
    fn, _, n = u._contact_sum(u._sponge_plate)
    v6 = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, ids.ee_sites[1], v6, 0)
    ps = d.site_xpos[ids.ee_sites[1]]
    pv = d.qvel[ids.plate_qvel:ids.plate_qvel + 6]
    Rp = d.xmat[ids.plate_body].reshape(3, 3)
    v_plate = pv[:3] + np.cross(Rp @ pv[3:], ps - d.xpos[ids.plate_body])
    nrm = Rp[:, 2]
    vr = v6[3:] - v_plate
    vtan = float(np.linalg.norm(vr - (vr @ nrm) * nrm))
    hx, hy, hz = cfg.sponge_half_size
    Rs, pg = d.geom_xmat[ids.sponge_geom].reshape(3, 3), d.geom_xpos[ids.sponge_geom]
    cells = np.c_[ids.cell_local_xy, np.full(u.n_cells, cfg.plate_half_height)] @ Rp.T + d.xpos[ids.plate_body]
    loc = (cells - pg) @ Rs
    inside = (np.abs(loc[:, 0]) <= hx + 0.01) & (np.abs(loc[:, 1]) <= hy) & (np.abs(loc[:, 2]) <= hz)
    lo, hi = cfg.clean_force_window
    ptab = 0.0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if {c.geom1, c.geom2} == {ids.plate_geom, ids.table_geom}:
            mujoco.mj_contactForce(m, d, i, f6); ptab += abs(f6[0])
    g = u.grasp_state()
    return dict(fn=float(fn), n=int(n), win=bool(n > 0 and lo <= fn <= hi), vtan=vtan, ninside=int(inside.sum()),
                cov=float(u.coverage), cleaned=float(u.coverage - cov_prev),
                drift=float(np.linalg.norm(d.xpos[ids.plate_body][:2] - st["plate_qpos"][:2]) * 1000),
                pad=float(g["gripper_normal_force"]), grasp=bool(g["grasped"]), ptab=float(ptab),
                pz=float(d.xpos[ids.plate_body][2] * 1000),
                yaw=float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0]) - np.arctan2(*_r0(st)))))


def make_mjx_diag(env):
    import jax
    import jax.numpy as jp
    from mujoco import mjx
    si, cfg = env.si, env.cfg

    @jax.jit
    def diag(hs):
        d = hs.data
        m = env._model(hs)
        f = env._contact_info(d)
        s, sb = si.ee_sites[1], si.ee_bodies[1]
        ps = d.site_xpos[s]
        jacp, _ = mjx.jac(m, d, ps, sb)
        v_s = jacp.T @ d.qvel
        pv = d.qvel[si.plate_qvel:si.plate_qvel + 6]
        Rp = d.xmat[si.plate_body]
        pp = d.xpos[si.plate_body]
        v_plate = pv[:3] + jp.cross(Rp @ pv[3:], ps - pp)
        nrm = Rp[:, 2]
        vr = v_s - v_plate
        vtan = jp.linalg.norm(vr - (vr @ nrm) * nrm)
        hx, hy, hz = cfg.sponge_half_size
        Rs, pg = d.geom_xmat[si.sponge_geom].reshape(3, 3), d.geom_xpos[si.sponge_geom]
        cl = jp.concatenate([jp.array(si.cell_local_xy), jp.full((env.n_cells, 1), cfg.plate_half_height)], 1)
        loc = (cl @ Rp.T + pp - pg) @ Rs
        inside = (jp.abs(loc[:, 0]) <= hx + 0.01) & (jp.abs(loc[:, 1]) <= hy) & (jp.abs(loc[:, 2]) <= hz)
        # plate-table normal force
        con, efc = d._impl.contact, d._impl.efc_force
        pt = ((con.geom[:, 0] == si.plate_col_geoms[0]) | (con.geom[:, 1] == si.plate_col_geoms[0])) & \
             ~(jp.any(con.geom[:, :, None] == env._caps[None, None], axis=(1, 2)))
        if env._generic_contacts:
            fnc, _, _, valid = env._contact_forces_generic(con, efc)
        else:
            valid = (con.efc_address >= 0) & (con.dim == 3)
            fnc = efc[jp.clip(con.efc_address, 0)[:, None] + jp.arange(4)[None]].sum(-1) * valid
        ptab = jp.sum(jp.where(pt & valid, fnc, 0.0))
        return dict(fn=f["sponge_fn"], n=f["sponge_n"], win=f["sponge_in_window"], vtan=vtan,
                    ninside=jp.sum(inside), drift=jp.linalg.norm(pp[:2] - hs.plate_xy0) * 1000,
                    pad=jp.sum(f["finger_f"]), grasp=f["grasped"], ptab=ptab, pz=pp[2] * 1000,
                    cov=jp.mean(hs.c), yaw=jp.degrees(jp.arctan2(Rp[1, 0], Rp[0, 0]) - hs.plate_yaw0))
    return diag


def record_cpu_actions(cond, seed, steps, policy=None):
    """Closed-loop CPU run: returns (actions, per-step diag rows, reset state)."""
    import gymnasium as gym
    import hera
    from hera.actor_obs import actor_state
    from hera.controllers.stabilizer import BimanualScriptedController
    from hera.mjx.parity import cpu_reset_state
    env = gym.make(hera.ENV_ID, config=CONDS[cond], **NOISE_OFF)
    u = env.unwrapped
    env.reset(seed=seed)
    st = cpu_reset_state(u, seed)
    obs = st["obs"]
    ctl = BimanualScriptedController(env) if policy is None else None
    A, rows, end = [], [], ""
    for t in range(steps):
        if ctl is not None:
            a = np.asarray(ctl.act(), np.float32)
        else:
            x = actor_state(obs).copy(); x[44:58] = 0.0
            a = np.tanh(np.asarray(policy(x))).astype(np.float32)
        cov_prev = u.coverage
        obs, _, term, trunc, info = env.step(a)
        A.append(a)
        rows.append(cpu_diag(u, st, cov_prev))
        rows[-1]["obs"] = [round(float(v), 4) for v in actor_state(obs)]
        if term or (ctl is not None and ctl.finished):
            end = f"t={t} term={bool(term)} viol={info.get('safety_violation', '')} succ={bool(info['is_success'])}"
            break
    return np.asarray(A), rows, st, end


def run_mjx(cond, st, calib, actions=None, policy=None, steps=300, env_cache={}):
    import jax
    import jax.numpy as jp
    from hera.mjx.env import HeraMJXEnv
    key = (cond, str(calib))
    if key not in env_cache:
        env = HeraMJXEnv(CONDS[cond], shaping=None, zero_prev_action_obs=True, calib=calib, **NOISE_OFF)
        env_cache[key] = (env, jax.jit(env.reset_from), jax.jit(env.step_hs), make_mjx_diag(env))
    env, reset, step, diag = env_cache[key]
    s = reset(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]), st["mass"], st["fric"])
    hs, obs = s.pipeline_state, np.asarray(s.obs["state"])
    rows, end = [], ""
    n = len(actions) if actions is not None else steps
    for t in range(n):
        a = actions[t] if actions is not None else np.tanh(np.asarray(policy(obs)))
        cov_prev = float(jp.mean(hs.c))
        hs, out = step(hs, jp.asarray(a, jp.float32))
        obs = np.asarray(out["obs"]["state"])
        r = {k: (v.item() if hasattr(v, "item") else v) for k, v in jax.device_get(diag(hs)).items()}
        r = {k: (bool(v) if k in ("win", "grasp") else int(v) if k in ("n", "ninside") else float(v))
             for k, v in r.items()}
        r["cleaned"] = r["cov"] - cov_prev
        r["obs"] = [round(float(v), 4) for v in obs]
        rows.append(r)
        if bool(out["terminated"]):
            vc = int(out["vcode"]) if bool(out["violation"]) else 0
            end = f"t={t} viol={HeraMJXEnv.VIOLATIONS[vc]} succ={bool(out['success'])}"
            break
    return rows, end


def summarize(rows):
    if not rows:
        return {}
    R = {k: np.array([r[k] for r in rows], float) for k in KEYS if k in rows[0]}
    con = R["n"] > 0
    out = dict(steps=len(rows), contact_frac=float(con.mean()),
               fn_mean_in_contact=float(R["fn"][con].mean()) if con.any() else 0.0,
               fn_p90=float(np.percentile(R["fn"][con], 90)) if con.any() else 0.0,
               win_frac_of_contact=float(R["win"][con].mean()) if con.any() else 0.0,
               vtan_ok_frac_of_win=float((R["vtan"][R["win"] > 0] >= 0.02).mean()) if (R["win"] > 0).any() else 0.0,
               cov_end=float(R["cov"][-1]), drift_end=float(R["drift"][-1]), drift_max=float(R["drift"].max()),
               pad_mean=float(R["pad"].mean()), grasp_frac=float(R["grasp"].mean()),
               ptab_mean=float(R["ptab"].mean()), yaw_absmax=float(np.abs(R["yaw"]).max()))
    for t in (100, 150, 200, 250, 299):
        if t < len(rows):
            out[f"cov@{t}"] = round(float(R["cov"][t]), 3)
            out[f"drift@{t}"] = round(float(R["drift"][t]), 1)
    return out


def traj_gap(cpu_rows, mjx_rows):
    n = min(len(cpu_rows), len(mjx_rows))
    g = {}
    for k in ("fn", "cov", "drift"):
        c = np.array([r[k] for r in cpu_rows[:n]]); m = np.array([r[k] for r in mjx_rows[:n]])
        g[f"{k}_maxabs"] = float(np.abs(c - m).max())
        g[f"{k}_meanabs"] = float(np.abs(c - m).mean())
    # sponge force compared while both are in contact (smoothed over 10 steps)
    c = np.array([r["fn"] for r in cpu_rows[:n]]); m = np.array([r["fn"] for r in mjx_rows[:n]])
    k = np.ones(10) / 10
    cs, ms = np.convolve(c, k, "same"), np.convolve(m, k, "same")
    both = (c > 0) & (m > 0)
    g["fn_ratio_in_contact"] = float(ms[both].mean() / max(cs[both].mean(), 1e-9)) if both.any() else None
    g["n_compared"] = n
    return g


def main():
    import jax.numpy as jp
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="C")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="teacher", choices=["teacher", "bc", "bcrep"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--calibs", default="default")
    ap.add_argument("--params", default="results/v0.4.2_plate_pose/params_bc_pose.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-rows", action="store_true")
    a = ap.parse_args()
    from hera.mjx.calib import resolve
    pol = None
    if a.mode in ("bc", "bcrep"):
        from eval_bc_cpu import load_actor
        mu, _ = load_actor(a.params)
        pol = lambda x: mu(jp.asarray(x))[0]
    t0 = time.time()
    A, cpu_rows, st, cpu_end = record_cpu_actions(a.cond, a.seed, a.steps, policy=pol)
    res = dict(cond=a.cond, seed=a.seed, mode=a.mode, cpu=dict(end=cpu_end, summary=summarize(cpu_rows)), mjx={})
    print("cpu", cpu_end, json.dumps(res["cpu"]["summary"]), f"{time.time() - t0:.0f}s", flush=True)
    if a.keep_rows:
        res["cpu"]["rows"] = cpu_rows
    for name in a.calibs.split(";"):
        t0 = time.time()
        calib = json.loads(name) if name.startswith("{") else name
        if a.mode == "bc":
            rows, end = run_mjx(a.cond, st, calib, policy=pol, steps=a.steps)
        else:
            rows, end = run_mjx(a.cond, st, calib, actions=A)
        res["mjx"][name] = dict(calib=resolve(calib).as_dict(), end=end, summary=summarize(rows),
                                gap=traj_gap(cpu_rows, rows))
        if "obs" in rows[0]:
            from hera.mjx.calib import dyn_gap, dyn_verdict
            res["mjx"][name]["dyn_gap"] = dyn_gap(cpu_rows, rows)
            res["mjx"][name]["dyn_verdict"] = dyn_verdict(res["mjx"][name]["dyn_gap"])
            print("  dyn", json.dumps(res["mjx"][name]["dyn_gap"]), json.dumps(res["mjx"][name]["dyn_verdict"]))
        if a.keep_rows:
            res["mjx"][name]["rows"] = rows
        print(name, end, json.dumps(res["mjx"][name]["summary"]), json.dumps(res["mjx"][name]["gap"]),
              f"{time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
