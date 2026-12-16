"""CPU MuJoCo vs MJX parity (v0.3). Tolerances, not bit-exact: the MJX scene has simplified collisions.

Checks, per condition and seed:
  * same initial state: the MJX env is reset to the CPU env's exact reset state (plate pose, jittered arm joints,
    cleanliness, plate mass/friction), and the observations must agree (actor obs and privileged vector);
  * observation shapes;
  * the v0.2 scripted bimanual controller is run closed loop in both backends; reward sign must follow coverage
    (positive clean reward exactly when coverage rises), coverage must be monotonic, and coverage / success /
    plate drift / safety outcome are reported side by side with tolerances.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

from hera.mjx.env import HeraMJXEnv


TOL = dict(init_obs=1e-4, coverage_points=5.0, drift_mm=10.0)


def verdict(r):
    c, m = r["cpu"], r["mjx"]
    v = dict(init_ok=r["init"]["state_obs_max_abs_diff"] < TOL["init_obs"]
             and r["init"]["privileged_max_abs_diff"] < TOL["init_obs"],
             shapes_ok=r["init"]["cpu_state_shape"] == r["init"]["mjx_state_shape"]
             and r["init"]["cpu_priv_shape"] == r["init"]["mjx_priv_shape"],
             monotonic_ok=r["cpu_checks"]["coverage_monotonic"] and r["mjx_checks"]["coverage_monotonic"],
             reward_sign_ok=r["cpu_checks"]["reward_sign_ok"] and r["mjx_checks"]["reward_sign_ok"],
             success_agree=c["success"] == m["success"],
             coverage_ok=abs(c["coverage"] - m["coverage"]) * 100 <= TOL["coverage_points"],
             drift_ok=abs(c["max_drift_mm"] - m["max_drift_mm"]) <= TOL["drift_mm"])
    v["all_ok"] = all(v.values())
    return v


class MJXShim:
    """Just enough of the CPU env's surface for BimanualScriptedController to drive the MJX env closed loop."""

    def __init__(self, env: HeraMJXEnv, cpu_env):
        self.env, self.cfg = env, env.cfg
        self.model = env.mj_model
        self.ids = cpu_env.ids                      # body / site ids are identical in both models
        self.data = mujoco.MjData(env.mj_model)
        self._step = jax.jit(env.step_hs)
        self.hs = None
        self.last = None

    @property
    def unwrapped(self):
        return self

    def set_state(self, hs):
        self.hs = hs
        mjx.get_data_into(self.data, self.model, hs.data)
        mujoco.mj_kinematics(self.model, self.data)

    @property
    def targets(self):
        p, R = np.asarray(self.hs.target_p), np.asarray(self.hs.target_R)
        return [(p[0], R[0]), (p[1], R[1])]

    @property
    def plate_xy0(self):
        return np.asarray(self.hs.plate_xy0)

    @property
    def plate_yaw0(self):
        return float(self.hs.plate_yaw0)

    def _plate_yaw(self):
        R = self.data.xmat[self.ids.plate_body].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def grasp_state(self):
        if self.last is None:
            f = np.zeros(2)
        else:
            f = np.asarray(self.last["feats"]["finger_f"])
        return {"finger_force": f, "grasped": bool(np.all(f >= self.cfg.grasp_min_force)),
                "gripper_normal_force": float(f.sum())}

    def step(self, action):
        hs, out = self._step(self.hs, jp.asarray(action, jp.float32))
        self.last = out
        self.set_state(hs)
        return out


def cpu_reset_state(cpu_env, seed):
    obs, info = cpu_env.reset(seed=seed)
    u = cpu_env.unwrapped
    d, ids, m = u.data, u.ids, u.model
    return dict(obs=obs, info=info,
                plate_qpos=d.qpos[ids.plate_qpos:ids.plate_qpos + 7].copy(),
                arm_q=np.stack([d.qpos[a].copy() for a in ids.arm_qpos]),
                c=u.c.copy(), mass=float(m.body_mass[ids.plate_body]),
                fric=float(m.pair_friction[ids.pair_plate_table, 0]))


def run_pair(config: str, seed: int = 0, max_steps: int | None = None, env: HeraMJXEnv | None = None):
    import gymnasium as gym
    import hera  # noqa: F401
    from hera.controllers.stabilizer import BimanualScriptedController

    cpu = gym.make(hera.ENV_ID, config=config).unwrapped
    env = env or HeraMJXEnv(config, shaping=None)
    T = max_steps or cpu.cfg.max_episode_steps
    st = cpu_reset_state(cpu, seed)

    # ---------------- initial state
    s0 = jax.jit(env.reset_from)(jp.asarray(st["plate_qpos"]), jp.asarray(st["arm_q"]), jp.asarray(st["c"]),
                                 st["mass"], st["fric"])
    cpu_state = np.concatenate([st["obs"]["proprioception"], st["obs"]["contact"]])
    mjx_state = np.asarray(s0.obs["state"])
    mjx_priv = np.asarray(s0.obs["privileged_state"])[env.state_dim:env.state_dim + env.privileged_dim]
    init = dict(state_obs_max_abs_diff=float(np.max(np.abs(cpu_state - mjx_state))),
                privileged_max_abs_diff=float(np.max(np.abs(st["info"]["privileged"] - mjx_priv))),
                cpu_state_shape=list(cpu_state.shape), mjx_state_shape=list(mjx_state.shape),
                cpu_priv_shape=list(st["info"]["privileged"].shape), mjx_priv_shape=[env.privileged_dim])

    # ---------------- closed-loop scripted controller, CPU
    t0 = time.time()
    ctl = BimanualScriptedController(cpu)
    cpu_cov, cpu_rew_clean = [], []
    cpu_out = {}
    for t in range(T):
        _, r, term, trunc, info = cpu.step(ctl.act())
        cpu_cov.append(info["coverage"]); cpu_rew_clean.append(info["reward_terms"]["clean"])
        if term or ctl.finished:
            break
    cpu_out = dict(steps=t + 1, coverage=info["coverage"], success=bool(info["is_success"]),
                   violation=info["safety_violation"], max_drift_mm=1000 * info["max_plate_disp_pos"],
                   max_yaw_deg=float(np.degrees(info["max_plate_disp_yaw"])),
                   grasp_established=ctl.summary()["grasp_established"], left_phase=ctl.left_phase,
                   right_phase=ctl.right_phase, final_state_ok=bool(info["final_state_ok"]),
                   wall_s=time.time() - t0)

    # ---------------- closed-loop scripted controller, MJX
    t0 = time.time()
    shim = MJXShim(env, cpu)
    shim.set_state(s0.pipeline_state)
    ctl = BimanualScriptedController(shim)
    mj_cov, mj_rew_clean = [], []
    for t in range(T):
        out = shim.step(ctl.act())
        mj_cov.append(float(out["coverage"])); mj_rew_clean.append(float(out["metrics"]["r_clean"]))
        if bool(out["terminated"]) or ctl.finished:
            break
    hs = shim.hs
    mjx_out = dict(steps=t + 1, coverage=float(out["coverage"]), success=bool(out["success"]),
                   violation=HeraMJXEnv.VIOLATIONS[int(out["vcode"])] if bool(out["violation"]) else "",
                   max_drift_mm=1000 * float(hs.max_disp_pos), max_yaw_deg=float(np.degrees(hs.max_disp_yaw)),
                   grasp_established=ctl.summary()["grasp_established"], left_phase=ctl.left_phase,
                   right_phase=ctl.right_phase,
                   final_state_ok=bool(out["metrics"]["final_state_ok"] > 0 or env._final_state_ok(
                       hs.data, out["feats"])),
                   wall_s=time.time() - t0)

    c0 = float(np.mean(st["c"]))

    def checks(cov, rc):
        cov, rc = np.asarray(cov), np.asarray(rc)
        gain = np.diff(np.concatenate([[c0], cov]))
        # 1e-6 slack: c0 is a float64 mean, the MJX coverage a float32 mean (matters when initial dirt is random)
        return dict(coverage_monotonic=bool(np.all(gain >= -1e-6)),
                    reward_sign_ok=bool(np.all((rc > 1e-5) == (gain > 1e-6)) and np.all(rc >= -1e-5)))

    return dict(config=config, seed=seed, init=init, cpu=cpu_out, mjx=mjx_out,
                cpu_checks=checks(cpu_cov, cpu_rew_clean), mjx_checks=checks(mj_cov, mj_rew_clean),
                cpu_coverage_curve=[round(x, 4) for x in cpu_cov[::10]],
                mjx_coverage_curve=[round(x, 4) for x in mj_cov[::10]])
