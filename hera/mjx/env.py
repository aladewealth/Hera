"""HERA-DualArm-PlateClean on MJX (JAX), v0.3.

A batched, jittable port of ``hera.envs.plate_clean_env`` for GPU training with Brax PPO. It mirrors the v0.2 env:
same scene and physics parameters (minus the collision simplifications in ``hera/mjx/model.py``), the same 14-dim
Cartesian-delta action mapped through damped-least-squares IK (in JAX) onto Menagerie's joint position servos, the
same safety interventions (workspace box, 4 cm leash, 6 cm tool separation) and terminations (arm collision, force
limit, joint limit, plate dropped/tilted, unstable sim), the same cleanliness rule (force window + tangential speed +
footprint), the same 3-term reward + safety penalty, and the same v0.2 success definition.

Observations are a dict, as Brax PPO's asymmetric actor-critic expects:
  "state"            actor input, real sensors only: proprioception (58) + contact (12)          = 70
  "privileged_state" critic input: state + v0.2 privileged vector (37) + extras (10)              = 117
Dense shaping terms (``Shaping``) are added to the reward for training; evaluation metrics never use them.

All episode bookkeeping lives inside ``pipeline_state`` (an ``HState``), so Brax's AutoResetWrapper, which swaps
the whole pipeline_state back to the first reset state, resets it correctly.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env as BraxEnv
from flax import struct
from jax.scipy.spatial.transform import Rotation
from mujoco import mjx

from hera.config import HERAConfig
from hera.mjx import compat  # noqa: F401  (v0.4.2 plane-cylinder contact fix, applied on import)
from hera.mjx.model import build_mjx_model

GRIP_CLOSED, GRIP_OPEN = 0.002, 0.037


@dataclass(frozen=True)
class Shaping:
    """Dense shaping for training only (logged with every run). v0.2's evaluation success metric is unchanged.
    Potential terms are differences Phi(s') - Phi(s), so they can't be farmed by hovering."""
    w_reach_right: float = 5.0   # potential: -dist(sponge face, nearest point of the dirt disk on the plate top)
    w_reach_left: float = 5.0    # potential, grip conditions only: -dist(left tool site, lip point under the tool)
    w_grasp: float = 0.01        # per step with a two-pad grasp (grip conditions), while coverage < success_coverage
    w_contact: float = 0.01      # per step with sponge force inside the cleaning window, while coverage < success
    w_clear: float = 5.0         # potential once coverage >= success: -(tool height shortfall) - 0.05*grasped
    w_success: float = 0.05      # per step while the full v0.2 success condition holds
    # v0.4.2 PPO-from-bc_pose terms (default 0, so every earlier run is unchanged)
    w_still_v: float = 0.0       # per step during the hold: -w * tanh(|plate v_xy| / 2 cm/s)
    w_still_w: float = 0.0       # per step during the hold: -w * tanh(|plate yaw rate| / 0.2 rad/s)
    w_still_d: float = 0.0       # per step during the hold: -w * (xy displacement from start / stability_pos_tol)^2
    w_arm_collision: float = 0.0  # extra one-off penalty when an arm_collision safety stop fires (on top of v0.2's)

    def as_dict(self):
        return dataclasses.asdict(self)


@struct.dataclass
class HState:
    data: mjx.Data
    target_p: jax.Array      # (2, 3)
    target_R: jax.Array      # (2, 3, 3)
    q_des: jax.Array         # (2, 6)
    prev_action: jax.Array   # (14,)
    c: jax.Array             # (N,) cleanliness
    steps: jax.Array         # int32
    plate_xy0: jax.Array     # (2,)
    plate_yaw0: jax.Array
    max_dev: jax.Array
    max_disp_pos: jax.Array
    max_disp_yaw: jax.Array
    violated: jax.Array      # bool, any safety violation so far
    success_any: jax.Array   # bool
    plate_mass: jax.Array
    plate_fric: jax.Array
    phi_reach: jax.Array
    phi_clear: jax.Array
    gate_prev: jax.Array     # coverage >= success at the previous step
    interventions: jax.Array
    pose_key: jax.Array      # (2,) uint32, v0.4.2 plate-pose obs noise stream (unused when the flag is off)
    pose_bias: jax.Array     # (3,) per-episode xyz bias of the plate-pose estimate
    rand_flag: jax.Array     # 1.0 if this episode's reset was randomized (C_rand), else 0.0


def _rotvec_to_mat(w):
    return Rotation.from_rotvec(w).as_matrix()


def _rot_error(R_t, R):
    """World-frame rotation vector taking R to R_t (as hera.controllers.ik.rot_error)."""
    return Rotation.from_matrix(R_t @ R.T).as_rotvec()


def _yaw(R):
    return jp.arctan2(R[1, 0], R[0, 0])


def _wrap(a):
    return (a + jp.pi) % (2 * jp.pi) - jp.pi


class HeraMJXEnv(BraxEnv):
    """Brax-compatible env (duck-typed to brax.envs.base.Env: reset/step/observation_size/action_size/backend).

    Args:
      config: HERA config (path, dict or HERAConfig), e.g. "configs/condition_C.json".
      shaping: Shaping weights, or None for the plain v0.2 reward.
      episode_length: steps per episode (defaults to cfg.max_episode_steps); used for 'last step' metrics.
    """

    def __init__(self, config=None, shaping: Shaping | None = Shaping(), episode_length: int | None = None,
                 iterations: int = 8, ls_iterations: int = 8, max_geom_pairs: int = 8, max_contact_points: int = 24,
                 n_substeps: int | None = None, timestep: float | None = None, zero_prev_action_obs: bool = False,
                 rand_prob: float | None = None, calib=None, **overrides):
        self.cfg = cfg = HERAConfig.from_any(config, **overrides)
        if cfg.condition not in ("A", "C"):
            raise ValueError("the MJX port covers conditions A (pinned) and C (free + grip), incl. C+randomized")
        self.shaping = shaping
        self.episode_length = int(episode_length or cfg.max_episode_steps)
        self.mj_model, self.si, self.cpu_model = build_mjx_model(
            cfg, iterations=iterations, ls_iterations=ls_iterations, max_geom_pairs=max_geom_pairs,
            max_contact_points=max_contact_points, timestep=timestep, calib=calib)
        # v0.4.3: MJX contact calibration towards the CPU env (hera.mjx.calib; None = v0.4.2 model, bit for bit)
        from hera.mjx.calib import DEFAULT as _CAL_DEFAULT, resolve as _cal_resolve
        self.calib = _cal_resolve(calib)
        self._generic_contacts = self.calib != _CAL_DEFAULT
        self.mjx_model = mjx.put_model(self.mj_model)
        self.n_substeps = int(n_substeps or max(1, round(cfg.control_dt / self.mj_model.opt.timestep)))
        self.pinned = cfg.curriculum == "plate_fixed"
        self.grip = cfg.left_role == "grip"
        self.randomized = cfg.curriculum == "plate_randomized"
        # v0.4.2: rand_prob mixes C and C_rand in one batch (each reset is randomized with this probability);
        # None keeps the config's own choice.
        self.rand_prob = rand_prob
        if rand_prob is not None and self.pinned:
            raise ValueError("rand_prob needs a free plate (condition C config)")
        self.zero_prev_action_obs = bool(zero_prev_action_obs)
        self.n_cells = len(self.si.cell_local_xy)
        # home pose: exactly the CPU env's IK solution (same initial state as v0.2)
        from hera.envs.plate_clean_env import HERADualArmPlateCleanEnv
        cpu = HERADualArmPlateCleanEnv(config=cfg)
        self.home_q = np.stack(cpu.home_q)
        cpu.close()
        si = self.si
        self._ws_lo, self._ws_hi = jp.array(cfg.workspace_lo), jp.array(cfg.workspace_hi)
        self._ik_lo = jp.array(si.jlo + cfg.joint_limit_margin).reshape(2, 6)
        self._ik_hi = jp.array(si.jhi - cfg.joint_limit_margin).reshape(2, 6)
        # contact-pair bookkeeping (geom ids)
        self._pads = jp.array(si.pad_geoms)
        self._caps = jp.array(si.sponge_col_geoms)
        self._plate_geoms = jp.array(si.plate_col_geoms)
        self._robot_geoms = jp.concatenate([self._pads, self._caps])
        self.proprio_dim = 12 + 12 + 2 + 18 + 14      # q, qd, grippers, 2 x (pos + 6D rot), prev action = 58
        self.contact_dim = 12
        self.privileged_dim = 16 + self.n_cells
        self.base_state_dim = self.proprio_dim + self.contact_dim                   # 70
        # v0.4.2: noisy plate-pose estimate appended to the ACTOR obs only (as the CPU env's cfg.plate_pose_obs)
        self.plate_pose_dim = (5 + (3 if cfg.plate_pose_vel else 0)) if cfg.plate_pose_obs else 0
        self.state_dim = self.base_state_dim + self.plate_pose_dim
        self.critic_dim = self.base_state_dim + self.privileged_dim + 10          # 117, unchanged by the flag

    # ------------------------------------------------------------------ brax Env interface
    @property
    def observation_size(self):
        return {"state": (self.state_dim,), "privileged_state": (self.critic_dim,)}

    @property
    def action_size(self) -> int:
        return 14

    @property
    def backend(self) -> str:
        return "mjx"

    @property
    def unwrapped(self):
        return self

    # ------------------------------------------------------------------ model with per-env plate parameters
    def _model(self, hs: HState):
        m = self.mjx_model
        pb, si = self.si.plate_body, self.si
        return m.replace(
            body_mass=m.body_mass.at[pb].set(hs.plate_mass),
            body_inertia=m.body_inertia.at[pb].set(jp.array(si.nominal_plate_inertia) * hs.plate_mass
                                                   / si.nominal_plate_mass),
            pair_friction=m.pair_friction.at[si.pair_plate_table, :2].set(hs.plate_fric),
        )

    # ------------------------------------------------------------------ reset
    def reset(self, rng: jax.Array):
        from brax.envs.base import State
        cfg, si = self.cfg, self.si
        k = jax.random.split(rng, 8)
        pq = jp.array(si.nominal_plate_qpos)
        mass = jp.array(si.nominal_plate_mass)
        fric = jp.array(cfg.plate_table_friction)
        c = jp.zeros(self.n_cells)
        rand_flag = jp.float32(self.randomized)
        if self.randomized or self.rand_prob is not None:
            pq_r = pq.at[:2].add(jax.random.uniform(k[0], (2,), minval=-cfg.rand_xy, maxval=cfg.rand_xy))
            yaw = jax.random.uniform(k[1], (), minval=-cfg.rand_yaw, maxval=cfg.rand_yaw)
            pq_r = pq_r.at[3:].set(jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)]))
            mass_r = jax.random.uniform(k[2], (), minval=cfg.rand_mass[0], maxval=cfg.rand_mass[1])
            fric_r = jax.random.uniform(k[3], (), minval=cfg.rand_table_friction[0],
                                        maxval=cfg.rand_table_friction[1])
            c_r = jax.random.uniform(k[4], (self.n_cells,), minval=cfg.rand_initial_dirt[0],
                                     maxval=cfg.rand_initial_dirt[1])
            if self.rand_prob is not None:
                flag = jax.random.uniform(jax.random.fold_in(rng, 104729)) < self.rand_prob
                rand_flag = flag.astype(jp.float32)
            else:
                flag = jp.bool_(True)
            pq, c = jp.where(flag, pq_r, pq), jp.where(flag, c_r, c)
            mass, fric = jp.where(flag, mass_r, mass), jp.where(flag, fric_r, fric)
        q0 = jp.array(self.home_q)
        if cfg.reset_noise:
            q0 = q0 + jax.random.uniform(k[5], q0.shape, minval=-cfg.reset_noise_joint, maxval=cfg.reset_noise_joint)
            if not self.pinned:
                pq = pq.at[:2].add(jax.random.uniform(k[6], (2,), minval=-cfg.reset_noise_plate_xy,
                                                      maxval=cfg.reset_noise_plate_xy))
                dyaw = jax.random.uniform(k[7], (), minval=-cfg.reset_noise_plate_yaw, maxval=cfg.reset_noise_plate_yaw)
                qz = jp.array([jp.cos(dyaw / 2), 0.0, 0.0, jp.sin(dyaw / 2)])
                pq = pq.at[3:].set(_quat_mul(qz, pq[3:]))
        # plate-pose noise stream from its own fold of rng: the draws above are identical with the flag on/off
        return self.reset_from(pq, q0, c, mass, fric, pose_key=jax.random.fold_in(rng, 7919), rand_flag=rand_flag)

    def reset_from(self, plate_qpos, arm_q, c, mass=None, fric=None, pose_key=None, rand_flag=None):
        """Reset to a given plate pose, arm joints (2, 6) and cleanliness (used by reset and the parity test).
        pose_key: PRNG key of the plate-pose obs noise (per-episode bias + per-step noise); default PRNGKey(0)."""
        from brax.envs.base import State
        cfg, si = self.cfg, self.si
        mass = jp.asarray(si.nominal_plate_mass if mass is None else mass, dtype=float)
        fric = jp.asarray(cfg.plate_table_friction if fric is None else fric, dtype=float)
        pose_key = jax.random.PRNGKey(0) if pose_key is None else pose_key
        pose_bias = cfg.plate_pose_bias_pos * jax.random.normal(jax.random.fold_in(pose_key, 0), (3,))
        rand_flag = jp.float32(self.randomized) if rand_flag is None else jp.asarray(rand_flag, jp.float32)
        d = mjx.make_data(self.mjx_model)
        qpos = d.qpos.at[si.plate_qpos:si.plate_qpos + 7].set(plate_qpos)
        ctrl = d.ctrl
        for a in range(2):
            qpos = qpos.at[si.arm_qpos[a]].set(arm_q[a])
            ctrl = ctrl.at[si.arm_act[a]].set(arm_q[a])
            qpos = qpos.at[si.finger_qpos[a]].set(GRIP_CLOSED).at[si.finger_qpos[a] + 1].set(GRIP_CLOSED)
            ctrl = ctrl.at[si.gripper_act[a]].set(GRIP_CLOSED)
        eq = d.eq_active.at[si.plate_eq].set(self.pinned)
        d = d.replace(qpos=qpos, ctrl=ctrl, eq_active=eq)
        hs0 = HState(data=d, target_p=jp.zeros((2, 3)), target_R=jp.tile(jp.eye(3), (2, 1, 1)),
                     q_des=jp.asarray(arm_q, dtype=float), prev_action=jp.zeros(14), c=jp.asarray(c, dtype=float),
                     steps=jp.array(0, jp.int32), plate_xy0=jp.zeros(2), plate_yaw0=jp.zeros((), jp.float32),
                     max_dev=jp.zeros((), jp.float32), max_disp_pos=jp.zeros((), jp.float32), max_disp_yaw=jp.zeros((), jp.float32),
                     violated=jp.zeros((), bool), success_any=jp.zeros((), bool), plate_mass=mass, plate_fric=fric,
                     phi_reach=jp.zeros((), jp.float32), phi_clear=jp.zeros((), jp.float32), gate_prev=jp.zeros((), bool),
                     interventions=jp.array(0, jp.int32), pose_key=pose_key, pose_bias=pose_bias,
                     rand_flag=rand_flag)
        m = self._model(hs0)
        d = mjx.forward(m, d)
        ee_p, ee_R = self._ee(d)
        R = d.xmat[si.plate_body]
        hs = hs0.replace(data=d, target_p=ee_p, target_R=ee_R, plate_xy0=d.xpos[si.plate_body][:2], plate_yaw0=_yaw(R))
        feats = self._contact_info(d)
        cov = jp.mean(hs.c)
        hs = hs.replace(phi_reach=self._phi_reach(hs), phi_clear=self._phi_clear(hs, feats),
                        gate_prev=cov >= cfg.success_coverage)
        obs = self._obs(hs, feats)
        metrics = {k: jp.zeros((), jp.float32) for k in self.metric_names()}
        return State(pipeline_state=hs, obs=obs, reward=jp.zeros((), jp.float32), done=jp.zeros((), jp.float32), metrics=metrics,
                     info={})

    # ------------------------------------------------------------------ step
    def step(self, state, action):
        hs, out = self.step_hs(state.pipeline_state, action)
        done = out["terminated"].astype(float)
        return state.replace(pipeline_state=hs, obs=out["obs"], reward=out["reward"], done=done,
                             metrics={**state.metrics, **out["metrics"]})

    def step_hs(self, hs: HState, action):
        cfg, si = self.cfg, self.si
        m = self._model(hs)
        d = hs.data
        a = jp.clip(action, -1.0, 1.0)
        u = a.reshape(2, 7)
        ee_p, _ = self._ee(d)
        # Cartesian targets + safety interventions (workspace box, leash to the measured tool)
        p = hs.target_p + u[:, :3] * cfg.max_pos_step
        R = jax.vmap(lambda w, Rk: _rotvec_to_mat(w) @ Rk)(u[:, 3:6] * cfg.max_rot_step, hs.target_R)
        p_c = jp.clip(p, self._ws_lo, self._ws_hi)
        off = p_c - ee_p
        n = jp.linalg.norm(off, axis=-1, keepdims=True)
        p_c = jp.where(n > cfg.target_leash, ee_p + off * (cfg.target_leash / jp.maximum(n, 1e-9)), p_c)
        interv = jp.sum(jp.any(jp.abs(p_c - p) > 1e-9, axis=-1))
        # tool-target separation (xy) intervention
        dxy = p_c[1, :2] - p_c[0, :2]
        nd = jp.linalg.norm(dxy)
        udir = jp.where(nd > 1e-9, dxy / jp.maximum(nd, 1e-9), jp.array([1.0, 0.0]))
        push = jp.maximum(cfg.min_tool_separation - nd, 0.0) / 2
        p_c = p_c.at[0, :2].add(-udir * push).at[1, :2].add(udir * push)
        interv = interv + (push > 0)
        grip = GRIP_CLOSED + (u[:, 6] + 1) / 2 * (GRIP_OPEN - GRIP_CLOSED)
        # IK (DLS) -> joint servo targets
        q_des = self._ik(m, d, hs.q_des, p_c, R)
        ctrl = d.ctrl
        for k in range(2):
            ctrl = ctrl.at[si.arm_act[k]].set(q_des[k]).at[si.gripper_act[k]].set(grip[k])
        d = d.replace(ctrl=ctrl)
        d = jax.lax.fori_loop(0, self.n_substeps, lambda _, dd: mjx.step(m, dd), d)

        steps = hs.steps + 1
        feats = self._contact_info(d)
        # cleanliness
        cov_prev = jp.mean(hs.c)
        c = self._clean(m, d, hs.c, feats)
        cov = jp.mean(c)
        # safety
        violation, vcode = self._safety(d, feats)
        violated = hs.violated | violation
        # plate stability
        Rp = d.xmat[si.plate_body]
        pxy = d.xpos[si.plate_body][:2]
        dyaw = jp.abs(_wrap(_yaw(Rp) - hs.plate_yaw0))
        tilt = jp.arccos(jp.clip(Rp[2, 2], -1, 1))
        dpos = jp.linalg.norm(pxy - hs.plate_xy0)
        dev = jp.minimum(jp.maximum(dpos / cfg.stability_pos_tol, jp.maximum(dyaw, tilt) / cfg.stability_rot_tol), 1.0)
        dev = jp.where(self.pinned, 0.0, dev)
        max_dev = jp.maximum(hs.max_dev, dev)
        hs2 = hs.replace(data=d, target_p=p_c, target_R=R, q_des=q_des, prev_action=a, c=c, steps=steps,
                         max_dev=max_dev, max_disp_pos=jp.maximum(hs.max_disp_pos, dpos),
                         max_disp_yaw=jp.maximum(hs.max_disp_yaw, dyaw), violated=violated,
                         interventions=hs.interventions + interv.astype(jp.int32))
        # v0.2 reward (3 terms + safety)
        r_clean = cfg.w_clean * (cov - cov_prev)
        r_stab = -cfg.w_stability * dev
        r_energy = -cfg.w_energy * jp.mean(a ** 2)
        r_safety = jp.where(violation, -cfg.safety_penalty, 0.0)
        # v0.2 success
        fs_ok = self._final_state_ok(d, feats)
        success = (~violated) & (cov >= cfg.success_coverage) & (max_dev < 1.0)
        if cfg.require_final_state:
            success = success & fs_ok
        # shaping (training only)
        sh = self.shaping
        gate = cov >= cfg.success_coverage
        pv = d.qvel[si.plate_qvel:si.plate_qvel + 6]
        hold = ((feats["grasped"] | feats["sponge_contact"]) & (not self.pinned)).astype(jp.float32)
        phi_r = self._phi_reach(hs2)
        phi_c = self._phi_clear(hs2, feats)
        if sh is not None:
            s_reach = phi_r - hs.phi_reach
            s_grasp = sh.w_grasp * (feats["grasped"] & ~gate) * float(self.grip)
            s_contact = sh.w_contact * (feats["sponge_in_window"] & ~gate)
            s_clear = sh.w_clear * (phi_c - hs.phi_clear) * (gate & hs.gate_prev)
            s_success = sh.w_success * success
            s_still = -hold * (sh.w_still_v * jp.tanh(jp.linalg.norm(pv[:2]) / 0.02)
                               + sh.w_still_w * jp.tanh(jp.abs((Rp @ pv[3:])[2]) / 0.2)
                               + sh.w_still_d * (dpos / cfg.stability_pos_tol) ** 2)
            s_col = -sh.w_arm_collision * (violation & (vcode == 2))
        else:
            s_reach = s_grasp = s_contact = s_clear = s_success = s_still = s_col = jp.zeros((), jp.float32)
        reward = (r_clean + r_stab + r_energy + r_safety + s_reach + s_grasp + s_contact + s_clear + s_success
                  + s_still + s_col)
        hs2 = hs2.replace(phi_reach=phi_r, phi_clear=phi_c, gate_prev=gate, success_any=hs.success_any | success)
        terminated = violation | (success & cfg.terminate_on_success)
        last = terminated | (steps >= self.episode_length)
        lastf = last.astype(float)
        metrics = {
            "coverage_final": cov * lastf,
            "success_final": success.astype(float) * lastf,
            "success_first": (success & ~hs.success_any).astype(float),
            "safety_term": violation.astype(float),
            "plate_drift_mm": hs2.max_disp_pos * 1000 * lastf,
            "plate_yaw_deg": jp.degrees(hs2.max_disp_yaw) * lastf,
            "grasp_frac": feats["grasped"].astype(float) / self.episode_length,
            "sponge_contact_frac": feats["sponge_contact"].astype(float) / self.episode_length,
            "final_state_ok": fs_ok.astype(float) * lastf,
            "violation_code": vcode.astype(float) * violation,
            "r_clean": r_clean, "r_stability": r_stab, "r_energy": r_energy, "r_safety": r_safety,
            "s_reach": s_reach, "s_grasp": s_grasp, "s_contact": s_contact, "s_clear": s_clear,
            "s_success": s_success, "s_still": s_still, "s_collision": s_col,
            "hold_frac": hold / self.episode_length,
        }
        one = jp.ones((), jp.float32)                    # strips JAX weak types (scan carries must match reset)
        metrics = {k: v * one for k, v in metrics.items()}
        out = dict(obs=self._obs(hs2, feats), reward=reward * one, terminated=terminated, metrics=metrics,
                   success=success, coverage=cov, violation=violation, vcode=vcode, feats=feats, dev=dev)
        return hs2, out

    @staticmethod
    def metric_names():
        return ("coverage_final", "success_final", "success_first", "safety_term", "plate_drift_mm",
                "plate_yaw_deg", "grasp_frac", "sponge_contact_frac", "final_state_ok", "violation_code",
                "r_clean", "r_stability", "r_energy", "r_safety", "s_reach", "s_grasp", "s_contact", "s_clear",
                "s_success", "s_still", "s_collision", "hold_frac")

    VIOLATIONS = ("", "sim_unstable", "arm_collision", "force_limit", "joint_limit", "plate_dropped", "plate_tilted")

    # ------------------------------------------------------------------ pieces
    def _ee(self, d):
        s = self.si.ee_sites
        return d.site_xpos[s], d.site_xmat[s].reshape(2, 3, 3)

    def _ik(self, m, d, q_des, p_t, R_t):
        """Damped-least-squares IK on a kinematics-only copy (same as hera.controllers.ik.DualArmIK.solve)."""
        cfg, si = self.cfg, self.si
        lam2 = cfg.ik_damping ** 2

        def it(_, q):
            qpos = d.qpos
            for a in range(2):
                qpos = qpos.at[si.arm_qpos[a]].set(q[a])
            dk = mjx.kinematics(m, d.replace(qpos=qpos))
            dk = mjx.com_pos(m, dk)
            out = []
            for a in range(2):
                s = si.ee_sites[a]
                err = jp.concatenate([p_t[a] - dk.site_xpos[s], _rot_error(R_t[a], dk.site_xmat[s].reshape(3, 3))])
                jacp, jacr = mjx.jac(m, dk, dk.site_xpos[s], si.ee_bodies[a])
                J = jp.concatenate([jacp.T, jacr.T])[:, si.arm_dof[a]]
                dq = J.T @ jp.linalg.solve(J @ J.T + lam2 * jp.eye(6), err)
                dq = jp.clip(dq, -cfg.ik_max_dq, cfg.ik_max_dq)
                out.append(jp.clip(q[a] + dq, self._ik_lo[a], self._ik_hi[a]))
            return jp.stack(out)

        return jax.lax.fori_loop(0, cfg.ik_iters, it, q_des)

    def _contact_info(self, d):
        """Per-pair-type contact forces from MJX's fixed-size contact arrays (all contacts are condim 3)."""
        con = d._impl.contact
        efc = d._impl.efc_force
        g1, g2 = con.geom[:, 0], con.geom[:, 1]
        addr = con.efc_address
        if self._generic_contacts:
            fn, ft1, ft2, valid = self._contact_forces_generic(con, efc)
        else:                                            # v0.4.2 path (pyramidal, condim 3), kept bit-identical
            valid = (addr >= 0) & (con.dim == 3)
            rows = jp.clip(addr, 0)[:, None] + jp.arange(4)[None]
            pyr = efc[rows] * valid[:, None]
            fn = pyr.sum(-1)
            ft1 = (pyr[:, 0] - pyr[:, 1]) * con.friction[:, 0]
            ft2 = (pyr[:, 2] - pyr[:, 3]) * con.friction[:, 1]
        f_world = jp.einsum("ci,cij->cj", jp.stack([fn, ft1, ft2], -1), con.frame.reshape(-1, 3, 3))
        active = valid & (con.dist < 0)
        isin = lambda g, s: jp.any(g[:, None] == s[None], axis=1)
        plate1, plate2 = isin(g1, self._plate_geoms), isin(g2, self._plate_geoms)
        sponge_plate = (isin(g1, self._caps) & plate2) | (isin(g2, self._caps) & plate1)
        pad_plate = [((g1 == p) & plate2) | ((g2 == p) & plate1) for p in self.si.pad_geoms]
        left_plate = pad_plate[0] | pad_plate[1]
        robot = isin(g1, self._robot_geoms) | isin(g2, self._robot_geoms)

        def agg(mask):
            mk = mask & valid
            return (jp.sum(fn * mk), jp.sum(f_world * mk[:, None], 0), jp.sum(mask & active))

        sp_fn, sp_fw, sp_n = agg(sponge_plate)
        if self._generic_contacts and self.calib.sponge_force_sign != 1.0:
            sp_fw = sp_fw * self.calib.sponge_force_sign          # v0.4.3: CPU contact-ordering sign (see calib)
        lp_fn, lp_fw, lp_n = agg(left_plate)
        if self._generic_contacts and self.calib.left_count_cap is not None:
            lp_n = jp.minimum(lp_n, self.calib.left_count_cap)    # v0.4.3: CPU-like contact count (see calib)
        finger_f = jp.stack([jp.sum(fn * (pm & valid)) for pm in pad_plate])
        fmax = jp.max(jp.where(robot & valid, jnp_abs(fn), 0.0))
        lo, hi = self.cfg.clean_force_window
        return dict(sponge_fn=sp_fn, sponge_fw=sp_fw, sponge_n=sp_n, left_fn=lp_fn, left_fw=lp_fw, left_n=lp_n,
                    finger_f=finger_f, grasped=jp.all(finger_f >= self.cfg.grasp_min_force),
                    sponge_contact=sp_n > 0, sponge_in_window=(sp_n > 0) & (sp_fn >= lo) & (sp_fn <= hi),
                    robot_plate=jp.any((sponge_plate | left_plate) & active), fmax=fmax)

    def _contact_forces_generic(self, con, efc):
        """v0.4.3: normal / tangential contact forces for any cone and condim 3 or 4 (as mj_contactForce)."""
        addr = con.efc_address
        valid = (addr >= 0) & (con.dim >= 3)
        base = jp.clip(addr, 0)[:, None]
        if self.mj_model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
            r = efc[base + jp.arange(3)[None]] * valid[:, None]
            return r[:, 0], r[:, 1], r[:, 2], valid
        nrow = 2 * (con.dim - 1)                         # pyramid edges: 4 (condim 3) or 6 (condim 4)
        r = efc[base + jp.arange(6)[None]] * (valid[:, None] & (jp.arange(6)[None] < nrow[:, None]))
        fn = r.sum(-1)
        ft1 = (r[:, 0] - r[:, 1]) * con.friction[:, 0]
        ft2 = (r[:, 2] - r[:, 3]) * con.friction[:, 1]
        return fn, ft1, ft2, valid

    def _clean(self, m, d, c, feats):
        cfg, si = self.cfg, self.si
        s, sb = si.ee_sites[1], si.ee_bodies[1]
        ps = d.site_xpos[s]
        jacp, _ = mjx.jac(m, d, ps, sb)
        v_s = jacp.T @ d.qvel
        pv = d.qvel[si.plate_qvel:si.plate_qvel + 6]
        Rp = d.xmat[si.plate_body]
        pp = d.xpos[si.plate_body]
        v_plate = pv[:3] + jp.cross(Rp @ pv[3:], ps - pp)
        nrm = Rp[:, 2]
        v_rel = v_s - v_plate
        v_tan = jp.linalg.norm(v_rel - (v_rel @ nrm) * nrm)
        hx, hy, hz = cfg.sponge_half_size
        Rs, pg = d.geom_xmat[si.sponge_geom].reshape(3, 3), d.geom_xpos[si.sponge_geom]
        cl = jp.concatenate([jp.array(si.cell_local_xy), jp.full((self.n_cells, 1), cfg.plate_half_height)], 1)
        cells = cl @ Rp.T + pp
        loc = (cells - pg) @ Rs
        inside = (jp.abs(loc[:, 0]) <= hx + 0.01) & (jp.abs(loc[:, 1]) <= hy) & (jp.abs(loc[:, 2]) <= hz)
        ok = feats["sponge_in_window"] & (v_tan >= cfg.clean_min_tangential_speed)
        return jp.where(ok & inside, jp.minimum(1.0, c + cfg.clean_rate), c)

    def proxy_min_distance(self, d):
        si = self.si
        b = si.proxy_body
        cen = d.xpos[b] + jp.einsum("pij,pj->pi", d.xmat[b].reshape(-1, 3, 3), jp.array(si.proxy_local))
        L, R = cen[si.proxy_arm == 0], cen[si.proxy_arm == 1]
        rl, rr = jp.array(si.proxy_r[si.proxy_arm == 0]), jp.array(si.proxy_r[si.proxy_arm == 1])
        dist = jp.linalg.norm(L[:, None] - R[None], axis=-1) - rl[:, None] - rr[None]
        return jp.min(dist)

    def _safety(self, d, feats):
        cfg, si = self.cfg, self.si
        unstable = ~(jp.all(jp.isfinite(d.qpos)) & jp.all(jp.isfinite(d.qvel)))
        arm_col = self.proxy_min_distance(d) < 0.0
        force = feats["fmax"] > cfg.force_limit
        q = jp.concatenate([d.qpos[si.arm_qpos[0]], d.qpos[si.arm_qpos[1]]])
        jl = jp.any(q < si.jlo - 0.05) | jp.any(q > si.jhi + 0.05)
        pq = d.qpos[si.plate_qpos:si.plate_qpos + 7]
        dropped = pq[2] < cfg.plate_drop_z
        Rz = 1 - 2 * (pq[4] ** 2 + pq[5] ** 2) / jp.maximum(jp.sum(pq[3:] ** 2), 1e-9)
        tilted = jp.arccos(jp.clip(Rz, -1, 1)) > cfg.plate_max_tilt
        checks = jp.stack([unstable, arm_col, force, jl, dropped, tilted])
        code = jp.where(jp.any(checks), jp.argmax(checks) + 1, 0)
        return jp.any(checks), code

    def _final_state_ok(self, d, feats):
        cfg, si = self.cfg, self.si
        lip_top = d.xpos[si.plate_body][2] + cfg.plate_half_height + cfg.lip_height
        tools_up = jp.all(d.site_xpos[si.ee_sites][:, 2] >= lip_top + cfg.final_clearance)
        qd = jp.concatenate([d.qvel[si.arm_dof[0]], d.qvel[si.arm_dof[1]]])
        return tools_up & (~feats["robot_plate"]) & (jp.max(jp.abs(qd)) <= cfg.final_max_qvel)

    def _phi_reach(self, hs):
        if self.shaping is None:
            return jp.zeros((), jp.float32)
        cfg, si, d, sh = self.cfg, self.si, hs.data, self.shaping
        pp = d.xpos[si.plate_body]
        top = pp[2] + cfg.plate_half_height
        ps = d.site_xpos[si.ee_sites[1]]
        off = ps[:2] - pp[:2]
        n = jp.linalg.norm(off)
        near = pp[:2] + off * jp.minimum(1.0, cfg.region_radius / jp.maximum(n, 1e-9))
        d_r = jp.linalg.norm(ps - jp.concatenate([near, top[None]]))
        phi = -sh.w_reach_right * d_r
        if self.grip:
            pl = d.site_xpos[si.ee_sites[0]]
            offl = pl[:2] - pp[:2]
            nl = jp.maximum(jp.linalg.norm(offl), 1e-9)
            r_lip = cfg.plate_radius - cfg.lip_thickness / 2
            lip_pt = jp.concatenate([pp[:2] + offl / nl * r_lip, (top + 0.023)[None]])  # scripted grasp height
            phi = phi - sh.w_reach_left * jp.linalg.norm(pl - lip_pt)
        return phi

    def _phi_clear(self, hs, feats):
        if self.shaping is None:
            return jp.zeros((), jp.float32)
        cfg, si, d = self.cfg, self.si, hs.data
        lip_top = d.xpos[si.plate_body][2] + cfg.plate_half_height + cfg.lip_height
        z = d.site_xpos[si.ee_sites][:, 2]
        short = jp.sum(jp.maximum(lip_top + cfg.final_clearance + 0.01 - z, 0.0))
        return -short - 0.05 * feats["robot_plate"]

    # ------------------------------------------------------------------ observations
    def _obs(self, hs, feats):
        cfg, si, d = self.cfg, self.si, hs.data
        q = jp.concatenate([d.qpos[si.arm_qpos[0]], d.qpos[si.arm_qpos[1]]])
        qd = jp.concatenate([d.qvel[si.arm_dof[0]], d.qvel[si.arm_dof[1]]])
        grip = d.qpos[si.finger_qpos] / 0.041 * 2 - 1
        ctr, half = (self._ws_hi + self._ws_lo) / 2, (self._ws_hi - self._ws_lo) / 2
        ee = []
        for s in si.ee_sites:
            R = d.site_xmat[s].reshape(3, 3)
            ee += [(d.site_xpos[s] - ctr) / half, R[:, 0], R[:, 1]]
        proprio = jp.concatenate([2 * (q - si.jlo) / (si.jhi - si.jlo) - 1, jp.tanh(qd / 5.0), grip, *ee,
                                  hs.prev_action])
        proprio = jp.clip(proprio, -1, 1)
        contact = jp.concatenate([
            jp.stack([(feats["left_n"] > 0).astype(float), jp.tanh(feats["left_fn"] / 20.0)]),
            jp.tanh(feats["left_fw"] / 20.0), jp.tanh(feats["left_n"] / 4.0)[None],
            jp.stack([(feats["sponge_n"] > 0).astype(float), jp.tanh(feats["sponge_fn"] / 20.0)]),
            jp.tanh(feats["sponge_fw"] / 20.0), jp.tanh(feats["sponge_n"] / 4.0)[None]])
        state = jp.concatenate([proprio, contact])
        actor = state
        if self.zero_prev_action_obs:                   # v0.4.1 copycat fix (bc_noprev / bc_pose were trained so)
            actor = actor.at[44:58].set(0.0)
        if self.plate_pose_dim:
            actor = jp.concatenate([actor, self._plate_pose_estimate(hs)])
        pq = d.qpos[si.plate_qpos:si.plate_qpos + 7]
        pv = d.qvel[si.plate_qvel:si.plate_qvel + 6]
        priv = jp.concatenate([pq[:3] - jp.array(si.nominal_plate_qpos[:3]), pq[3:], pv,
                               d.site_xpos[si.ee_sites[1]] - pq[:3], hs.c])
        cov = jp.mean(hs.c)
        extras = jp.stack([feats["grasped"].astype(float), jp.tanh(feats["finger_f"][0] / 20.0),
                           jp.tanh(feats["finger_f"][1] / 20.0), cov, hs.steps / self.episode_length,
                           hs.plate_mass / 0.4, hs.plate_fric / 0.25, float(self.pinned), hs.max_dev,
                           hs.rand_flag])
        return {"state": actor, "privileged_state": jp.concatenate([state, priv, extras])}

    def plate_pose_true(self, hs):
        """Noise-free (x, y, z, yaw, vx, vy, yaw_rate) of the plate (as the CPU env's plate_pose_true)."""
        si, d = self.si, hs.data
        pv = d.qvel[si.plate_qvel:si.plate_qvel + 6]
        Rp = d.xmat[si.plate_body]
        p = d.xpos[si.plate_body]
        return jp.concatenate([p, _yaw(Rp)[None], pv[:2], (Rp @ pv[3:])[2:3]])

    def _plate_pose_estimate(self, hs):
        """v0.4.2 perception-like plate estimate, same features/noise model as the CPU env: true pose + per-episode
        xyz bias (hs.pose_bias, drawn at reset) + fresh Gaussian noise each step. The per-step key folds in the step
        count and the plate's x position bits, so episodes replayed from the same auto-reset state still get fresh
        noise. The noise stream differs from the CPU env's numpy rng (same distribution, not the same samples)."""
        cfg, si = self.cfg, self.si
        tp = self.plate_pose_true(hs)
        bits = jax.lax.bitcast_convert_type(tp[0].astype(jp.float32), jp.uint32)
        k = jax.random.fold_in(jax.random.fold_in(hs.pose_key, hs.steps + 1), bits)
        n = jax.random.normal(k, (7,))
        nom = jp.array(si.nominal_plate_qpos[:3])
        p = tp[:3] + hs.pose_bias + cfg.plate_pose_noise_pos * n[:3]
        yaw = tp[3] + cfg.plate_pose_noise_yaw * n[3]
        f = [(p[0] - nom[0]) / cfg.plate_pose_xy_scale, (p[1] - nom[1]) / cfg.plate_pose_xy_scale,
             (p[2] - nom[2]) / cfg.plate_pose_z_scale, jp.sin(yaw), jp.cos(yaw)]
        if cfg.plate_pose_vel:
            v = tp[4:6] + cfg.plate_pose_noise_vel * n[4:6]
            w = tp[6] + cfg.plate_pose_noise_yawrate * n[6]
            f += [jp.tanh(v[0] / cfg.plate_pose_vel_scale), jp.tanh(v[1] / cfg.plate_pose_vel_scale),
                  jp.tanh(w / cfg.plate_pose_yawrate_scale)]
        return jp.clip(jp.stack(f), -1.0, 1.0)


def jnp_abs(x):
    return jp.abs(x)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return jp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
