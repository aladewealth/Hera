"""HERA v0.4: the v0.2 scripted bimanual controller as a pure, vmappable JAX function (privileged teacher).

A line-by-line port of ``hera.controllers.stabilizer.BimanualScriptedController`` (same phases, gains, waypoints,
arrival tests and action layout), so demos and DAgger labels can be produced for thousands of MJX envs at once.
The teacher reads privileged state (plate pose, the env's Cartesian targets, finger forces); the student it teaches
sees only proprioception + contact. Its internal state machine is carried in ``TState`` and is advanced on whatever
state the env is actually in, so it can label states visited by a student (DAgger).

Phases: left  0 approach, 1 descend, 2 close, 3 hold, 4 release, 5 lift, 6 park, 7 done
        right 0 wait, 1 raster, 2 lift, 3 final, 4 done
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from flax import struct
from jax.scipy.spatial.transform import Rotation

from hera.mjx.env import HeraMJXEnv

L_APPROACH, L_DESCEND, L_CLOSE, L_HOLD, L_RELEASE, L_LIFT, L_PARK, L_DONE = range(8)
R_WAIT, R_RASTER, R_LIFT, R_FINAL, R_DONE = range(5)


@struct.dataclass
class TState:
    left: jax.Array          # int32 phase
    right: jax.Array         # int32 phase
    counter: jax.Array
    settle: jax.Array
    right_idx: jax.Array
    raster_steps: jax.Array
    hold_pos: jax.Array      # (3,)
    R_hold: jax.Array        # (3, 3)
    t: jax.Array
    grasp_established: jax.Array


def _rot_error(R_t, R):
    return Rotation.from_matrix(R_t @ R.T).as_rotvec()


def _yaw_of(R):
    return jp.arctan2(R[1, 1], R[0, 1])


def _wrap(a):
    return (a + jp.pi) % (2 * jp.pi) - jp.pi


def _rz(a):
    c, s = jp.cos(a), jp.sin(a)
    z, o = jp.zeros_like(a), jp.ones_like(a)
    return jp.stack([jp.stack([c, -s, z]), jp.stack([s, c, z]), jp.stack([z, z, o])])


def _np_rotvec_to_mat(w):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / (np.linalg.norm(w) + 1e-12), float(np.linalg.norm(w)))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class JaxTeacher:
    def __init__(self, env: HeraMJXEnv, speed=0.005, hover=0.04, press_depth=0.005, line_offsets=(-0.05, 0.0, 0.05),
                 sweep_half=0.045, tol=0.002, max_lead=0.035, grasp_site_above_top=0.023, close_min_steps=12,
                 close_max_steps=60, release_steps=20, settle_steps=25, hold_gain=1.0, hold_max_lead=0.02,
                 plate_gain=1.0, yaw_gain=1.5, max_yaw_lead=0.25, raster_timeout=320):
        from hera.envs.plate_clean_env import R_HOME
        self.env, cfg = env, env.cfg
        self.cfg = cfg
        self.grip_role = cfg.left_role == "grip"
        if cfg.left_role not in ("grip", "park"):
            raise ValueError(f"teacher needs a v0.2 condition (A/B/C); left_role={cfg.left_role!r}")
        self.speed, self.hover, self.press_depth = speed, hover, press_depth
        self.line_offsets, self.sweep_half, self.tol, self.max_lead = line_offsets, sweep_half, tol, max_lead
        self.grasp_site_above_top = grasp_site_above_top
        self.close_min_steps, self.close_max_steps = close_min_steps, close_max_steps
        self.release_steps, self.settle_steps = release_steps, settle_steps
        self.hold_gain, self.hold_max_lead = hold_gain, hold_max_lead
        self.plate_gain, self.yaw_gain, self.max_yaw_lead = plate_gain, yaw_gain, max_yaw_lead
        self.raster_timeout = raster_timeout
        self.R_HOME = jp.array(np.stack(R_HOME))
        y, ga = cfg.grasp_tool_yaw, cfg.grasp_angle
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        tangent = np.array([-np.sin(ga), np.cos(ga), 0.0])
        self.R_grasp = jp.array(_np_rotvec_to_mat(tangent * cfg.grasp_tool_tilt) @ Rz @ R_HOME[0])
        j = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "left/left_finger")
        self.finger_dof = int(env.mj_model.jnt_dofadr[j])
        self.n_wp = 3 + 2 * (len(line_offsets) - 1)

    # ------------------------------------------------------------------ state
    def init(self, hs=None) -> TState:
        i = lambda v: jp.array(v, jp.int32)
        return TState(left=i(L_APPROACH if self.grip_role else L_DONE), right=i(R_WAIT), counter=i(0), settle=i(0),
                      right_idx=i(0), raster_steps=i(0), hold_pos=jp.zeros(3), R_hold=self.R_grasp, t=i(0),
                      grasp_established=jp.zeros((), bool))

    def finished(self, ts: TState):
        return (ts.left == L_DONE) & (ts.right == R_DONE) & (ts.settle >= self.settle_steps)

    # ------------------------------------------------------------------ geometry
    def _plate(self, d):
        cfg = self.cfg
        pp = d.xpos[self.env.si.plate_body]
        top = pp[2] + cfg.plate_half_height
        return pp, top, top + cfg.lip_height

    def _grasp_point(self, d, z):
        cfg = self.cfg
        pp, _, _ = self._plate(d)
        r = cfg.plate_radius - cfg.lip_thickness / 2
        return jp.stack([pp[0] + r * np.cos(cfg.grasp_angle), pp[1] + r * np.sin(cfg.grasp_angle), z])

    def _raster(self, d):
        cfg = self.cfg
        pp, top, _ = self._plate(d)
        u = jp.array([np.cos(cfg.grasp_angle), np.sin(cfg.grasp_angle)])
        v = jp.array([-u[1], u[0]])
        to_w = lambda s, o, z: jp.concatenate([pp[:2] + s * u + o * v, jp.reshape(z, (1,))])
        wps, sgn = [], 1
        for i, o in enumerate(self.line_offsets):
            s0, s1 = -sgn * self.sweep_half, sgn * self.sweep_half
            if i == 0:
                wps += [to_w(s0, o, top + self.hover), to_w(s0, o, top - self.press_depth)]
            else:
                wps += [to_w(s0, o, top - self.press_depth)]
            wps += [to_w(s1, o, top - self.press_depth)]
            sgn = -sgn
        return jp.stack(wps)

    def _move(self, hs, arm, goal, lead=True, speed=None):
        d = hs.data
        p = hs.target_p[arm]
        ee = d.site_xpos[self.env.si.ee_sites[arm]]
        cmd = goal
        if lead:
            cmd = cmd.at[:2].add(jp.clip(1.5 * (goal[:2] - ee[:2]), -self.max_lead, self.max_lead))
        delta = cmd - p
        dist = jp.linalg.norm(delta)
        sp = speed or self.speed
        step = jp.where(dist <= sp, delta, delta / jp.maximum(dist, 1e-12) * sp)
        arrived = (jp.linalg.norm(goal[:2] - ee[:2]) < 2.5 * self.tol) & (jp.abs(goal[2] - p[2]) < self.tol)
        return jp.clip(step / self.cfg.max_pos_step, -1, 1), arrived

    # ------------------------------------------------------------------ policy
    def act(self, hs, ts: TState, feats=None):
        """(action (14,), new TState) for the env state hs (an HState). feats: env._contact_info(hs.data)."""
        env, cfg, si = self.env, self.cfg, self.env.si
        d = hs.data
        feats = env._contact_info(d) if feats is None else feats
        grasped = feats["grasped"]
        t = ts.t + 1
        _, top, lip_top = self._plate(d)
        i32 = lambda v: jp.asarray(v, jp.int32)

        # ---------------- left arm: every branch computed, the active one selected ----------------
        lp = ts.left
        # approach
        dp_ap, arr_ap = self._move(hs, 0, self._grasp_point(d, lip_top + 0.05))
        arr_ap = arr_ap & (jp.linalg.norm(_rot_error(self.R_grasp, hs.target_R[0])) < 0.02)
        # descend
        dp_de, arr_de = self._move(hs, 0, self._grasp_point(d, top + self.grasp_site_above_top), speed=0.004)
        # close
        cnt_close = ts.counter + 1
        fq = d.qvel[self.finger_dof]
        close_done = (grasped & (cnt_close >= self.close_min_steps) & (jp.abs(fq) < 0.01)) | \
                     (cnt_close >= self.close_max_steps)
        ee0 = d.site_xpos[si.ee_sites[0]]
        # hold
        pxy = d.xpos[si.plate_body][:2]
        lead = self.hold_gain * (ts.hold_pos[:2] - ee0[:2]) + self.plate_gain * (hs.plate_xy0 - pxy)
        goal_h = ts.hold_pos.at[:2].add(jp.clip(lead, -self.hold_max_lead, self.hold_max_lead))
        dp_ho, _ = self._move(hs, 0, goal_h, lead=False)
        Rm = d.site_xmat[si.ee_sites[0]].reshape(3, 3)
        Rp = d.xmat[si.plate_body]
        tool_err = _yaw_of(self.R_grasp) - _yaw_of(Rm)
        plate_err = -_wrap(jp.arctan2(Rp[1, 0], Rp[0, 0]) - hs.plate_yaw0)
        yaw_lead = jp.clip(self.yaw_gain * (_wrap(tool_err) + plate_err), -self.max_yaw_lead, self.max_yaw_lead)
        R_hold_new = _rz(yaw_lead) @ self.R_grasp
        # release
        cnt_rel = ts.counter + 1
        # lift
        goal_l = hs.target_p[0].at[2].set(lip_top + 0.06)
        dp_li, arr_li = self._move(hs, 0, goal_l, lead=False)
        # park / done
        park = jp.array(cfg.left_park_pos, jp.float32)
        dp_pa, arr_pa = self._move(hs, 0, park)
        dp_dn, _ = self._move(hs, 0, park, lead=False)

        z3 = jp.zeros(3)
        dpos_l = jp.select([lp == L_APPROACH, lp == L_DESCEND, lp == L_CLOSE, lp == L_HOLD, lp == L_RELEASE,
                            lp == L_LIFT, lp == L_PARK], [dp_ap, dp_de, z3, dp_ho, z3, dp_li, dp_pa], dp_dn)
        open_phase = (lp == L_APPROACH) | (lp == L_DESCEND) | (lp == L_RELEASE) | (lp == L_LIFT) | (lp == L_PARK)
        grip_cmd = jp.where(open_phase | ((lp == L_DONE) & self.grip_role), 1.0, -1.0)
        right_final = (ts.right == R_FINAL) | (ts.right == R_DONE)
        new_left = jp.select(
            [(lp == L_APPROACH) & arr_ap, (lp == L_DESCEND) & arr_de, (lp == L_CLOSE) & close_done,
             (lp == L_HOLD) & right_final, (lp == L_RELEASE) & (cnt_rel >= self.release_steps),
             (lp == L_LIFT) & arr_li, (lp == L_PARK) & arr_pa],
            [i32(L_DESCEND), i32(L_CLOSE), i32(L_HOLD), i32(L_RELEASE), i32(L_LIFT), i32(L_PARK), i32(L_DONE)], lp)
        counter = jp.select([(lp == L_DESCEND) & arr_de, lp == L_CLOSE, (lp == L_HOLD) & right_final,
                             lp == L_RELEASE], [i32(0), cnt_close, i32(0), cnt_rel], ts.counter)
        to_hold = (lp == L_CLOSE) & close_done
        hold_pos = jp.where(to_hold, ee0, ts.hold_pos)
        gest = jp.where(to_hold, grasped, ts.grasp_established)
        R_hold = jp.where(lp == L_HOLD, R_hold_new, ts.R_hold)

        # ---------------- right arm ----------------
        rp = ts.right
        start = (rp == R_WAIT) & ((not self.grip_role) | (new_left == L_HOLD))
        rp_eff = jp.where(start, i32(R_RASTER), rp)
        ridx = jp.where(start, i32(0), ts.right_idx)
        wps = self._raster(d)
        goal_r = wps[jp.minimum(ridx, self.n_wp - 1)]
        dp_ra, arr_ra = self._move(hs, 1, goal_r)
        rsteps = ts.raster_steps + (rp_eff == R_RASTER)
        ridx2 = ridx + (arr_ra & (rp_eff == R_RASTER))
        ra_end = (rp_eff == R_RASTER) & ((ridx2 >= self.n_wp) | (rsteps >= self.raster_timeout))
        goal_rl = hs.target_p[1].at[2].set(lip_top + 0.06)
        dp_rl, arr_rl = self._move(hs, 1, goal_rl, lead=False)
        fin = jp.array(cfg.right_final_pos, jp.float32)
        dp_rf, arr_rf = self._move(hs, 1, fin)
        dp_rd, _ = self._move(hs, 1, fin, lead=False)
        dpos_r = jp.select([rp_eff == R_WAIT, rp_eff == R_RASTER, rp_eff == R_LIFT, rp_eff == R_FINAL],
                           [z3, dp_ra, dp_rl, dp_rf], dp_rd)
        new_right = jp.select([ra_end, (rp_eff == R_LIFT) & arr_rl, (rp_eff == R_FINAL) & arr_rf],
                              [i32(R_LIFT), i32(R_FINAL), i32(R_DONE)], rp_eff)
        raster_steps = rsteps

        # ---------------- rotations ----------------
        R_goal0 = jp.where(new_left == L_HOLD, R_hold,
                           jp.where((new_left == L_APPROACH) | (new_left == L_DESCEND) | (new_left == L_CLOSE)
                                    | (new_left == L_RELEASE) | (new_left == L_LIFT), self.R_grasp, self.R_HOME[0]))
        drot0 = jp.clip(_rot_error(R_goal0, hs.target_R[0]) / cfg.max_rot_step, -1, 1)
        drot1 = jp.clip(_rot_error(self.R_HOME[1], hs.target_R[1]) / cfg.max_rot_step, -1, 1)
        a = jp.concatenate([dpos_l, drot0, grip_cmd[None], dpos_r, drot1, jp.array([-1.0])]).astype(jp.float32)
        settle = ts.settle + ((new_left == L_DONE) & (new_right == R_DONE))
        nts = TState(left=new_left, right=new_right, counter=counter, settle=i32(settle), right_idx=ridx2,
                     raster_steps=raster_steps, hold_pos=hold_pos, R_hold=R_hold, t=t, grasp_established=gest)
        return a, nts
