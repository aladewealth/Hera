"""HERA v0.2 scripted bimanual controller: left arm stabilises the plate by grasping its rim lip, right arm wipes.

Like the v0.1 ScriptedWiper this is an *expert*, not a learned policy: it reads privileged simulator state (plate pose,
the env's Cartesian targets, finger contacts) and emits the same normalised 14-dim action a policy would.

Design rules (from the v0.2 plan):
  * The 90 % coverage threshold is an EVALUATION number. This controller never reads coverage; it always runs its
    full plan (approach -> grasp -> full raster -> release -> park) and then reports `finished`.
  * Hard collision constraints live in the env's safety layer, not here and not in the reward. The plan is laid out
    so the arms never share space: the left arm grasps the plate on the side nearest its own base (world -x, so
    ALOHA's finger axis is radial to the lip there) and the right arm wipes from the +x side.

Left-arm roles (cfg.left_role): "grip" (condition C) runs the stabiliser; "park" (A, B) leaves the arm parked.
"""
from __future__ import annotations

import numpy as np

from hera.controllers.ik import rot_error

def _yaw_of(R):
    """Heading of the tool's y axis in the world xy plane (tool x points down in every pose used here)."""
    return float(np.arctan2(R[1, 1], R[0, 1]))


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


LEFT_PHASES = ("approach", "descend", "close", "hold", "release", "lift", "park", "done")
RIGHT_PHASES = ("wait", "raster", "lift", "final", "done")


class BimanualScriptedController:
    def __init__(self, env, speed=0.005, hover=0.04, press_depth=0.005, line_offsets=(-0.05, 0.0, 0.05),
                 sweep_half=0.045, tol=0.002, max_lead=0.035, grasp_site_above_top=0.023, close_min_steps=12,
                 close_max_steps=60, release_steps=20, settle_steps=25, hold_gain=1.0, hold_max_lead=0.02, plate_gain=1.0, yaw_gain=1.5,
                 max_yaw_lead=0.25, raster_timeout=320):
        self.env = env.unwrapped
        self.speed, self.hover, self.press_depth = speed, hover, press_depth
        self.line_offsets, self.sweep_half, self.tol, self.max_lead = line_offsets, sweep_half, tol, max_lead
        self.grasp_site_above_top = grasp_site_above_top       # site z over plate top; fingertips ~4 mm above it
        self.close_min_steps, self.close_max_steps = close_min_steps, close_max_steps
        self.release_steps, self.settle_steps = release_steps, settle_steps
        self.hold_gain, self.hold_max_lead = hold_gain, hold_max_lead
        self.plate_gain, self.yaw_gain, self.max_yaw_lead = plate_gain, yaw_gain, max_yaw_lead
        self.raster_timeout = raster_timeout   # steps; a plate that keeps escaping (condition B) can't be chased forever
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        role = self.env.cfg.left_role
        if role not in ("grip", "park"):
            raise ValueError(f"BimanualScriptedController needs a v0.2 condition (A/B/C); left_role={role!r}")
        self.role = role
        self.left_phase = "approach" if role == "grip" else "done"
        self.right_phase = "wait"
        self.counter = 0
        self.settle = 0
        self.right_wp = None
        self.right_idx = 0
        self.hold_pos = None
        self.grasp_established = False   # set once both fingers press the lip
        self.grasp_step = None
        self.grasp_lost_steps = 0        # steps in "hold" without a valid grasp
        self.t = 0
        self.raster_steps = 0
        self.raster_aborted = False
        from hera.envs.plate_clean_env import R_HOME
        y = self.env.cfg.grasp_tool_yaw
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        from hera.controllers.ik import rotvec_to_mat
        ga = self.env.cfg.grasp_angle
        tangent = np.array([-np.sin(ga), np.cos(ga), 0.0])
        # finger axis radial to the lip at the grasp point, tool leaned outward about the rim tangent
        self.R_grasp = rotvec_to_mat(tangent * self.env.cfg.grasp_tool_tilt) @ Rz @ R_HOME[0]
        self.R_hold = self.R_grasp

    @property
    def finished(self) -> bool:
        return self.left_phase == "done" and self.right_phase == "done" and self.settle >= self.settle_steps

    # ------------------------------------------------------------------ geometry
    def _plate(self):
        e = self.env
        pp = e.data.xpos[e.ids.plate_body].copy()
        top = pp[2] + e.cfg.plate_half_height
        return pp, top, top + e.cfg.lip_height

    def _grasp_point(self, z):
        cfg = self.env.cfg
        pp, _, _ = self._plate()
        r = cfg.plate_radius - cfg.lip_thickness / 2
        return np.array([pp[0] + r * np.cos(cfg.grasp_angle), pp[1] + r * np.sin(cfg.grasp_angle), z])

    def _raster(self):
        """Boustrophedon raster. Strokes run along the grasp axis (plate centre -> grasp point), so sponge drag is
        mostly radial to the grasp and is taken by the fingers' normal force and the arm's stiffness instead of
        twisting the plate about the grasp (v0.2 finding: strokes across that axis yawed the plate by ~0.6 rad).
        The same raster is used in every condition so the A/B/C comparison is fair."""
        cfg = self.env.cfg
        pp, top, _ = self._plate()
        u = np.array([np.cos(cfg.grasp_angle), np.sin(cfg.grasp_angle)])   # stroke direction
        v = np.array([-u[1], u[0]])                                         # line offset direction
        to_w = lambda s, o, z: np.array([*(pp[:2] + s * u + o * v), z])
        wps, sgn = [], 1
        for i, o in enumerate(self.line_offsets):
            s0, s1 = -sgn * self.sweep_half, sgn * self.sweep_half
            if i == 0:
                wps += [to_w(s0, o, top + self.hover), to_w(s0, o, top - self.press_depth)]
            else:
                wps += [to_w(s0, o, top - self.press_depth)]
            wps += [to_w(s1, o, top - self.press_depth)]
            sgn = -sgn
        return wps

    # ------------------------------------------------------------------ motion primitive
    def _move(self, arm, goal, lead=True, speed=None):
        """Cartesian step toward goal. With lead=True the target is pushed past the goal in xy until the measured
        tool arrives (closes an outer loop around servo/friction lag). Returns (dpos action, arrived)."""
        e = self.env
        p, _ = e.targets[arm]
        ee = e.data.site_xpos[e.ids.ee_sites[arm]]
        cmd = goal.copy()
        if lead:
            cmd[:2] += np.clip(1.5 * (goal[:2] - ee[:2]), -self.max_lead, self.max_lead)
        delta = cmd - p
        dist = np.linalg.norm(delta)
        sp = speed or self.speed
        step = delta if dist <= sp else delta / dist * sp
        arrived = np.linalg.norm(goal[:2] - ee[:2]) < 2.5 * self.tol and abs(goal[2] - p[2]) < self.tol
        return np.clip(step / e.cfg.max_pos_step, -1, 1), arrived

    # ------------------------------------------------------------------ policy
    def act(self) -> np.ndarray:
        from hera.envs.plate_clean_env import R_HOME
        e = self.env
        cfg = e.cfg
        self.t += 1
        a = np.zeros(14)
        _, top, lip_top = self._plate()

        # ---------------- left arm ----------------
        grip_cmd = -1.0                                   # closed
        ph = self.left_phase
        if ph == "approach":                              # above the lip, gripper open, tool yawed to the lip
            grip_cmd = 1.0
            dpos, arrived = self._move(0, self._grasp_point(lip_top + 0.05))
            arrived = arrived and np.linalg.norm(rot_error(self.R_grasp, e.targets[0][1])) < 0.02
            if arrived:
                self.left_phase = "descend"
        elif ph == "descend":                             # straddle the lip with open fingers
            grip_cmd = 1.0
            dpos, arrived = self._move(0, self._grasp_point(top + self.grasp_site_above_top), speed=0.004)
            if arrived:
                self.left_phase, self.counter = "close", 0
        elif ph == "close":                               # close and wait for a real two-finger grasp
            dpos = np.zeros(3)
            self.counter += 1
            g = e.grasp_state()
            fq = e.data.qvel[self._finger_dof()]          # fingers have stopped closing
            if (g["grasped"] and self.counter >= self.close_min_steps and abs(fq) < 0.01) or \
                    self.counter >= self.close_max_steps:
                self.grasp_established = g["grasped"]
                self.grasp_step = self.t
                self.hold_pos = e.data.site_xpos[e.ids.ee_sites[0]].copy()
                self.left_phase = "hold"
        elif ph == "hold":                                # hold the grasp; actively push back against drift
            # Outer loop on top of the joint servos (whose wrist_rotate gain is only 10.4 Nm/rad in Menagerie):
            # position lead from (a) tool lag and (b) privileged plate drift; yaw lead from tool yaw error and plate
            # yaw drift. Both clipped, so the stabiliser can never command a large jump.
            ee = e.data.site_xpos[e.ids.ee_sites[0]]
            pxy = e.data.xpos[e.ids.plate_body][:2]
            lead = self.hold_gain * (self.hold_pos[:2] - ee[:2]) + self.plate_gain * (e.plate_xy0 - pxy)
            goal = self.hold_pos.copy()
            goal[:2] += np.clip(lead, -self.hold_max_lead, self.hold_max_lead)
            dpos, _ = self._move(0, goal, lead=False)
            Rm = e.data.site_xmat[e.ids.ee_sites[0]].reshape(3, 3)
            tool_err = _yaw_of(self.R_grasp) - _yaw_of(Rm)
            plate_err = -((e._plate_yaw() - e.plate_yaw0 + np.pi) % (2 * np.pi) - np.pi)
            yaw_lead = float(np.clip(self.yaw_gain * (_wrap(tool_err) + plate_err), -self.max_yaw_lead,
                                     self.max_yaw_lead))
            self.R_hold = _rz(yaw_lead) @ self.R_grasp
            if not e.grasp_state()["grasped"]:
                self.grasp_lost_steps += 1
            if self.right_phase in ("final", "done"):    # release only after the wipe is over and the sponge is up
                self.left_phase, self.counter = "release", 0
        elif ph == "release":
            grip_cmd = 1.0
            dpos = np.zeros(3)
            self.counter += 1
            if self.counter >= self.release_steps:
                self.left_phase = "lift"
        elif ph == "lift":
            grip_cmd = 1.0
            goal = e.targets[0][0].copy(); goal[2] = lip_top + 0.06
            dpos, arrived = self._move(0, goal, lead=False)
            if arrived:
                self.left_phase = "park"
        elif ph == "park":
            grip_cmd = 1.0
            dpos, arrived = self._move(0, np.array(cfg.left_park_pos, float))
            if arrived:
                self.left_phase = "done"
        else:                                             # done / parked: hold the parked pose
            grip_cmd = 1.0 if self.role == "grip" else -1.0
            goal = np.array(cfg.left_park_pos, float)
            dpos, _ = self._move(0, goal, lead=False)
        a[0:3] = dpos
        a[6] = grip_cmd

        # ---------------- right arm ----------------
        ph = self.right_phase
        if ph == "wait":
            dpos = np.zeros(3)
            if self.role == "park" or self.left_phase == "hold":
                self.right_phase, self.right_idx = "raster", 0
        if self.right_phase == "raster":
            wps = self._raster()                         # re-planned each step: follows a plate that slides
            goal = wps[min(self.right_idx, len(wps) - 1)]
            dpos, arrived = self._move(1, goal)
            self.raster_steps += 1
            if arrived:
                self.right_idx += 1
                if self.right_idx >= len(wps):
                    self.right_phase = "lift"
            if self.right_phase == "raster" and self.raster_steps >= self.raster_timeout:
                self.raster_aborted = True                # plan could not be completed (not a coverage decision)
                self.right_phase = "lift"
        elif ph == "lift":
            goal = e.targets[1][0].copy(); goal[2] = lip_top + 0.06
            dpos, arrived = self._move(1, goal, lead=False)
            if arrived:
                self.right_phase = "final"
        elif ph == "final":
            dpos, arrived = self._move(1, np.array(cfg.right_final_pos, float))
            if arrived:
                self.right_phase = "done"
        elif ph == "done":
            dpos, _ = self._move(1, np.array(cfg.right_final_pos, float), lead=False)
        a[7:10] = dpos
        a[13] = -1.0                                      # sponge is tool-mounted; right gripper stays closed

        R_goal = [R_HOME[0], R_HOME[1]]
        if self.left_phase == "hold":
            R_goal[0] = self.R_hold
        elif self.left_phase in ("approach", "descend", "close", "release", "lift"):
            R_goal[0] = self.R_grasp
        for arm in range(2):
            a[7 * arm + 3:7 * arm + 6] = np.clip(rot_error(R_goal[arm], e.targets[arm][1]) / cfg.max_rot_step,
                                                 -1, 1)
        if self.left_phase == "done" and self.right_phase == "done":
            self.settle += 1
        return a.astype(np.float32)

    def _finger_dof(self):
        e = self.env
        import mujoco
        j = mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_JOINT, "left/left_finger")
        return int(e.model.jnt_dofadr[j])

    def summary(self) -> dict:
        return dict(left_phase=self.left_phase, right_phase=self.right_phase, grasp_established=self.grasp_established,
                    grasp_step=self.grasp_step, grasp_lost_steps=self.grasp_lost_steps, steps=self.t,
                    raster_steps=self.raster_steps, raster_aborted=self.raster_aborted)
