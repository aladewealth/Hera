"""Safety layer. Interventions (clamping) happen in the env before commands reach the robot;
violations below end the episode, so cleaning reward can never pay for dangerous behaviour."""
from __future__ import annotations

import mujoco
import numpy as np


class SafetyMonitor:
    def __init__(self, model, ids, cfg):
        self.m, self.ids, self.cfg = model, ids, cfg
        self.geom_arm = np.full(model.ngeom, -1)
        for a, bodies in enumerate(ids.arm_bodies):
            for g in range(model.ngeom):
                if model.geom_bodyid[g] in bodies:
                    self.geom_arm[g] = a
        self._f = np.zeros(6)
        self.lo = np.array([model.jnt_range[j, 0] for js in ids.arm_jnt for j in js])
        self.hi = np.array([model.jnt_range[j, 1] for js in ids.arm_jnt for j in js])
        self.qadr = np.concatenate(ids.arm_qpos)

    def max_contact_force(self, d) -> float:
        """Largest normal force over contacts that involve the robot/sponge, excluding same-arm self contacts
        (e.g. the two fingers of one gripper pinching)."""
        fmax = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a1, a2 = self.geom_arm[c.geom1], self.geom_arm[c.geom2]
            if (a1 < 0 and a2 < 0) or (a1 >= 0 and a1 == a2):
                continue
            mujoco.mj_contactForce(self.m, d, i, self._f)
            fmax = max(fmax, abs(self._f[0]))
        return fmax

    def check(self, d) -> str:
        """Return '' when safe, otherwise the name of the violated constraint."""
        if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
            return "sim_unstable"
        for i in range(d.ncon):
            c = d.contact[i]
            a1, a2 = self.geom_arm[c.geom1], self.geom_arm[c.geom2]
            if a1 >= 0 and a2 >= 0 and a1 != a2:
                return "arm_collision"
        if self.max_contact_force(d) > self.cfg.force_limit:
            return "force_limit"
        q = d.qpos[self.qadr]
        tol = 0.05   # hard limits are enforced on q_des; measured overshoot beyond 0.05 rad means something broke
        if np.any(q < self.lo - tol) or np.any(q > self.hi + tol):
            return "joint_limit"
        pq = d.qpos[self.ids.plate_qpos:self.ids.plate_qpos + 7]
        if pq[2] < self.cfg.plate_drop_z:
            return "plate_dropped"
        R = np.zeros(9); mujoco.mju_quat2Mat(R, pq[3:])
        if np.arccos(np.clip(R[8], -1, 1)) > self.cfg.plate_max_tilt:
            return "plate_tilted"
        return ""
