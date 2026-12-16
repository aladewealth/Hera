"""Damped-least-squares differential IK for the two ALOHA arms.

The controller keeps a desired joint vector q_des per arm and solves IK on a private MjData (kinematics only),
so the physics state is never touched. Joint position servos (Menagerie actuators) then track q_des.
"""
from __future__ import annotations

import mujoco
import numpy as np


def rotvec_to_mat(w: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / (np.linalg.norm(w) + 1e-12), float(np.linalg.norm(w)))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rot_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking R to R_target."""
    Re = R_target @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.flatten())
    w = np.zeros(3)
    mujoco.mju_quat2Vel(w, q, 1.0)
    return w


class DualArmIK:
    def __init__(self, model: mujoco.MjModel, ids, damping=0.05, max_dq=0.15, margin=0.02):
        self.m, self.ids = model, ids
        self.d = mujoco.MjData(model)
        self.damping, self.max_dq = damping, max_dq
        self.lo = [model.jnt_range[j, 0] + margin for j in ids.arm_jnt]
        self.hi = [model.jnt_range[j, 1] - margin for j in ids.arm_jnt]
        self._jp = np.zeros((3, model.nv)); self._jr = np.zeros((3, model.nv))
        self.limit_clips = 0

    def fk(self, qpos_full: np.ndarray):
        self.d.qpos[:] = qpos_full
        mujoco.mj_kinematics(self.m, self.d)
        return [(self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()) for s in self.ids.ee_sites]

    def solve(self, qpos_full: np.ndarray, q_des: list, targets: list, iters: int = 3) -> list:
        """qpos_full: full physics qpos (for the plate etc). q_des: per-arm 6-vectors (warm start).
        targets: per-arm (pos, R). Returns new per-arm q_des (joint-limit clipped)."""
        d = self.d
        d.qpos[:] = qpos_full
        out = [q.copy() for q in q_des]
        for _ in range(iters):
            for a in range(2):
                d.qpos[self.ids.arm_qpos[a]] = out[a]
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            for a in range(2):
                s = self.ids.ee_sites[a]
                p_t, R_t = targets[a]
                err = np.concatenate([p_t - d.site_xpos[s], rot_error(R_t, d.site_xmat[s].reshape(3, 3))])
                mujoco.mj_jacSite(self.m, d, self._jp, self._jr, s)
                J = np.vstack([self._jp, self._jr])[:, self.ids.arm_dof[a]]
                dq = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(6), err)
                dq = np.clip(dq, -self.max_dq, self.max_dq)
                q_new = out[a] + dq
                clipped = np.clip(q_new, self.lo[a], self.hi[a])
                self.limit_clips += int(np.any(clipped != q_new))
                out[a] = clipped
        return out
