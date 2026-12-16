"""Scripted expert ('wiper') for HERA-DualArm-PlateClean-v0.

It is an expert, not a learned policy: it reads privileged simulator state (plate pose, the env's Cartesian targets)
and emits the same normalized 14-dim actions a policy would. Use it for demos / BC data and as a feasibility check.
"""
from __future__ import annotations

import numpy as np

from hera.controllers.ik import rot_error


class ScriptedWiper:
    def __init__(self, env, speed=0.005, hover=0.04, press_depth=0.005, line_offsets=(-0.05, 0.0, 0.05),
                 sweep_half=0.06, tol=0.002, max_lead=0.035, track_plate=True, hold_depth=0.02):
        self.env = env.unwrapped
        self.speed, self.hover, self.press_depth = speed, hover, press_depth
        self.line_offsets, self.sweep_half, self.tol, self.max_lead = line_offsets, sweep_half, tol, max_lead
        self.track_plate, self.hold_depth = track_plate, hold_depth
        self.reset()

    def reset(self):
        self.wp_idx = [0, 0]
        self.waypoints = None

    def _plan(self):
        """World-frame waypoints around the (privileged) plate centre. The plate is round and the dirt region is
        circular, so the raster is world-aligned and ignores plate yaw; the left hold point stays on the back rim."""
        e = self.env
        cfg = e.cfg
        pp = e.data.xpos[e.ids.plate_body].copy()
        top = pp[2] + cfg.plate_half_height
        to_w = lambda x, y, z: np.array([pp[0] + x, pp[1] + y, z])
        r, th = cfg.plate_radius - cfg.hold_inset, cfg.hold_angle
        hold = (r * np.cos(th), r * np.sin(th))
        left = [to_w(*hold, top + self.hover), to_w(*hold, top - self.hold_depth)]
        right = []
        sgn = 1
        for i, y in enumerate(self.line_offsets):
            x0, x1 = -sgn * self.sweep_half, sgn * self.sweep_half
            if i == 0:
                right += [to_w(x0, y, top + self.hover), to_w(x0, y, top - self.press_depth)]
            else:
                right += [to_w(x0, y, top - self.press_depth)]        # shift lines while staying in contact
            right += [to_w(x1, y, top - self.press_depth)]
            sgn = -sgn
        right += [right[-1] + [0, 0, self.hover + self.press_depth]]
        self.waypoints = (left, right)

    def act(self) -> np.ndarray:
        e = self.env
        cfg = e.cfg
        if self.waypoints is None:
            self._plan()
        elif self.track_plate:      # re-plan the wiping raster every step so it follows a plate that slides;
            left = self.waypoints[0]  # the hold point is kept where the left arm first pressed
            self._plan()
            self.waypoints = (left, self.waypoints[1])
        from hera.envs.plate_clean_env import R_HOME
        a = np.zeros(14)
        for arm in range(2):
            wps = self.waypoints[arm]
            p, R = e.targets[arm]
            i = self.wp_idx[arm]
            # left arm waits on the rim until it's holding before the right arm starts
            if arm == 1 and self.wp_idx[0] < len(self.waypoints[0]) - 1:
                i = 0
                goal = wps[0]
            else:
                goal = wps[min(i, len(wps) - 1)]
            ee = e.data.site_xpos[e.ids.ee_sites[arm]]
            # Under sponge friction + servo friction the tool lags its target by 1-2 cm, so the expert closes an
            # outer loop on the measured tool position (in-plane): the target is pushed past the goal until the
            # tool arrives. Advance to the next waypoint only when the tool has arrived.
            lag = np.zeros(3)
            lag[:2] = np.clip(1.5 * (goal[:2] - ee[:2]), -self.max_lead, self.max_lead)
            cmd = goal + lag
            delta = cmd - p
            dist = np.linalg.norm(delta)
            arrived = np.linalg.norm(goal[:2] - ee[:2]) < 2.5 * self.tol and abs(goal[2] - p[2]) < self.tol
            if arrived and i < len(wps) - 1:
                self.wp_idx[arm] += 1
            step = delta if dist <= self.speed else delta / dist * self.speed
            a[7 * arm:7 * arm + 3] = np.clip(step / cfg.max_pos_step, -1, 1)
            a[7 * arm + 3:7 * arm + 6] = np.clip(rot_error(R_HOME[arm], R) / cfg.max_rot_step, -1, 1)
            a[7 * arm + 6] = -1.0                                        # grippers closed
        return a.astype(np.float32)

    @property
    def done(self) -> bool:
        return self.waypoints is not None and self.wp_idx[1] >= len(self.waypoints[1]) - 1 and \
            abs(self.waypoints[1][-1][2] - self.env.targets[1][0][2]) < self.tol
