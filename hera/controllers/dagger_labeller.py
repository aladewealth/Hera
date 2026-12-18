"""State-synchronised v0.2 teacher for DAgger labelling (v0.4.1 phase 1).

The v0.2 scripted controller is a phase machine whose transitions assume that IT drove the robot: e.g. it leaves
"approach" only when its own commanded target reaches the approach pose with the exact grasp orientation. When a
student drives the robot, the student often grasps without ever satisfying that test, so the plain teacher stays in
"approach" the whole episode and labels every hold / wipe / release state with "open the gripper and go back up"
(found on the first smoke rollout: student grasped and wiped to 96 % coverage, teacher ended in approach/wait).
That is the v0.4 DAgger grasp collapse mechanism.

DAggerLabeller re-synchronises the phase to the real state before every act() and otherwise acts exactly like the
v0.2 controller (same motion primitives, same gains):
  * left approach -> descend  when the tool is already over the lip grasp point between lip and approach height;
  * left approach/descend -> hold  when a real two-finger grasp exists (hold_pos = current tool position; "close"
    keeps its own v0.2 test, so the teacher's own grasp timing is unchanged);
  * left hold -> approach  when the grasp has been lost for `regrasp_after` consecutive steps while the wipe is
    still running and coverage < `done_coverage` (the v0.2 teacher would keep "holding" air);
  * right raster: skip waypoints the sponge has already reached (within `skip_radius` in xy, at most 2 ahead), and
    stop the raster (-> lift, then the v0.2 release / park sequence) once coverage >= `done_coverage` (0.92, just
    above the 0.9 success threshold). Round-1 finding: with 0.99 the teacher's raster almost never finished in
    student-driven episodes (70/104 aborted at the timeout), and after the student's (correct) release the regrasp
    rule sent the teacher back to "approach" (87 times), so labels said "grasp again" where demos say "park".
When the teacher drives by itself these rules almost never fire (checked: tests/test_dagger_labeller.py runs it as a
pure controller and requires v0.2-level success).
"""
from __future__ import annotations

import numpy as np

from hera.controllers.stabilizer import BimanualScriptedController


class DAggerLabeller(BimanualScriptedController):
    def __init__(self, env, regrasp_after=15, skip_radius=0.01, done_coverage=0.92, raster_timeout=450,
                 sync_release=False, **kw):
        self.sync_release = sync_release      # v0.4.2 end-of-episode re-sync (see _sync_release); off = v0.4.1
        # raster_timeout 450 (v0.2: 320): the raster clock also runs while the student wanders, so the v0.2 value
        # aborted the wipe in student-driven episodes; the teacher alone finishes its raster in ~170 steps.
        self.regrasp_after, self.skip_radius, self.done_coverage = regrasp_after, skip_radius, done_coverage
        super().__init__(env, raster_timeout=raster_timeout, **kw)

    def reset(self):
        super().reset()
        self.lost = 0
        self.sync_events = {}

    def _ev(self, k):
        self.sync_events[k] = self.sync_events.get(k, 0) + 1

    def _sync(self):
        e = self.env
        if self.role != "grip":
            return
        g = e.grasp_state()["grasped"]
        ee = e.data.site_xpos[e.ids.ee_sites[0]]
        _, top, lip_top = self._plate()
        ph = self.left_phase
        if ph in ("approach", "descend") and g:
            self.left_phase = "hold"
            self.grasp_established = True
            self.grasp_step = self.t
            self.hold_pos = ee.copy()
            self._ev(f"{ph}->hold")
        elif ph == "approach":
            gp = self._grasp_point(0.0)
            if np.linalg.norm(gp[:2] - ee[:2]) < 0.01 and top + self.grasp_site_above_top - 0.005 < ee[2] < lip_top + 0.045:
                self.left_phase = "descend"
                self._ev("approach->descend")
        elif ph == "hold":
            self.lost = 0 if g else self.lost + 1
            if self.lost >= self.regrasp_after and self.right_phase in ("wait", "raster") \
                    and float(e.coverage) < self.done_coverage:
                self.left_phase = "approach"
                self.lost = 0
                self._ev("hold->approach")
        if self.sync_release:
            self._sync_release(g, ee, lip_top)
        if self.right_phase == "raster":
            if float(e.coverage) >= self.done_coverage:
                self.right_phase = "lift"
                self._ev("raster->lift(coverage)")
                return
            wps = self._raster()
            ee1 = e.data.site_xpos[e.ids.ee_sites[1]]
            for j in range(self.right_idx + 1, min(self.right_idx + 3, len(wps))):
                if np.linalg.norm(wps[j][:2] - ee1[:2]) < self.skip_radius and abs(wps[j][2] - ee1[2]) < 0.02:
                    self.right_idx = j
                    self._ev("raster_skip")

    def _sync_release(self, g, ee_left, lip_top):
        """v0.4.2 fix (sync_release=True): the end-of-episode phases also wait for the teacher's OWN targets.
        Right "lift" only ends when the commanded target z is within tol of lip_top + 6 cm; a student that lifts
        past it (or elsewhere) never satisfies that, so the right arm stayed in "lift", the left arm stayed in
        "hold" (release needs right final/done) and ~300 post-wipe labels per episode said "keep gripping" where
        the demos say "release and park" (v0.4.2 DAgger round 1: left-grip-closed labels at t 300-600 were
        75-100 % vs 0-3 % in demos). Re-sync on the real state:
          * right lift -> final   when the real sponge tool is at/above lift height;
          * right final -> done   when the real tool is within 2 cm of right_final_pos;
          * left hold -> release  when the wipe is over (coverage >= done_coverage, right past raster) and the grasp
            has been gone for regrasp_after steps (the student already let go);
          * left lift -> park     when the real tool is at/above its lift height;
          * left park -> done     when the real tool is within 2 cm of left_park_pos."""
        e, cfg = self.env, self.env.cfg
        ee_right = e.data.site_xpos[e.ids.ee_sites[1]]
        if self.right_phase == "lift" and ee_right[2] >= lip_top + 0.06 - self.tol:
            self.right_phase = "final"; self._ev("right lift->final(state)")
        elif self.right_phase == "final" and np.linalg.norm(ee_right - np.array(cfg.right_final_pos)) < 0.02:
            self.right_phase = "done"; self._ev("right final->done(state)")
        ph = self.left_phase
        if ph == "hold" and self.right_phase in ("lift", "final", "done") and not g \
                and self.lost >= self.regrasp_after and float(e.coverage) >= self.done_coverage:
            self.left_phase, self.counter = "release", 0; self._ev("left hold->release(state)")
        elif ph == "lift" and ee_left[2] >= lip_top + 0.06 - self.tol:
            self.left_phase = "park"; self._ev("left lift->park(state)")
        elif ph == "park" and np.linalg.norm(ee_left - np.array(cfg.left_park_pos)) < 0.02:
            self.left_phase = "done"; self._ev("left park->done(state)")

    def act(self) -> np.ndarray:
        self._sync()
        return super().act()

    def summary(self) -> dict:
        d = super().summary()
        d["sync_events"] = dict(self.sync_events)
        return d
