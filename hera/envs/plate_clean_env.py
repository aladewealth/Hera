"""HERA-DualArm-PlateClean-v0: ALOHA bimanual plate cleaning (left arm stabilises, right arm wipes)."""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from hera.config import HERAConfig
from hera.controllers.ik import DualArmIK, rotvec_to_mat
from hera.envs.scene import CLEAN_RGBA, DIRTY_RGBA, build_model
from hera.rewards.plate_clean import compute_reward, plate_deviation
from hera.safety.monitor import SafetyMonitor

NEUTRAL = np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0])  # Menagerie neutral_pose, per arm
# Tool orientations (columns = tool x, y, z in world): tool x points down; the wrist-camera mount (tool z) points
# to the back (+y) on the left arm and to the front (-y) on the right arm, so the grippers are separated in y.
# (Pointing the mounts outward along x would need forearm_roll/wrist_rotate at their +-pi limits.)
R_HOME = (np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
          np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float))
GRIP_CLOSED, GRIP_OPEN = 0.002, 0.037
ACTION_LAYOUT = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")


class HERADualArmPlateCleanEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, observation_mode=None, curriculum=None, max_episode_steps=None,
                 config=None, **overrides):
        super().__init__()
        self.cfg = cfg = HERAConfig.from_any(config, observation_mode=observation_mode, curriculum=curriculum,
                                             max_episode_steps=max_episode_steps, **overrides)
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=int(round(1 / cfg.control_dt)))
        self.model, self.ids = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round(cfg.control_dt / self.model.opt.timestep)))
        self.model.eq_active0[self.ids.plate_eq] = 1 if cfg.curriculum == "plate_fixed" else 0
        self._nominal = dict(mass=float(self.model.body_mass[self.ids.plate_body]),
                             inertia=self.model.body_inertia[self.ids.plate_body].copy(),
                             qpos=self.model.qpos0[self.ids.plate_qpos:self.ids.plate_qpos + 7].copy())
        self.ik = DualArmIK(self.model, self.ids, cfg.ik_damping, cfg.ik_max_dq, cfg.joint_limit_margin)
        self.safety = SafetyMonitor(self.model, self.ids, cfg)
        self.n_cells = len(self.ids.cell_geoms)

        # ---- dimensions are derived from the model, never hard-coded ----
        self.n_arm_joints = sum(len(q) for q in self.ids.arm_qpos)          # 12 for ALOHA (2 x 6-DOF)
        self.n_grippers = len(self.ids.gripper_act)                         # 2
        self.action_dim = len(ACTION_LAYOUT) * 2                            # 14
        self.ee_pose_dim = 2 * (3 + 6)                                      # pos + 6D rotation per arm
        self.proprio_dim = 2 * self.n_arm_joints + self.n_grippers + self.ee_pose_dim + self.action_dim
        self.contact_dim = 2 * 6
        self.privileged_dim = 16 + self.n_cells
        self.plate_pose_dim = (5 + (3 if cfg.plate_pose_vel else 0)) if cfg.plate_pose_obs else 0
        self._pose_rng, self._pose_bias = None, np.zeros(3)

        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.action_dim,), np.float32)
        spaces = {}
        if cfg.observation_mode in ("state", "multimodal"):
            spaces["proprioception"] = gym.spaces.Box(-1.0, 1.0, (self.proprio_dim,), np.float32)
            spaces["contact"] = gym.spaces.Box(-1.0, 1.0, (self.contact_dim,), np.float32)
            if cfg.plate_pose_obs:
                spaces["plate_pose"] = gym.spaces.Box(-1.0, 1.0, (self.plate_pose_dim,), np.float32)
        if cfg.observation_mode in ("vision", "multimodal"):
            spaces["vision"] = gym.spaces.Box(0, 255, (cfg.image_size, cfg.image_size, 3), np.uint8)
        if cfg.overhead_depth:
            S = cfg.overhead_depth_size
            spaces["overhead_depth"] = gym.spaces.Box(0, 255, (S, S, 1), np.uint8)
        self._depth_rays = self._depth_img = None
        self.observation_space = gym.spaces.Dict(spaces)

        self._ws_lo, self._ws_hi = np.array(cfg.workspace_lo), np.array(cfg.workspace_hi)
        self._jlo = np.array([self.model.jnt_range[j, 0] for js in self.ids.arm_jnt for j in js])
        self._jhi = np.array([self.model.jnt_range[j, 1] for js in self.ids.arm_jnt for j in js])
        self.home_q = self._solve_home()
        self._grime = None
        if cfg.visual_style == "showcase":
            from hera.envs.showcase import grime_ids
            self._grime = grime_ids(self.model, self.n_cells)
            self._grime_rgba = self.model.geom_rgba[self._grime].copy()
            self._render_size = tuple(cfg.showcase_size)
        else:
            self._render_size = tuple(cfg.render_size)
        self._vision_renderer = self._render_renderer = self._viewer = None
        self._f6 = np.zeros(6)

    # ------------------------------------------------------------------ setup
    def home_targets(self):
        cfg = self.cfg
        px, py = cfg.plate_pos
        right = (np.array([px, py, 0.06]), R_HOME[1])
        if cfg.condition:          # v0.2 conditions: the left arm starts parked, clear of the plate
            return [(np.array(cfg.left_park_pos, float), R_HOME[0]), right]
        r, th = cfg.plate_radius - cfg.hold_inset, cfg.hold_angle
        return [(np.array([px + r * np.cos(th), py + r * np.sin(th), 0.06]), R_HOME[0]), right]

    def _solve_home(self):
        d = mujoco.MjData(self.model)
        q = [NEUTRAL.copy(), NEUTRAL.copy()]
        for _ in range(150):
            q = self.ik.solve(d.qpos.copy(), q, self.home_targets(), iters=1)
        return q

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d, ids, cfg = self.model, self.data, self.ids, self.cfg
        mujoco.mj_resetData(m, d)
        rng = self.np_random
        pq = self._nominal["qpos"].copy()
        m.body_mass[ids.plate_body] = self._nominal["mass"]
        m.body_inertia[ids.plate_body] = self._nominal["inertia"]
        m.pair_friction[ids.pair_plate_table, :2] = cfg.plate_table_friction
        self.c = np.zeros(self.n_cells)
        if cfg.curriculum == "plate_randomized":
            pq[:2] += rng.uniform(-cfg.rand_xy, cfg.rand_xy, 2)
            yaw = rng.uniform(-cfg.rand_yaw, cfg.rand_yaw)
            pq[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mass = rng.uniform(*cfg.rand_mass)
            m.body_mass[ids.plate_body] = mass
            m.body_inertia[ids.plate_body] = self._nominal["inertia"] * mass / self._nominal["mass"]
            m.pair_friction[ids.pair_plate_table, :2] = rng.uniform(*cfg.rand_table_friction)
            self.c = rng.uniform(*cfg.rand_initial_dirt, self.n_cells)
        q0 = [q.copy() for q in self.home_q]
        if cfg.reset_noise:        # per-seed jitter so "10 seeds" are 10 different episodes, not 10 replays
            q0 = [q + rng.uniform(-cfg.reset_noise_joint, cfg.reset_noise_joint, q.shape) for q in q0]
            if cfg.curriculum != "plate_fixed":       # the weld would pull a jittered pinned plate back
                pq[:2] += rng.uniform(-cfg.reset_noise_plate_xy, cfg.reset_noise_plate_xy, 2)
                dyaw = rng.uniform(-cfg.reset_noise_plate_yaw, cfg.reset_noise_plate_yaw)
                qz = np.array([np.cos(dyaw / 2), 0, 0, np.sin(dyaw / 2)])
                out = np.zeros(4); mujoco.mju_mulQuat(out, qz, pq[3:]); pq[3:] = out
        d.qpos[ids.plate_qpos:ids.plate_qpos + 7] = pq
        for a in range(2):
            d.qpos[ids.arm_qpos[a]] = q0[a]
            d.ctrl[ids.arm_act[a]] = q0[a]
            d.qpos[ids.finger_qpos[a]] = GRIP_CLOSED
            d.qpos[ids.finger_qpos[a] + 1] = GRIP_CLOSED
            d.ctrl[ids.gripper_act[a]] = GRIP_CLOSED
        mujoco.mj_forward(m, d)
        self.q_des = [q.copy() for q in q0]
        self.targets = [(d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()) for s in ids.ee_sites]
        self.prev_action = np.zeros(self.action_dim)
        self.steps, self.interventions = 0, 0
        self._depth_img = None
        self.ik.limit_clips = 0
        self.plate_xy0, self.plate_yaw0 = d.xpos[ids.plate_body][:2].copy(), self._plate_yaw()
        self._recolor()
        self.coverage = self._coverage()
        self.max_deviation = 0.0
        self.max_disp_pos = self.max_disp_yaw = 0.0
        self.violation = ""
        if self.plate_pose_dim:     # drawn LAST, so the reset randomisation above is identical with the flag on/off
            self._pose_rng = np.random.default_rng(int(rng.integers(2 ** 63)))
            self._pose_bias = self._pose_rng.normal(0.0, cfg.plate_pose_bias_pos, 3)
        return self._get_obs(), self._get_info(violation="", deviation=0.0, terms={})

    def step(self, action):
        cfg, m, d, ids = self.cfg, self.model, self.data, self.ids
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        for arm in range(2):
            u = a[7 * arm:7 * arm + 7]
            p, R = self.targets[arm]
            p = p + u[:3] * cfg.max_pos_step
            R = rotvec_to_mat(u[3:6] * cfg.max_rot_step) @ R
            # safety interventions: workspace box + leash to the measured end effector
            p_c = np.clip(p, self._ws_lo, self._ws_hi)
            ee = d.site_xpos[ids.ee_sites[arm]]
            off = p_c - ee
            n = np.linalg.norm(off)
            if n > cfg.target_leash:
                p_c = ee + off * (cfg.target_leash / n)
            self.interventions += int(not np.allclose(p_c, p))
            self.targets[arm] = (p_c, R)
            d.ctrl[ids.gripper_act[arm]] = GRIP_CLOSED + (u[6] + 1) / 2 * (GRIP_OPEN - GRIP_CLOSED)
        self._separate_tool_targets()
        self.q_des = self.ik.solve(d.qpos.copy(), self.q_des, self.targets, iters=cfg.ik_iters)
        for arm in range(2):
            d.ctrl[ids.arm_act[arm]] = self.q_des[arm]
        for _ in range(self.n_substeps):
            mujoco.mj_step(m, d)
        self.steps += 1

        cov_prev = self.coverage
        self._update_cleanliness()
        self.coverage = self._coverage()
        violation = self.safety.check(d)
        self.violation = self.violation or violation
        pr = self._plate_pose()
        deviation = 0.0 if cfg.curriculum == "plate_fixed" else plate_deviation(
            cfg, pr[0][:2], self.plate_xy0, pr[1], self.plate_yaw0, pr[2])
        self.max_deviation = max(self.max_deviation, deviation)
        dp, dy = self.plate_displacement()
        self.max_disp_pos, self.max_disp_yaw = max(self.max_disp_pos, dp), max(self.max_disp_yaw, dy)
        reward, terms = compute_reward(cfg, cov_prev, self.coverage, deviation, a, bool(violation))
        success = self._success(violation)
        terminated = bool(violation) or (success and cfg.terminate_on_success)
        truncated = (not terminated) and self.steps >= cfg.max_episode_steps
        self.prev_action = a
        if self._grime is not None:
            self._update_grime_display()
        info = self._get_info(violation, deviation, terms)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ v0.2: safety intervention, grasp, final state
    def _separate_tool_targets(self):
        """Safety intervention (not a termination, not a reward term): keep the two tool targets at least
        min_tool_separation apart in xy, so neither arm is ever commanded into the other's space."""
        (pl, Rl), (pr, Rr) = self.targets
        dxy = pr[:2] - pl[:2]
        n = float(np.linalg.norm(dxy))
        if n >= self.cfg.min_tool_separation:
            return
        u = dxy / n if n > 1e-9 else np.array([1.0, 0.0])
        push = (self.cfg.min_tool_separation - n) / 2
        pl, pr = pl.copy(), pr.copy()
        pl[:2] -= u * push; pr[:2] += u * push
        self.targets = [(pl, Rl), (pr, Rr)]
        self.interventions += 1

    def grasp_state(self):
        """Left-gripper grasp on the plate: per-finger normal force from contacts between each finger link and any
        plate geom. Grasp established = both fingers press the plate with >= grasp_min_force."""
        d, ids = self.data, self.ids
        plate = set(int(g) for g in ids.plate_geoms)
        f = np.zeros(2)
        for i in range(d.ncon):
            c = d.contact[i]
            for k, fb in enumerate(ids.finger_bodies[0]):
                b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
                if (b1 == fb and c.geom2 in plate) or (b2 == fb and c.geom1 in plate):
                    mujoco.mj_contactForce(self.model, d, i, self._f6)
                    f[k] += abs(self._f6[0])
        return {"finger_force": f, "grasped": bool(np.all(f >= self.cfg.grasp_min_force)),
                "gripper_normal_force": float(f.sum())}

    def plate_displacement(self):
        """(xy distance [m], |yaw change| [rad]) of the plate from its reset pose."""
        pos, yaw, _ = self._plate_pose()
        return (float(np.linalg.norm(pos[:2] - self.plate_xy0)),
                float(abs((yaw - self.plate_yaw0 + np.pi) % (2 * np.pi) - np.pi)))

    def final_state_check(self):
        """Valid final state for BOTH arms: tools clear of the plate (lip top + clearance), no robot-plate contact
        (so the plate has been released), no inter-arm contact, and the arms nearly at rest."""
        cfg, d, ids = self.cfg, self.data, self.ids
        lip_top = d.xpos[ids.plate_body][2] + cfg.plate_half_height + cfg.lip_height
        reasons = []
        for a, s in enumerate(ids.ee_sites):
            if d.site_xpos[s][2] < lip_top + cfg.final_clearance:
                reasons.append(f"{('left', 'right')[a]}_tool_low")
        plate = set(int(g) for g in ids.plate_geoms)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            ga1, ga2 = self.safety.geom_arm[g1], self.safety.geom_arm[g2]
            if (g1 in plate and ga2 >= 0) or (g2 in plate and ga1 >= 0):
                reasons.append("robot_touching_plate"); break
        qd = np.concatenate([d.qvel[a] for a in ids.arm_dof])
        if np.max(np.abs(qd)) > cfg.final_max_qvel:
            reasons.append("arms_moving")
        return (len(reasons) == 0), reasons

    def _success(self, violation):
        cfg = self.cfg
        ok = (not violation) and (not self.violation) and self.coverage >= cfg.success_coverage \
            and self.max_deviation < 1.0
        if ok and cfg.require_final_state:
            ok = self.final_state_check()[0]
        return bool(ok)

    # ------------------------------------------------------------------ task logic
    def _plate_pose(self):
        d, ids = self.data, self.ids
        R = d.xmat[ids.plate_body].reshape(3, 3)
        return d.xpos[ids.plate_body].copy(), self._plate_yaw(), float(np.arccos(np.clip(R[2, 2], -1, 1)))

    def _plate_yaw(self):
        R = self.data.xmat[self.ids.plate_body].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _contact_sum(self, pred):
        """Sum contact force (world frame) over contacts where pred(geom1, geom2)."""
        d = self.data
        f_world, fn, n = np.zeros(3), 0.0, 0
        for i in range(d.ncon):
            c = d.contact[i]
            if not pred(c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.model, d, i, self._f6)
            f_world += c.frame.reshape(3, 3).T @ self._f6[:3]
            fn += abs(self._f6[0]); n += 1
        return fn, f_world, n

    def _sponge_plate(self, g1, g2):
        return {g1, g2} == {self.ids.sponge_geom, self.ids.plate_geom}

    def _left_plate(self, g1, g2):
        pb = self.ids.plate_body
        b1, b2 = self.model.geom_bodyid[g1], self.model.geom_bodyid[g2]
        other = g2 if b1 == pb else g1 if b2 == pb else None
        return other is not None and self.safety.geom_arm[other] == 0

    def _update_cleanliness(self):
        cfg, d, ids = self.cfg, self.data, self.ids
        fn, _, n = self._contact_sum(self._sponge_plate)
        self._sponge_fn = fn
        if n == 0 or not (cfg.clean_force_window[0] <= fn <= cfg.clean_force_window[1]):
            return
        # tangential speed of the sponge face relative to the plate surface
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, ids.ee_sites[1], v6, 0)
        ps = d.site_xpos[ids.ee_sites[1]]
        pv = d.qvel[ids.plate_qvel:ids.plate_qvel + 6]          # free joint: world linear vel, local angular vel
        Rp = d.xmat[ids.plate_body].reshape(3, 3)
        v_plate = pv[:3] + np.cross(Rp @ pv[3:], ps - d.xpos[ids.plate_body])
        nrm = Rp[:, 2]
        v_rel = v6[3:] - v_plate
        if np.linalg.norm(v_rel - (v_rel @ nrm) * nrm) < cfg.clean_min_tangential_speed:
            return
        # cells whose centre lies under the sponge footprint
        hx, hy, hz = cfg.sponge_half_size
        Rs, pg = d.geom_xmat[ids.sponge_geom].reshape(3, 3), d.geom_xpos[ids.sponge_geom]
        cells = np.c_[ids.cell_local_xy, np.full(self.n_cells, cfg.plate_half_height)] @ Rp.T + d.xpos[ids.plate_body]
        loc = (cells - pg) @ Rs
        inside = (np.abs(loc[:, 0]) <= hx + 0.01) & (np.abs(loc[:, 1]) <= hy) & (np.abs(loc[:, 2]) <= hz)
        if inside.any():
            self.c[inside] = np.minimum(1.0, self.c[inside] + cfg.clean_rate)
            self._recolor()

    def _recolor(self):
        if self._grime is not None:     # showcase: grime fades out (display value eases toward c_i, visual only)
            if not hasattr(self, "_c_disp") or self.steps == 0:
                self._c_disp = self.c.copy()
            return
        self.model.geom_rgba[self.ids.cell_geoms] = DIRTY_RGBA * (1 - self.c[:, None]) + CLEAN_RGBA * self.c[:, None]

    def _update_grime_display(self):
        self._c_disp += 0.15 * (self.c - self._c_disp)
        a = (1 - self._c_disp) ** 1.3
        rgba = self._grime_rgba.copy()
        rgba[..., 3] *= a[:, None]
        rgba[..., :3] = rgba[..., :3] * (0.6 + 0.4 * a[:, None, None]) + 0.4 * (1 - a[:, None, None])
        self.model.geom_rgba[self._grime] = rgba

    def _coverage(self):
        return float(np.mean(self.c))

    # ------------------------------------------------------------------ observations
    def _proprio(self):
        d, ids, cfg = self.data, self.ids, self.cfg
        q = np.concatenate([d.qpos[a] for a in ids.arm_qpos])
        qd = np.concatenate([d.qvel[a] for a in ids.arm_dof])
        grip = np.array([d.qpos[a] for a in ids.finger_qpos]) / 0.041 * 2 - 1
        ee = []
        ctr, half = (self._ws_hi + self._ws_lo) / 2, (self._ws_hi - self._ws_lo) / 2
        for s in ids.ee_sites:
            R = d.site_xmat[s].reshape(3, 3)
            ee += [(d.site_xpos[s] - ctr) / half, R[:, 0], R[:, 1]]
        vec = np.concatenate([2 * (q - self._jlo) / (self._jhi - self._jlo) - 1, np.tanh(qd / 5.0), grip,
                              *ee, self.prev_action])
        return np.clip(vec, -1, 1).astype(np.float32)

    def _contact_features(self):
        feats = []
        for pred in (self._left_plate, self._sponge_plate):
            fn, fw, n = self._contact_sum(pred)
            feats += [float(n > 0), np.tanh(fn / 20.0), *np.tanh(fw / 20.0), np.tanh(n / 4.0)]
        return np.array(feats, dtype=np.float32)

    def plate_pose_true(self):
        """Noise-free (x, y, z, yaw, vx, vy, yaw_rate) of the plate in world frame (reference for the estimate)."""
        d, ids = self.data, self.ids
        pv = d.qvel[ids.plate_qvel:ids.plate_qvel + 6]
        Rp = d.xmat[ids.plate_body].reshape(3, 3)
        wz = float((Rp @ pv[3:])[2])                 # free-joint angular velocity is in the body frame
        p = d.xpos[ids.plate_body]
        return np.array([p[0], p[1], p[2], self._plate_yaw(), pv[0], pv[1], wz])

    def _plate_pose_estimate(self):
        """Perception-like plate estimate: true pose + per-episode xyz bias + fresh Gaussian noise every call."""
        cfg, rng = self.cfg, self._pose_rng
        if rng is None:                              # obs requested before reset (should not happen in practice)
            rng = self._pose_rng = np.random.default_rng(0)
        tp = self.plate_pose_true()
        nom = self._nominal["qpos"][:3]
        p = tp[:3] + self._pose_bias + rng.normal(0.0, cfg.plate_pose_noise_pos, 3)
        yaw = tp[3] + rng.normal(0.0, cfg.plate_pose_noise_yaw)
        f = [(p[0] - nom[0]) / cfg.plate_pose_xy_scale, (p[1] - nom[1]) / cfg.plate_pose_xy_scale,
             (p[2] - nom[2]) / cfg.plate_pose_z_scale, np.sin(yaw), np.cos(yaw)]
        if cfg.plate_pose_vel:
            v = tp[4:6] + rng.normal(0.0, cfg.plate_pose_noise_vel, 2)
            w = tp[6] + rng.normal(0.0, cfg.plate_pose_noise_yawrate)
            f += [*np.tanh(v / cfg.plate_pose_vel_scale), np.tanh(w / cfg.plate_pose_yawrate_scale)]
        return np.clip(np.asarray(f), -1, 1).astype(np.float32)

    def _vision(self):
        if self._vision_renderer is None:
            s = self.cfg.image_size
            self._vision_renderer = mujoco.Renderer(self.model, s, s)
        self._vision_renderer.update_scene(self.data, self.cfg.vision_camera)
        return self._vision_renderer.render().copy()

    def _overhead_depth_rays(self):
        """Per-pixel ray directions of a pinhole camera (row 0 = image top), in world frame; the camera is static."""
        cfg, m = self.cfg, self.model
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cfg.overhead_depth_camera)
        assert cid >= 0, cfg.overhead_depth_camera
        assert m.cam_bodyid[cid] == 0, "overhead depth camera must be fixed to the world"
        S = cfg.overhead_depth_size
        h = np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
        u = ((np.arange(S) + 0.5) / S * 2 - 1) * h
        X, Y = np.meshgrid(u, -u)
        dirs_cam = np.stack([X, Y, -np.ones_like(X)], -1).reshape(-1, 3)   # camera looks along -z_cam
        mujoco.mj_kinematics(m, self.data)
        R = self.data.cam_xmat[cid].reshape(3, 3)
        dirs = dirs_cam @ R.T
        # ray parameter x is in units of |dir|; height = cam_z + x * dir_z
        return self.data.cam_xpos[cid].copy(), np.ascontiguousarray(dirs.reshape(-1)), dirs[:, 2].copy()

    def overhead_depth_image(self):
        """Fresh (S, S, 1) uint8 height map from the overhead camera (geom groups 0 and 3, static geoms included)."""
        cfg = self.cfg
        if self._depth_rays is None:
            self._depth_rays = self._overhead_depth_rays()
        pnt, vec, dz = self._depth_rays
        n = dz.shape[0]
        gid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        mujoco.mj_multiRay(self.model, self.data, pnt, vec, np.array([1, 0, 0, 1, 0, 0], np.uint8), 1, -1,
                           gid, dist, None, n, 10.0)
        z = np.where(gid >= 0, pnt[2] + dist * dz, 0.0)
        img = np.sqrt(np.clip(z / cfg.overhead_depth_range, 0.0, 1.0)) * 255.0
        S = cfg.overhead_depth_size
        return np.round(img).astype(np.uint8).reshape(S, S, 1)

    def _get_obs(self):
        obs = {}
        if self.cfg.overhead_depth:
            if self._depth_img is None or self.steps % self.cfg.overhead_depth_every == 0:
                self._depth_img = self.overhead_depth_image()
            obs["overhead_depth"] = self._depth_img.copy()
        if "proprioception" in self.observation_space.spaces:
            obs["proprioception"] = self._proprio()
            obs["contact"] = self._contact_features()
            if self.plate_pose_dim:
                obs["plate_pose"] = self._plate_pose_estimate()
        if "vision" in self.observation_space.spaces:
            obs["vision"] = self._vision()
        return obs

    def privileged_state(self):
        """Simulator-only state for an asymmetric critic. Never part of the actor's observation."""
        d, ids = self.data, self.ids
        pq = d.qpos[ids.plate_qpos:ids.plate_qpos + 7]
        pv = d.qvel[ids.plate_qvel:ids.plate_qvel + 6]
        return np.concatenate([pq[:3] - self._nominal["qpos"][:3], pq[3:], pv,
                               d.site_xpos[ids.ee_sites[1]] - pq[:3], self.c]).astype(np.float32)

    def _get_info(self, violation, deviation, terms):
        g = self.grasp_state()
        dp, dy = self.plate_displacement()
        fs_ok, fs_reasons = self.final_state_check()
        return {
            "grasped": g["grasped"],
            "gripper_normal_force": g["gripper_normal_force"],
            "plate_disp_pos": dp, "plate_disp_yaw": dy,
            "max_plate_disp_pos": self.max_disp_pos, "max_plate_disp_yaw": self.max_disp_yaw,
            "max_plate_deviation": self.max_deviation,
            "final_state_ok": fs_ok, "final_state_reasons": fs_reasons,
            "coverage": self.coverage,
            "cleanliness": self.c.copy(),
            "is_success": self._success(violation),
            "safety_violation": violation,
            "safety_interventions": self.interventions + self.ik.limit_clips,
            "plate_deviation": deviation,
            "sponge_normal_force": float(getattr(self, "_sponge_fn", 0.0)),
            "reward_terms": terms,
            "privileged": self.privileged_state(),
        }

    # ------------------------------------------------------------------ rendering
    def render(self):
        if self.render_mode == "rgb_array":
            if self._render_renderer is None:
                w, h = self._render_size
                self._render_renderer = mujoco.Renderer(self.model, h, w)
            self._render_renderer.update_scene(self.data, self.cfg.render_camera)
            return self._render_renderer.render().copy()
        if self.render_mode == "human":      # untested here: needs a display
            if self._viewer is None:
                from mujoco import viewer as mj_viewer
                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        for r in (self._vision_renderer, self._render_renderer):
            if r is not None:
                r.close()
        if self._viewer is not None:
            self._viewer.close()
        self._vision_renderer = self._render_renderer = self._viewer = None
