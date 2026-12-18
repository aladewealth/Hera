"""HERA configuration. Every tunable number lives here; JSON files in configs/ override it."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

CURRICULUM_MODES = ("plate_fixed", "plate_free", "plate_randomized")
# v0.2 stabilisation conditions (ablation). "" = legacy v0.1 behaviour (left arm starts on the rim).
#   A: plate pinned (weld), left arm parked      -> validates the wiping subsystem alone
#   B: plate free, left arm parked (no stabiliser) -> what happens with nobody holding the plate
#   C: plate free, left arm grasps the rim lip     -> active stabilisation
# plate_randomized can be layered on top of B or C (C + randomized is the hard setting).
CONDITIONS = ("", "A", "B", "C")
LEFT_ROLES = {"": "legacy_press", "A": "park", "B": "park", "C": "grip"}
OBS_MODES = ("state", "vision", "multimodal")


@dataclass
class HERAConfig:
    # --- task / curriculum ---
    curriculum: str = "plate_fixed"
    max_episode_steps: int = 500
    control_dt: float = 0.02            # 50 Hz policy; physics substeps = control_dt / model timestep

    condition: str = ""                 # "", "A", "B", "C" (see CONDITIONS)
    reset_noise: bool = False           # small per-seed jitter so seeds are independent (arm joints; plate if free)
    reset_noise_joint: float = 0.02     # [rad] uniform +-, per arm joint
    reset_noise_plate_xy: float = 0.005 # [m] uniform +-, free plate only
    reset_noise_plate_yaw: float = 0.05 # [rad] uniform +-, free plate only

    # --- plate ---
    plate_pos: tuple = (0.04, 0.0)      # nominal plate centre on the table (x, y), world frame [m]
    plate_radius: float = 0.155
    hold_angle: float = 1.75            # [rad] where on the rim the left arm presses (plate frame, ~100 deg = back)
    hold_inset: float = 0.012           # [m] hold point distance inside the rim
    plate_half_height: float = 0.006
    plate_mass: float = 0.20            # light on purpose: sponge drag must be able to move it
    plate_table_friction: float = 0.10  # low plate/table friction (explicit contact pair)
    plate_surface_friction: float = 0.6
    # v0.2: graspable raised rim lip (a ring of thin boxes). A flat 12 mm disk on a table can't be pinched: the lower
    # finger would have to go under the plate. A vertical lip is yaw-invariant, so the grasp works for any plate yaw.
    lip_height: float = 0.020           # [m] above the plate top surface
    lip_thickness: float = 0.016        # [m] radial; ALOHA finger gap = 2q - 15.7 mm -> fingers stall at q ~ 15.4 mm, ~26 N squeeze
    lip_segments: int = 40
    finger_pads: bool = True            # v0.2: 30x20 mm rubber pads on the left fingers' inner faces (HERA addition)
    finger_pad_half: tuple = (0.015, 0.010, 0.0015)   # (tangential, along finger, thickness) in finger-link frame
    finger_pad_friction: float = 1.5
    # v0.4.1: exclude finger-finger self contact within each gripper. Menagerie's finger collision meshes are convex
    # hulls that overlap by ~11.6 mm at the closed command (q = 2 mm), so on CPU the closed fingers pushed each other
    # apart (right grip obs -0.70 instead of -0.90; left opened slowly). Real fingers don't touch there, and MJX has no
    # finger-finger pair, so excluding it is both the physical and the parity fix. False reproduces <= v0.4 CPU physics.
    exclude_finger_self_contact: bool = True
    grasp_angle: float = 1.5708         # [rad] world-frame direction from plate centre to the grasp point (pi/2 =
                                        # back rim). The left tool is yawed by grasp_tool_yaw so ALOHA's finger
                                        # axis is radial there. See README "Collision diagnosis" for why not pi.
    grasp_tool_yaw: float = -1.5708     # [rad] left tool rotation about world z relative to R_HOME (wrist_rotate ~0)
    grasp_tool_tilt: float = 0.3        # [rad] lean the left tool outward about the rim tangent, so its gripper
                                        # housing sits further from the plate centre (inter-arm clearance)
    # parked / final poses (world, tool pointing down)
    left_park_pos: tuple = (-0.26, 0.10, 0.20)
    right_final_pos: tuple = (0.24, -0.06, 0.20)
    # randomisation (plate_randomized only)
    rand_xy: float = 0.03
    rand_yaw: float = 3.14159
    rand_mass: tuple = (0.15, 0.40)
    rand_table_friction: tuple = (0.05, 0.25)
    rand_initial_dirt: tuple = (0.0, 0.2)   # initial c_i ~ U(lo, hi)

    # --- cleanliness grid ---
    grid_n: int = 5                     # grid_n x grid_n candidate cells
    cell_size: float = 0.034
    region_radius: float = 0.09         # keep cells whose centre is within this radius (rim stays free for holding)
    clean_rate: float = 0.25            # c_i increment per control step of valid wiping
    clean_force_window: tuple = (1.0, 40.0)  # [N] summed sponge-plate normal force must be inside
    clean_min_tangential_speed: float = 0.02  # [m/s] sponge speed relative to plate, in plate plane
    success_coverage: float = 0.90      # EVALUATION threshold only; the scripted controller never reads it
    terminate_on_success: bool = True
    require_final_state: bool = True    # v0.2: success also needs both arms in a valid final state (see env)
    final_clearance: float = 0.03       # [m] tools must be this far above the plate lip
    final_max_qvel: float = 0.5         # [rad/s] arms must be (nearly) at rest
    grasp_min_force: float = 1.0        # [N] per finger, for "grasp established"

    # --- sponge (tool-mounted on right gripper in v0) ---
    sponge_half_size: tuple = (0.012, 0.025, 0.035)  # (thickness, width, length) in gripper frame
    sponge_friction: float = 0.5
    # v0.2: compliant sponge contact. With MuJoCo's default (stiff) contact the box sponge chattered on the plate and
    # lost contact on ~35% of wiping steps; a softer solref/solimp behaves like foam (contact on ~96% of steps).
    sponge_solref: tuple = (0.05, 1.0)
    sponge_solimp: tuple = (0.3, 0.9, 0.01)

    # --- action mapping ---
    max_pos_step: float = 0.01          # [m] per control step at |a| = 1
    max_rot_step: float = 0.05          # [rad] per control step at |a| = 1
    target_leash: float = 0.04          # [m] target may lead the measured EE by at most this
    ik_iters: int = 3
    ik_damping: float = 0.05
    ik_max_dq: float = 0.15             # [rad] per IK iteration

    # --- safety ---
    workspace_lo: tuple = (-0.40, -0.30, -0.005)
    workspace_hi: tuple = (0.40, 0.30, 0.45)
    joint_limit_margin: float = 0.02
    min_tool_separation: float = 0.06   # [m] xy distance between the two tool targets (intervention, not termination)
    force_limit: float = 150.0          # [N] any robot/sponge contact above this -> termination
    plate_drop_z: float = -0.03
    plate_max_tilt: float = 0.6         # [rad]

    # --- reward (3 terms + safety termination) ---
    w_clean: float = 10.0               # * (C_{t+1} - C_t)
    w_stability: float = 0.05           # * clipped plate deviation in [0, 1]
    w_energy: float = 0.005             # * mean(a^2)
    safety_penalty: float = 1.0         # one-off penalty on a safety termination
    stability_pos_tol: float = 0.02     # [m] plate xy drift that counts as fully unstable
    stability_rot_tol: float = 0.20     # [rad] plate yaw/tilt that counts as fully unstable

    # --- observation ---
    observation_mode: str = "state"
    # v0.4.2: perception-like plate estimate for the actor (extra obs key "plate_pose", state/multimodal modes only).
    # Default OFF so every earlier result reproduces bit-for-bit. Features: [(x, y) - nominal] / plate_pose_xy_scale,
    # (z - nominal) / plate_pose_z_scale, sin(yaw), cos(yaw) [+ tanh(vx/s), tanh(vy/s), tanh(yaw_rate/s)] where the
    # estimate = true pose + per-episode bias (xyz, drawn at reset) + fresh Gaussian noise every step. CPU env only.
    plate_pose_obs: bool = False
    plate_pose_vel: bool = False        # also append a noisy plate velocity (xy + yaw rate)
    plate_pose_noise_pos: float = 0.005     # [m] per-step std, each of x, y, z
    plate_pose_noise_yaw: float = 0.0349    # [rad] per-step std (2 deg)
    plate_pose_bias_pos: float = 0.003      # [m] per-episode bias std, each of x, y, z
    plate_pose_noise_vel: float = 0.02      # [m/s] per-step std on vx, vy
    plate_pose_noise_yawrate: float = 0.1   # [rad/s] per-step std on yaw rate
    plate_pose_xy_scale: float = 0.05
    plate_pose_z_scale: float = 0.02
    plate_pose_vel_scale: float = 0.1       # [m/s]
    plate_pose_yawrate_scale: float = 1.0   # [rad/s]
    image_size: int = 96
    vision_camera: str = "hera_view"   # hera_top is mostly occluded by the arms
    render_camera: str = "hera_view"
    # v0.4.2: optional overhead depth image for the actor (default off -> obs unchanged). A height map seen from the
    # existing hera_top camera, computed with mj_multiRay (CPU ray casting, no GL: software-GL rendering of this
    # scene costs ~0.2-0.8 s per 64x64 frame on the 2-core box). Pixel = sqrt(clip(height above z=0 / range, 0, 1))
    # * 255 (sqrt so the ~1-2 cm plate lip is visible next to 0.35 m arms), uint8, shape (S, S, 1); refreshed every
    # `overhead_depth_every` env steps and held in between (camera rate = control_hz / every). Rays see geom groups
    # 0 (plate, sponge, floor) and 3 (table, arm collision meshes); the visual-only duplicate meshes (1, 2) are
    # skipped for cost. Pure read of the simulator state: it never changes the dynamics.
    overhead_depth: bool = False
    overhead_depth_size: int = 64
    overhead_depth_every: int = 4
    overhead_depth_range: float = 0.40   # [m] height mapped to 255
    overhead_depth_camera: str = "hera_top"
    render_size: tuple = (480, 360)
    shadow_size: int = 0                # 0 = no shadows (software GL: ~0.3 s/frame vs ~2 s at 1024)
    # v0.2 visuals. "basic" = the cheap v0.1 look (training, tests, the 96x96 policy camera). "showcase" adds a
    # kitchen set, ceramic plate, two-layer sponge, grime blobs, key/fill lights with soft shadows (visual only).
    visual_style: str = "basic"
    showcase_size: tuple = (1280, 720)
    showcase_shadow_size: int = 2048
    showcase_hero_pos: tuple = (0.30, -0.50, 0.46)

    def validate(self) -> "HERAConfig":
        assert self.curriculum in CURRICULUM_MODES, self.curriculum
        assert self.observation_mode in OBS_MODES, self.observation_mode
        assert self.condition in CONDITIONS, self.condition
        assert self.visual_style in ("basic", "showcase"), self.visual_style
        assert 8 <= self.overhead_depth_size <= 84 and self.overhead_depth_every >= 1
        if self.condition == "A":
            assert self.curriculum == "plate_fixed", "condition A is the pinned plate (curriculum plate_fixed)"
        if self.condition in ("B", "C") and self.curriculum == "plate_fixed":
            raise ValueError("conditions B/C need a free plate: curriculum plate_free or plate_randomized")
        assert self.clean_force_window[0] < self.clean_force_window[1] < self.force_limit
        return self

    @property
    def left_role(self) -> str:
        return LEFT_ROLES[self.condition]

    @classmethod
    def from_any(cls, cfg=None, **overrides) -> "HERAConfig":
        """cfg may be None, a dict, a HERAConfig, or a path to a JSON file."""
        if isinstance(cfg, HERAConfig):
            base = dataclasses.asdict(cfg)
        elif isinstance(cfg, (str, Path)):
            base = json.loads(Path(cfg).read_text())
        else:
            base = dict(cfg or {})
        overrides = {k: v for k, v in overrides.items() if v is not None}
        curriculum_given = "curriculum" in base or "curriculum" in overrides
        base.update(overrides)
        # convenience: a condition alone picks its curriculum (A -> plate_fixed, B/C -> plate_free)
        if base.get("condition") and not curriculum_given:
            base["curriculum"] = "plate_fixed" if base["condition"] == "A" else "plate_free"
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(base) - names
        if unknown:
            raise KeyError(f"unknown HERA config keys: {sorted(unknown)}")
        out = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in base.items()})
        return out.validate()
