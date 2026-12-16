"""HERA configuration. Every tunable number lives here; JSON files in configs/ override it."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

CURRICULUM_MODES = ("plate_fixed", "plate_free", "plate_randomized")
OBS_MODES = ("state", "vision", "multimodal")


@dataclass
class HERAConfig:
    # --- task / curriculum ---
    curriculum: str = "plate_fixed"
    max_episode_steps: int = 500
    control_dt: float = 0.02            # 50 Hz policy; physics substeps = control_dt / model timestep

    # --- plate ---
    plate_pos: tuple = (0.04, 0.0)      # nominal plate centre on the table (x, y), world frame [m]
    plate_radius: float = 0.155
    hold_angle: float = 1.75            # [rad] where on the rim the left arm presses (plate frame, ~100 deg = back)
    hold_inset: float = 0.012           # [m] hold point distance inside the rim
    plate_half_height: float = 0.006
    plate_mass: float = 0.20            # light on purpose: sponge drag must be able to move it
    plate_table_friction: float = 0.10  # low plate/table friction (explicit contact pair)
    plate_surface_friction: float = 0.6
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
    success_coverage: float = 0.90
    terminate_on_success: bool = True

    # --- sponge (tool-mounted on right gripper in v0) ---
    sponge_half_size: tuple = (0.012, 0.025, 0.035)  # (thickness, width, length) in gripper frame
    sponge_friction: float = 0.5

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
    image_size: int = 96
    vision_camera: str = "hera_view"   # hera_top is mostly occluded by the arms
    render_camera: str = "hera_view"
    render_size: tuple = (480, 360)
    shadow_size: int = 0                # 0 = no shadows (software GL: ~0.3 s/frame vs ~2 s at 1024)

    def validate(self) -> "HERAConfig":
        assert self.curriculum in CURRICULUM_MODES, self.curriculum
        assert self.observation_mode in OBS_MODES, self.observation_mode
        assert self.clean_force_window[0] < self.clean_force_window[1] < self.force_limit
        return self

    @classmethod
    def from_any(cls, cfg=None, **overrides) -> "HERAConfig":
        """cfg may be None, a dict, a HERAConfig, or a path to a JSON file."""
        if isinstance(cfg, HERAConfig):
            base = dataclasses.asdict(cfg)
        elif isinstance(cfg, (str, Path)):
            base = json.loads(Path(cfg).read_text())
        else:
            base = dict(cfg or {})
        base.update({k: v for k, v in overrides.items() if v is not None})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(base) - names
        if unknown:
            raise KeyError(f"unknown HERA config keys: {sorted(unknown)}")
        out = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in base.items()})
        return out.validate()
