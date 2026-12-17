"""Builds the HERA MuJoCo model: Menagerie ALOHA (unmodified files) + plate, dirt grid, sponge, cameras.

All additions are made programmatically with mujoco.MjSpec so the vendored Menagerie files stay pristine.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from hera.config import HERAConfig

ALOHA_SCENE = Path(__file__).resolve().parents[1] / "assets" / "aloha" / "scene.xml"
ARMS = ("left", "right")
ARM_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
DIRTY_RGBA = np.array([0.45, 0.30, 0.12, 1.0])
CLEAN_RGBA = np.array([0.93, 0.95, 0.97, 1.0])

# collision bit layout (see README): robot=1/1 (Menagerie default), table=4/1, plate=2/3, sponge=2/2
#   robot<->table yes, robot<->plate yes, sponge<->plate yes, plate<->table only via explicit pair (low friction)


def _xyaxes_to_quat(xyaxes):
    x = np.asarray(xyaxes[:3], float); x /= np.linalg.norm(x)
    y = np.asarray(xyaxes[3:], float); y -= x * (x @ y); y /= np.linalg.norm(y)
    z = np.cross(x, y)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], axis=1).flatten())
    return q


@dataclass
class SceneIds:
    cell_geoms: np.ndarray       # geom ids of dirt cells
    cell_local_xy: np.ndarray    # (N, 2) cell centres in plate frame
    plate_body: int
    plate_geom: int
    plate_geoms: np.ndarray      # disk + lip segments (every collidable plate geom)
    finger_bodies: tuple         # per arm: (left_finger_link, right_finger_link) body ids
    plate_qpos: int              # qpos address of plate free joint
    plate_qvel: int
    plate_eq: int
    sponge_geom: int
    sponge_body: int
    table_geom: int
    pair_plate_table: int
    ee_sites: tuple              # (left gripper site, right sponge-face site)
    arm_qpos: tuple              # per arm: array of 6 qpos addresses
    arm_dof: tuple               # per arm: array of 6 dof addresses
    arm_jnt: tuple               # per arm: array of 6 joint ids
    finger_qpos: tuple           # per arm: qpos addr of the actuated finger joint
    arm_act: tuple               # per arm: array of 6 actuator ids
    gripper_act: tuple           # per arm: gripper actuator id
    arm_bodies: tuple            # per arm: set of body ids (sponge counts as right arm)


def cell_layout(cfg: HERAConfig) -> np.ndarray:
    n, s = cfg.grid_n, cfg.cell_size
    coords = (np.arange(n) - (n - 1) / 2) * s
    xy = np.array([(x, y) for x in coords for y in coords])
    return xy[np.linalg.norm(xy, axis=1) <= cfg.region_radius + 1e-9]


def build_model(cfg: HERAConfig) -> tuple[mujoco.MjModel, SceneIds]:
    spec, xy = build_spec(cfg)
    model = spec.compile()
    ids = _ids(model, xy)
    model.eq_active0[ids.plate_eq] = 0          # the env enables it for curriculum=plate_fixed
    return model, ids


def build_spec(cfg: HERAConfig):
    """The HERA scene as an (uncompiled) MjSpec plus the cell layout. v0.3: split out of build_model so the MJX
    port (hera/mjx/model.py) can apply its collision simplifications to exactly the same scene."""
    spec = mujoco.MjSpec.from_file(str(ALOHA_SCENE))
    for key in list(spec.keys):          # Menagerie keyframes don't know about the plate's free joint
        spec.delete(key)
    spec.visual.global_.offwidth = max(640, cfg.render_size[0])
    spec.visual.global_.offheight = max(480, cfg.render_size[1])
    spec.visual.quality.shadowsize = cfg.shadow_size   # Menagerie uses 8192: ~3 s/frame on software GL

    table = spec.geom("table")
    table.contype, table.conaffinity = 4, 1

    # ---- plate ----
    px, py = cfg.plate_pos
    top_z = -0.0009                                    # Menagerie table top height
    plate = spec.worldbody.add_body(name="plate", pos=[px, py, top_z + cfg.plate_half_height])
    plate.add_freejoint(name="plate_free")
    plate.add_geom(name="plate_disk", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   size=[cfg.plate_radius, cfg.plate_half_height, 0], mass=cfg.plate_mass,
                   rgba=[0.82, 0.84, 0.88, 1], contype=2, conaffinity=3, condim=3,
                   friction=[cfg.plate_surface_friction, 0.005, 0.0001])
    # v0.2 graspable rim lip: a ring of thin boxes standing on the plate's outer edge (part of the plate body,
    # massless so the plate's mass/inertia are unchanged). Same collision bits as the disk.
    r_lip = cfg.plate_radius - cfg.lip_thickness / 2
    seg_half = r_lip * np.pi / cfg.lip_segments * 1.04
    for k in range(cfg.lip_segments):
        th = 2 * np.pi * k / cfg.lip_segments
        plate.add_geom(name=f"lip_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[r_lip * np.cos(th), r_lip * np.sin(th), cfg.plate_half_height + cfg.lip_height / 2],
                       quat=[np.cos(th / 2), 0, 0, np.sin(th / 2)],
                       size=[cfg.lip_thickness / 2, seg_half, cfg.lip_height / 2], density=0,
                       rgba=[0.74, 0.76, 0.82, 1], contype=2, conaffinity=3, condim=3,
                       friction=[cfg.plate_surface_friction, 0.005, 0.0001])
    plate.add_site(name="plate_center", pos=[0, 0, cfg.plate_half_height], size=[0.005, 0, 0])
    xy = cell_layout(cfg)
    half = cfg.cell_size / 2 * 0.92
    for i, (cx, cy) in enumerate(xy):
        plate.add_geom(name=f"cell_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[cx, cy, cfg.plate_half_height + 0.0006], size=[half, half, 0.0005],
                       rgba=list(DIRTY_RGBA), contype=0, conaffinity=0, density=0, group=1)
    spec.add_pair(name="plate_table", geomname1="plate_disk", geomname2="table", condim=3,
                  friction=[cfg.plate_table_friction, cfg.plate_table_friction, 0.005, 0.0001, 0.0001])
    weld = spec.add_equality(name="plate_fix", type=mujoco.mjtEq.mjEQ_WELD, name1="plate",
                             objtype=mujoco.mjtObj.mjOBJ_BODY)
    # anchor 0, relpose quat 0 -> compiler computes relpose from qpos0 (MjSpec's default data would not)
    weld.data = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    # ---- sponge: rigidly mounted beyond the right fingertips (tool frame = gripper_link frame) ----
    hx, hy, hz = cfg.sponge_half_size
    sx = 0.13 + 0.008 + hx                              # gripper site sits at x=0.13 in gripper_link
    sponge = spec.body("right/gripper_link").add_body(name="sponge", pos=[sx, 0, -0.003])
    sponge.add_geom(name="sponge_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], mass=0.02,
                    rgba=[0.98, 0.85, 0.15, 1], contype=2, conaffinity=2, condim=3,
                    friction=[cfg.sponge_friction, 0.005, 0.0001],
                    solref=list(cfg.sponge_solref), solimp=[*cfg.sponge_solimp, 0.5, 2])
    sponge.add_site(name="sponge_face", pos=[hx, 0, 0], size=[0.004, 0, 0])

    # ---- v0.2 finger pads (left gripper): Menagerie's fingertips touch through three 0.6 mm spheres spread ~1 cm,
    # which is a near-point contact that can't resist the plate twisting about the grasp. A real ALOHA 2 finger has a
    # flat pad (grip tape); this box stands in for it. Pads sit on the inner face (finger-link +z is inward), level
    # with Menagerie's pad spheres. Added programmatically; the vendored XML stays untouched.
    if cfg.finger_pads:
        px_, py_, pz_ = cfg.finger_pad_half
        for side, sy in (("left", -1), ("right", 1)):
            fb = spec.body(f"left/{side}_finger_link")
            fb.add_geom(name=f"left/{side}_pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[0.0176, sy * 0.082, 0.0276 - pz_], size=[px_, py_, pz_], density=0,
                        rgba=[0.1, 0.1, 0.1, 1], contype=1, conaffinity=1, condim=4,
                        friction=[cfg.finger_pad_friction, 0.01, 0.0001], group=3)

    # ---- v0.4.1: no finger-finger self contact within a gripper (convex-hull overlap artifact; see config) ----
    if getattr(cfg, "exclude_finger_self_contact", True):
        for a in ("left", "right"):
            spec.add_exclude(bodyname1=f"{a}/left_finger_link", bodyname2=f"{a}/right_finger_link")

    # ---- cameras ----
    spec.worldbody.add_camera(name="hera_top", pos=[px, py, 0.62], quat=[1, 0, 0, 0], fovy=40)
    spec.worldbody.add_camera(name="hera_view", pos=[px, -0.48, 0.42],
                              quat=_xyaxes_to_quat([1, 0, 0, 0, 0.62, 0.78]), fovy=50)

    # Gravity compensation on the arm links. The real ALOHA servos have integral action that removes static sag;
    # the Menagerie model uses pure P position servos (2-3 cm sag at the plate). gravcomp is our stand-in. Documented.
    for b in spec.bodies:
        if b.name.startswith(("left/", "right/")) or b.name == "sponge":
            b.gravcomp = 1.0

    if cfg.visual_style == "showcase":            # visual-only additions; physics is unchanged
        from hera.envs.showcase import apply_showcase
        apply_showcase(spec, cfg, plate, sponge, xy)
    return spec, xy


def _ids(m: mujoco.MjModel, xy: np.ndarray) -> SceneIds:
    nid = lambda t, n: mujoco.mj_name2id(m, t, n)
    J, B, G, S, A = (mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM,
                     mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_ACTUATOR)
    jnt = tuple(np.array([nid(J, f"{a}/{j}") for j in ARM_JOINTS]) for a in ARMS)
    sponge_body = nid(B, "sponge")
    arm_bodies = []
    for a in ARMS:
        root = nid(B, f"{a}/base_link")
        arm_bodies.append({b for b in range(m.nbody) if m.body_rootid[b] == root})
    pj = nid(J, "plate_free")
    return SceneIds(
        cell_geoms=np.array([nid(G, f"cell_{i}") for i in range(len(xy))]),
        cell_local_xy=xy.copy(),
        plate_body=nid(B, "plate"), plate_geom=nid(G, "plate_disk"),
        plate_geoms=np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == nid(B, "plate") and m.geom_contype[g]]),
        finger_bodies=tuple((nid(B, f"{a}/left_finger_link"), nid(B, f"{a}/right_finger_link")) for a in ARMS),
        plate_qpos=int(m.jnt_qposadr[pj]), plate_qvel=int(m.jnt_dofadr[pj]),
        plate_eq=nid(mujoco.mjtObj.mjOBJ_EQUALITY, "plate_fix"),
        sponge_geom=nid(G, "sponge_geom"), sponge_body=sponge_body, table_geom=nid(G, "table"),
        pair_plate_table=nid(mujoco.mjtObj.mjOBJ_PAIR, "plate_table"),
        ee_sites=(nid(S, "left/gripper"), nid(S, "sponge_face")),
        arm_qpos=tuple(m.jnt_qposadr[j] for j in jnt), arm_dof=tuple(m.jnt_dofadr[j] for j in jnt), arm_jnt=jnt,
        finger_qpos=tuple(int(m.jnt_qposadr[nid(J, f"{a}/left_finger")]) for a in ARMS),
        arm_act=tuple(np.array([nid(A, f"{a}/{j}") for j in ARM_JOINTS]) for a in ARMS),
        gripper_act=tuple(nid(A, f"{a}/gripper") for a in ARMS),
        arm_bodies=tuple(arm_bodies),
    )
