"""MJX version of the HERA scene (v0.3).

Starts from exactly the scene the CPU env uses (``hera.envs.scene.build_spec``) and applies the collision
simplifications MJX needs. Every simplification is listed in ``SIMPLIFICATIONS`` (and in the README):

* MJX (JAX backend) has no box-cylinder or box-box-with-mesh fast path and is very slow with many mesh pairs, so the
  MJX scene has **no implicit (contype/conaffinity) collisions at all**. Only the explicit contact pairs below exist.
* All mesh geoms (ALOHA visual and collision meshes, table meshes) and Menagerie's 0.6 mm fingertip spheres are
  removed. Every ALOHA body has an explicit <inertial>, so masses and inertias are unchanged. Rendering always uses
  the CPU model (same qpos layout), so visuals are unaffected.
* Arm-vs-arm collision is not simulated as contact. It is detected (safety termination, as in v0.2) with sphere
  proxies fitted to each link's collision mesh (``arm_proxies``).
* Plate support: the table box becomes a plane at the table-top height (plane-cylinder is supported).
* Sponge: the 2.4 x 5 x 7 cm box keeps its mass and its visual geom, but collides through two capsules along its
  length (radius = half its thickness, so the capsules' bottom is the sponge face). Box-cylinder is not in MJX.
* Grasp: the left finger pads (boxes) collide with the lip segments (boxes). MJX checks only the nearest
  ``max_geom_pairs`` pad-lip pairs (bounding-sphere broadphase) and keeps ``max_contact_points`` per pair type.
* Cone pyramidal instead of elliptic, condim 3 everywhere (pads were condim 4), fewer solver iterations.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from hera.config import HERAConfig
from hera.envs.scene import ARMS, ARM_JOINTS, build_model, build_spec, cell_layout

SIMPLIFICATIONS = [
    "No implicit collisions: only explicit contact pairs (plate-table, sponge-plate, sponge-table, left pads-lip).",
    "All mesh geoms removed (ALOHA links, table); masses unchanged (explicit inertials); rendering uses the CPU model.",
    "Menagerie fingertip spheres removed; the left gripper touches the plate only through its 30x20 mm pads.",
    "Robot links do not touch the plate or the table physically (only pads and sponge do); the right gripper housing "
    "and the left finger bodies can pass through the plate lip/table.",
    "Arm-arm collision is detected with sphere proxies fitted to the collision meshes (conservative), not contacts; "
    "the arms do not push each other, the episode terminates (arm_collision) as in v0.2.",
    "Table box -> plane at the table-top height for plate/sponge support.",
    "Sponge box collides through 2 capsules (r = half thickness) along its length; footprint test unchanged.",
    "Cone pyramidal (was elliptic), condim 3 everywhere (pads were 4), solver iterations/ls_iterations reduced.",
    "Pad-lip box-box pairs culled to the nearest max_geom_pairs; contacts per pair type capped (max_contact_points).",
    "Force readings come from pyramidal efc forces; 'n contacts' in the contact features counts MJX's fixed-size "
    "contact slots that are active, which differs from CPU contact counts.",
]


@dataclass
class MJXSceneInfo:
    """Static indices for the MJX env (numpy / python ints; closed over by jitted code)."""
    arm_qpos: np.ndarray        # (2, 6)
    arm_dof: np.ndarray         # (2, 6)
    arm_act: np.ndarray         # (2, 6)
    gripper_act: np.ndarray     # (2,)
    finger_qpos: np.ndarray     # (2,)
    jlo: np.ndarray             # (12,) joint lower limits
    jhi: np.ndarray
    ee_sites: np.ndarray        # (2,) left gripper site, sponge face site
    ee_bodies: np.ndarray       # (2,) bodies of the ee sites
    plate_body: int
    plate_qpos: int
    plate_qvel: int
    plate_eq: int
    sponge_geom: int            # visual box (pose for the footprint test)
    sponge_body: int
    pair_plate_table: int
    pad_geoms: np.ndarray       # (2,)
    sponge_col_geoms: np.ndarray
    plate_col_geoms: np.ndarray  # disk + lips
    cell_local_xy: np.ndarray   # (N, 2)
    proxy_body: np.ndarray      # (P,) arm-collision sphere proxies
    proxy_local: np.ndarray     # (P, 3)
    proxy_r: np.ndarray         # (P,)
    proxy_arm: np.ndarray       # (P,) 0 left, 1 right
    nominal_plate_qpos: np.ndarray
    nominal_plate_mass: float
    nominal_plate_inertia: np.ndarray


def _mesh_points_body(m: mujoco.MjModel, g: int) -> np.ndarray:
    """Vertices of a geom in its body frame (mesh vertices, or box corners / sphere surface samples)."""
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        s = m.geom_size[g]
        v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        # densify the faces so k-means places spheres along long boxes
        lin = np.linspace(-1, 1, 5)
        v = np.concatenate([v, np.array([[x, y, z] for x in lin for y in lin for z in lin]) * s])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        v = np.zeros((1, 3))
    else:
        return np.zeros((0, 3))
    return v @ R.T + m.geom_pos[g]


def _kmeans_spheres(pts: np.ndarray, k: int, iters: int = 30):
    rng = np.random.default_rng(0)
    k = min(k, len(pts))
    # farthest-point init (deterministic)
    c = [pts[0]]
    for _ in range(1, k):
        d = np.min(np.linalg.norm(pts[:, None] - np.array(c)[None], axis=-1), axis=1)
        c.append(pts[np.argmax(d)])
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=-1), axis=1)
        for j in range(k):
            if np.any(lab == j):
                c[j] = pts[lab == j].mean(0)
    lab = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=-1), axis=1)
    r = np.array([np.linalg.norm(pts[lab == j] - c[j], axis=1).max() if np.any(lab == j) else 0.0 for j in range(k)])
    del rng
    return c, r


# links that can reach the other arm (same list v0.2's clearance measurement uses) + the sponge
PROXY_BODIES = ("upper_forearm_link", "lower_forearm_link", "wrist_link", "gripper_link", "gripper_base",
                "left_finger_link", "right_finger_link")


def arm_proxies(m: mujoco.MjModel, ids, spheres_per_10cm: float = 15.0, max_k: int = 32):
    """Sphere proxies per arm link, fitted to the CPU model's collision geoms (meshes + pads + sponge box).
    Radii are the max distance of the assigned vertices, so proxies contain the meshes (conservative: on the v0.2
    scripted condition-C trajectory the proxies read ~15 mm less clearance than the true mesh distance)."""
    body, local, rad, arm = [], [], [], []
    for a, bodies in enumerate(ids.arm_bodies):
        keep = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{ARMS[a]}/{n}") for n in PROXY_BODIES}
        if a == 1:
            keep.add(ids.sponge_body)
        for b in sorted(bodies & keep):
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
            pts = [_mesh_points_body(m, g) for g in gs]
            pts = [p for p in pts if len(p)]
            if not pts:
                continue
            P = np.concatenate(pts)
            ext = np.linalg.norm(P.max(0) - P.min(0))
            k = int(np.clip(np.ceil(ext / 0.10 * spheres_per_10cm), 1, max_k))
            c, r = _kmeans_spheres(P, k)
            body += [b] * len(c); local += list(c); rad += list(r); arm += [a] * len(c)
    return np.array(body), np.array(local), np.array(rad), np.array(arm)


def build_mjx_model(cfg: HERAConfig, iterations: int = 8, ls_iterations: int = 8, max_geom_pairs: int = 8,
                    max_contact_points: int = 24, timestep: float | None = None, calib=None):
    """Returns (mj_model for MJX, MJXSceneInfo, cpu_model). The MJX model has the same qpos/qvel/ctrl layout as the
    CPU model (only geoms change), so states and renders transfer one to one."""
    from hera.mjx.calib import cone_enum, resolve, sponge_pair_params
    calib = resolve(calib)
    if calib.iterations is not None:
        iterations = calib.iterations
    if calib.ls_iterations is not None:
        ls_iterations = calib.ls_iterations
    cpu_model, cpu_ids = build_model(cfg)
    p_body, p_local, p_r, p_arm = arm_proxies(cpu_model, cpu_ids)

    spec, xy = build_spec(cfg)
    spec.option.cone = cone_enum(calib)          # v0.4.3: calib.cone (default pyramidal)
    spec.option.iterations = iterations
    spec.option.ls_iterations = ls_iterations
    if timestep is not None:
        spec.option.timestep = timestep
    # drop every mesh geom and the 0.6 mm fingertip spheres; turn implicit collisions off for the rest
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH or (g.name or "").split("/")[-1][:6] in ("left_g", "right_"):
            if g.type in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_SPHERE):
                spec.delete(g)
                continue
        g.contype, g.conaffinity = 0, 0
        if g.condim > 3:
            g.condim = 3
    for p in list(spec.pairs):
        spec.delete(p)
    for k in list(spec.excludes):
        spec.delete(k)
    # table plane at the table-top height (Menagerie table box top = -0.0009)
    spec.worldbody.add_geom(name="table_plane", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.0009],
                            size=[0.61, 0.37, 0.01], contype=0, conaffinity=0, rgba=[0, 0, 0, 0], group=4)
    # sponge collision capsules (sponge frame: x = thickness/face normal, y = width, z = length)
    hx, hy, hz = cfg.sponge_half_size
    sponge = spec.body("sponge")
    r = hx
    cap_names = []
    for k, yy in enumerate((-(hy - r) if hy > r else 0.0, (hy - r) if hy > r else 0.0)):
        n = f"sponge_cap{k}"
        sponge.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                        fromto=[0, yy, -(hz - r), 0, yy, hz - r], size=[r, 0, 0], density=0,
                        contype=0, conaffinity=0, condim=3, group=4,
                        friction=[cfg.sponge_friction, 0.005, 0.0001])
        cap_names.append(n)
    sp_solref, sp_solimp, sp_fr = sponge_pair_params(cfg, calib)   # v0.4.3 (default: the sponge's own values)
    spec.add_pair(name="plate_table", geomname1="plate_disk", geomname2="table_plane", condim=3,
                  friction=[cfg.plate_table_friction, cfg.plate_table_friction, 0.005, 0.0001, 0.0001])
    for n in cap_names:
        spec.add_pair(name=f"{n}_plate", geomname1=n, geomname2="plate_disk", condim=3,
                      friction=sp_fr, solref=sp_solref, solimp=sp_solimp)
        if calib.sponge_table:
            spec.add_pair(name=f"{n}_table", geomname1=n, geomname2="table_plane", condim=3,
                          friction=[cfg.sponge_friction, cfg.sponge_friction, 0.005, 0.0001, 0.0001],
                          solref=list(cfg.sponge_solref), solimp=[*cfg.sponge_solimp, 0.5, 2])
    pads = ["left/left_pad", "left/right_pad"] if cfg.finger_pads else []
    if not pads:
        raise ValueError("the MJX port needs finger_pads=True (the pads are the only grasp contact)")
    mu = max(cfg.finger_pad_friction, cfg.plate_surface_friction)
    for pad in pads:
        for k in range(cfg.lip_segments):
            kw = {}
            if calib.pad_mix_cpu:      # CPU: pad (1.5, 0.01, 1e-4) vs lip (0.6, 0.005, 1e-4) -> max per component
                kw = dict(friction=[mu, mu, 0.01, 0.0001, 0.0001])
            spec.add_pair(name=f"{pad}_lip{k}", geomname1=pad, geomname2=f"lip_{k}", condim=calib.pad_condim,
                          friction=kw.get("friction", [mu, mu, 0.005, 0.0001, 0.0001]))
    spec.add_numeric(name="max_geom_pairs", data=[max_geom_pairs])
    spec.add_numeric(name="max_contact_points", data=[max_contact_points])
    m = spec.compile()
    nid = lambda t, n: mujoco.mj_name2id(m, t, n)
    J, B, G, S, A = (mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM,
                     mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_ACTUATOR)
    assert m.nq == cpu_model.nq and m.nv == cpu_model.nv and m.nu == cpu_model.nu
    jnt = np.array([[nid(J, f"{a}/{j}") for j in ARM_JOINTS] for a in ARMS])
    eq = nid(mujoco.mjtObj.mjOBJ_EQUALITY, "plate_fix")
    m.eq_active0[eq] = 0
    pj = nid(J, "plate_free")
    pb = nid(B, "plate")
    # body ids are identical between the CPU and MJX model (only geoms were removed)
    for b in range(m.nbody):
        assert m.body(b).name == cpu_model.body(b).name
    ee_sites = np.array([nid(S, "left/gripper"), nid(S, "sponge_face")])
    info = MJXSceneInfo(
        arm_qpos=m.jnt_qposadr[jnt], arm_dof=m.jnt_dofadr[jnt],
        arm_act=np.array([[nid(A, f"{a}/{j}") for j in ARM_JOINTS] for a in ARMS]),
        gripper_act=np.array([nid(A, f"{a}/gripper") for a in ARMS]),
        finger_qpos=np.array([m.jnt_qposadr[nid(J, f"{a}/left_finger")] for a in ARMS]),
        jlo=m.jnt_range[jnt.ravel(), 0].copy(), jhi=m.jnt_range[jnt.ravel(), 1].copy(),
        ee_sites=ee_sites, ee_bodies=m.site_bodyid[ee_sites].copy(),
        plate_body=pb, plate_qpos=int(m.jnt_qposadr[pj]), plate_qvel=int(m.jnt_dofadr[pj]), plate_eq=eq,
        sponge_geom=nid(G, "sponge_geom"), sponge_body=nid(B, "sponge"),
        pair_plate_table=nid(mujoco.mjtObj.mjOBJ_PAIR, "plate_table"),
        pad_geoms=np.array([nid(G, p) for p in pads]),
        sponge_col_geoms=np.array([nid(G, n) for n in cap_names]),
        plate_col_geoms=np.array([nid(G, "plate_disk")] + [nid(G, f"lip_{k}") for k in range(cfg.lip_segments)]),
        cell_local_xy=cell_layout(cfg),
        proxy_body=p_body, proxy_local=p_local, proxy_r=p_r, proxy_arm=p_arm,
        nominal_plate_qpos=m.qpos0[m.jnt_qposadr[pj]:m.jnt_qposadr[pj] + 7].copy(),
        nominal_plate_mass=float(m.body_mass[pb]), nominal_plate_inertia=m.body_inertia[pb].copy(),
    )
    return m, info, cpu_model
