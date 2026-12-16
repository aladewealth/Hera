"""Showcase visuals (cfg.visual_style == "showcase"): a kitchen-like set, ceramic plate, two-layer sponge, grime blobs,
key + fill lighting with soft shadows. Everything here is VISUAL ONLY (contype = conaffinity = 0, or material/colour
changes) so physics is identical to the basic style. The basic style (training, the 96x96 policy camera, tests) never
calls this module.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

TEX_DIR = Path(__file__).resolve().parents[1] / "assets" / "hera_textures"
TABLE_TOP = -0.0009
GRIME = np.array([[0.30, 0.20, 0.09], [0.40, 0.31, 0.13], [0.50, 0.24, 0.10], [0.36, 0.33, 0.17]])
BLOBS_PER_CELL = 9


def _lookat_quat(pos, target, up=(0, 0, 1)):
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    z = pos - target; z /= np.linalg.norm(z)            # camera looks along -z
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], axis=1).flatten())
    return q


def _vis(body, **kw):
    kw.setdefault("contype", 0); kw.setdefault("conaffinity", 0); kw.setdefault("density", 0); kw.setdefault("group", 0)
    return body.add_geom(**kw)


def apply_showcase(spec: mujoco.MjSpec, cfg, plate_body, sponge_body, cell_xy) -> None:
    w, h = cfg.showcase_size
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, w)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, h)
    spec.visual.quality.shadowsize = cfg.showcase_shadow_size
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.diffuse = [0.15, 0.15, 0.15]
    spec.visual.headlight.ambient = [0.22, 0.21, 0.20]
    spec.visual.headlight.specular = [0, 0, 0]

    # ---- textures / materials ----
    def tex(name, file=None, **kw):
        t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, **kw)
        if file:
            t.file = str(TEX_DIR / file)
        return t

    def mat(name, texture=None, **kw):
        m = spec.add_material(name=name, **kw)
        if texture:
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        return m

    tex("hera_granite", "granite.png"); tex("hera_oak", "oak_floor.png"); tex("hera_tile", "subway_tile.png")
    mat("hera_counter", "hera_granite", texuniform=True, texrepeat=[2.2, 2.2], specular=0.35, shininess=0.6,
        reflectance=0.08)
    mat("hera_floor", "hera_oak", texuniform=True, texrepeat=[1.2, 1.2], specular=0.2, shininess=0.4)
    mat("hera_backsplash", "hera_tile", texuniform=True, texrepeat=[3.5, 3.5], specular=0.5, shininess=0.8)
    mat("hera_cabinet", rgba=[0.33, 0.43, 0.40, 1], specular=0.15, shininess=0.3)
    mat("hera_wall", rgba=[0.93, 0.90, 0.84, 1], specular=0.05)
    mat("hera_ceramic", rgba=[0.97, 0.97, 0.96, 1], specular=0.9, shininess=0.95)
    mat("hera_rim", rgba=[0.90, 0.93, 0.98, 1], specular=0.9, shininess=0.95)
    mat("hera_steel", rgba=[0.75, 0.76, 0.78, 1], specular=0.9, shininess=0.9, reflectance=0.2)

    # ---- hide the ALOHA aluminium rig + Menagerie table meshes (visual only), recolour the floor ----
    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.material = "hera_floor"
        elif g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.group = 5                                            # not rendered (groups 0-2 are)
    wb = spec.worldbody
    # ---- kitchen set ----
    ct = 0.03
    _vis(wb, name="hera_countertop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.95, 0.42, ct / 2],
         pos=[0, 0.12, TABLE_TOP - ct / 2], material="hera_counter")
    _vis(wb, name="hera_cabinets", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.93, 0.38, (0.75 - ct - 0.1) / 2],
         pos=[0, 0.14, -0.75 + 0.1 + (0.75 - ct - 0.1) / 2], material="hera_cabinet")
    _vis(wb, name="hera_kick", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.92, 0.35, 0.05], pos=[0, 0.16, -0.70],
         rgba=[0.12, 0.12, 0.12, 1])
    for i, x in enumerate(np.linspace(-0.62, 0.62, 4)):          # cabinet door seams + steel bar handles
        _vis(wb, name=f"hera_seam_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.001, 0.29],
             pos=[x, -0.2405, -0.36], rgba=[0.18, 0.22, 0.21, 1])
        for s in (-1, 1):
            _vis(wb, name=f"hera_handle_{i}_{s}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.006, 0.06, 0],
                 pos=[x + s * 0.05, -0.252, -0.16], quat=[0.7071, 0.7071, 0, 0], material="hera_steel")
    # vertical panels are rotated so their local xy plane is the visible face (2D textures map onto local xy)
    q_wall = [0.7071, -0.7071, 0, 0]
    _vis(wb, name="hera_backsplash", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.95, 0.30, 0.01],
         pos=[0, 0.545, TABLE_TOP + 0.30], quat=q_wall, material="hera_backsplash")
    _vis(wb, name="hera_side_wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 1.2, 1.6], pos=[-1.0, -0.4, 0.3],
         material="hera_wall")
    _vis(wb, name="hera_fridge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.40, 0.95], pos=[-0.97, 0.15, 0.2],
         material="hera_steel")
    _vis(wb, name="hera_wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2.5, 0.02, 1.6], pos=[0, 0.58, 0.3],
         material="hera_wall")
    _vis(wb, name="hera_shelf", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.09, 0.012],
         pos=[-0.35, 0.47, 0.52], rgba=[0.55, 0.38, 0.22, 1])
    for i, (x, r, col) in enumerate([(-0.62, 0.035, [0.85, 0.35, 0.25, 1]), (-0.50, 0.03, [0.95, 0.95, 0.93, 1]),
                                     (-0.39, 0.028, [0.25, 0.45, 0.55, 1])]):
        _vis(wb, name=f"hera_jar_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, 0.05, 0],
             pos=[x, 0.47, 0.532 + 0.05], rgba=col)
    # a spare plate on the far right of the counter, a towel on the left: props, visual only
    _vis(wb, name="hera_towel", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.09, 0.14, 0.006],
         pos=[-0.72, 0.18, TABLE_TOP + 0.006], quat=[0.985, 0, 0, 0.17], rgba=[0.80, 0.30, 0.25, 1])
    _vis(wb, name="hera_spare_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.11, 0.006, 0],
         pos=[0.74, 0.30, TABLE_TOP + 0.006], material="hera_ceramic")

    # ---- lighting: key (shadows, soft) + fill + rim; drop Menagerie's three overhead lights ----
    for lt in list(spec.worldbody.lights):
        lt.active = False
    key = wb.add_light(name="hera_key", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[0.9, -1.0, 1.6],
                       dir=[-0.5, 0.55, -0.85], castshadow=True, diffuse=[0.95, 0.9, 0.82], specular=[0.35] * 3,
                       cutoff=40, exponent=2)
    key.bulbradius = 0.08                                           # soft shadow penumbra
    wb.add_light(name="hera_fill", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-1.0, -0.6, 1.2],
                 dir=[0.6, 0.4, -0.7], castshadow=False, diffuse=[0.35, 0.38, 0.45], specular=[0.05] * 3)
    wb.add_light(name="hera_top", type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[0.0, 0.25, 1.4], dir=[0, -0.1, -1],
                 castshadow=False, diffuse=[0.35, 0.33, 0.30], specular=[0.1] * 3, cutoff=60)

    # ---- cinematic cameras ----
    tgt = [cfg.plate_pos[0], cfg.plate_pos[1] + 0.02, 0.02]
    cin = [0.52, -0.84, 0.64]
    wb.add_camera(name="hera_cinematic", pos=cin, quat=_lookat_quat(cin, [tgt[0] - 0.03, tgt[1] + 0.05, 0.08]),
                  fovy=40)
    hero = list(cfg.showcase_hero_pos)
    wb.add_camera(name="hera_hero", pos=hero, quat=_lookat_quat(hero, [tgt[0], tgt[1] + 0.03, 0.03]), fovy=40)

    # ---- plate: glossy ceramic, slightly blue rim lip ----
    for g in plate_body.geoms:
        if g.name == "plate_disk":
            g.material = "hera_ceramic"; g.rgba = [1, 1, 1, 1]
        elif g.name.startswith("lip_"):
            g.rgba = [0, 0, 0, 0]                                   # boxes still collide; a smooth ring is drawn
        elif g.name.startswith("cell_"):
            g.rgba = [0, 0, 0, 0]                                   # squares hidden; grime blobs stand in
    n = 160
    r_mid = cfg.plate_radius - cfg.lip_thickness / 2
    ri, ro = r_mid - cfg.lip_thickness / 2, r_mid + cfg.lip_thickness / 2
    z0, z1 = cfg.plate_half_height - 0.001, cfg.plate_half_height + cfg.lip_height
    th = 2 * np.pi * np.arange(n) / n
    verts = np.concatenate([np.c_[r * np.cos(th), r * np.sin(th), np.full(n, z)]
                            for r, z in ((ri, z0), (ro, z0), (ri, z1), (ro, z1))])
    faces = []
    for k in range(n):
        k2 = (k + 1) % n
        i0, o0, i1, o1 = k, n + k, 2 * n + k, 3 * n + k
        j0, p0, j1, p1 = k2, n + k2, 2 * n + k2, 3 * n + k2
        faces += [[o0, p0, p1], [o0, p1, o1],          # outer wall
                  [i0, i1, j1], [i0, j1, j0],          # inner wall
                  [i1, o1, p1], [i1, p1, j1]]          # top
    spec.add_mesh(name="hera_rim_ring", uservert=verts.flatten().tolist(),
                  userface=np.array(faces).flatten().tolist())
    _vis(plate_body, name="hera_rim_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="hera_rim_ring",
         material="hera_rim")
    rng = np.random.default_rng(7)
    half = cfg.cell_size / 2
    for i, (cx, cy) in enumerate(cell_xy):
        for k in range(BLOBS_PER_CELL):
            r = rng.uniform(0.004, 0.012)
            ox, oy = rng.uniform(-half, half, 2)
            col = GRIME[rng.integers(len(GRIME))] * rng.uniform(0.8, 1.15)
            ang = rng.uniform(0, np.pi)
            _vis(plate_body, name=f"grime_{i}_{k}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                 size=[r, r * rng.uniform(0.25, 0.9), 0.0006],
                 pos=[cx + ox, cy + oy, cfg.plate_half_height + 0.0003 + 0.00004 * k],
                 quat=[np.cos(ang / 2), 0, 0, np.sin(ang / 2)],
                 rgba=[*np.clip(col, 0, 1), rng.uniform(0.45, 0.8)], group=1)

    # ---- sponge: yellow foam + green scour layer on the wiping face (tool +x points down) ----
    hx, hy, hz = cfg.sponge_half_size
    for g in sponge_body.geoms:
        if g.name == "sponge_geom":
            g.rgba = [0, 0, 0, 0]
    sc = 0.0035
    _vis(sponge_body, name="sponge_scour", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sc / 2, hy * 1.01, hz * 1.01],
         pos=[hx - sc / 2, 0, 0], rgba=[0.16, 0.52, 0.22, 1])
    _vis(sponge_body, name="sponge_foam", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx - sc / 2, hy * 1.02, hz * 1.02],
         pos=[-sc / 2, 0, 0], rgba=[0.98, 0.83, 0.18, 1])


def grime_ids(model, n_cells):
    ids = np.zeros((n_cells, BLOBS_PER_CELL), int)
    for i in range(n_cells):
        for k in range(BLOBS_PER_CELL):
            ids[i, k] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"grime_{i}_{k}")
    return ids
