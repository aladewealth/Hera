"""v0.4.3: MJX contact calibration towards the CPU reference env (opt-in, default off).

The CPU env (``hera.envs.plate_clean_env``) is the reference. The MJX scene (``hera.mjx.model``) differs from it in
ways that matter for wiping, found on fixed action replays (``scripts/mjx_calib_diag.py``):

* **Sponge-plate contact parameters.** On CPU the sponge touches the plate through *implicit* geom-geom contacts, so
  MuJoCo mixes the two geoms' parameters: solref = mean(sponge (0.05, 1), plate default (0.02, 1)) = (0.035, 1),
  solimp = mean((0.3, 0.9, 0.01), default (0.9, 0.95, 0.001)) = (0.6, 0.925, 0.0055), friction = max(0.5, 0.6) = 0.6.
  The MJX port uses explicit pairs that copied the *sponge's own* values (solref 0.05, solimp 0.3/0.9/0.01,
  friction 0.5), i.e. a much softer, lower-friction sponge than the one the CPU policies were trained on.
* **Cone and solver.** CPU: elliptic cone, Newton, 100 iterations / 50 line-search, impratio 10. MJX port: pyramidal
  cone, 8 / 8 iterations.
* **Sponge collider.** CPU: the 2.4 x 5 x 7 cm box against the plate cylinder (1-4 contacts). MJX: two capsules
  (box-cylinder is not in MJX), 2 contacts each.

``ContactCalib`` collects the MJX-side knobs. ``None`` / ``ContactCalib()`` defaults reproduce the v0.4.2 MJX model
bit for bit; ``CPU_MATCH`` is the calibrated setting chosen in v0.4.3. Nothing here touches the shared MJCF
(``hera.envs.scene``), so CPU results are unchanged by construction.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ContactCalib:
    cone: str = "pyramidal"              # "pyramidal" (v0.4.2) | "elliptic" (CPU)
    iterations: int | None = None        # None: the env's own argument (default 8)
    ls_iterations: int | None = None
    sponge_params: str = "sponge"        # "sponge": the sponge geom's own solref/solimp/friction (v0.4.2)
                                         # "cpu_mix": what CPU MuJoCo's geom mixing gives for sponge vs plate disk
    sponge_solref: tuple | None = None   # explicit overrides (win over sponge_params)
    sponge_solimp: tuple | None = None
    sponge_friction: float | None = None
    sponge_table: bool = True            # v0.4.2 added sponge-table pairs; the CPU sponge (2/2) never touches the table (4/1)
    pad_condim: int = 3                  # CPU pads are condim 4 (torsional friction); mjx supports 1/3/4/6
    pad_mix_cpu: bool = False            # pad-lip friction/solref as CPU mixing gives (max friction, mean solref)
    # Sign of the sponge-plate world-frame contact force in the actor/critic obs (contact dims 66-68). CPU MuJoCo
    # orders the implicit contact as (plate_disk, sponge_geom) - cylinder before box - and mj_contactForce reports the
    # force in that contact's frame, so the CPU obs carries the force with the plate as geom1 (z > 0 when pressing).
    # The MJX pairs are (sponge capsule, plate_disk), which flips all three components. -1 restores the CPU sign.
    sponge_force_sign: float = 1.0
    # The left-grip contact-count obs (dim 63, tanh(n / 4)). MJX counts active fixed-size contact slots: the pad-lip
    # box-box pairs fill ~12-16 of them during a grasp, while CPU MuJoCo reports 4 contacts on ~75 % of grasp steps
    # (4-5 on ~95 %; bc_pose closed loop, C seed 1). The CPU-trained actor therefore saw tanh(1) = 0.76 and MJX fed it
    # ~1.0 for the whole hold. A cap at 4 puts the MJX count on the CPU's mode. None = no cap (v0.4.2).
    left_count_cap: int | None = None

    def as_dict(self):
        return dataclasses.asdict(self)


DEFAULT = ContactCalib()


def _mean(a, b):
    return [(x + y) / 2 for x, y in zip(a, b)]


def cpu_mix_sponge(cfg):
    """solref, solimp (5), friction (5) of the CPU env's sponge_geom vs plate_disk contact (MuJoCo default mixing:
    solmix 1 each -> arithmetic mean of solref/solimp, max of friction)."""
    d_ref, d_imp = [0.02, 1.0], [0.9, 0.95, 0.001, 0.5, 2.0]
    solref = _mean(list(cfg.sponge_solref), d_ref)
    solimp = _mean([*cfg.sponge_solimp, 0.5, 2.0], d_imp)
    mu = max(cfg.sponge_friction, cfg.plate_surface_friction)
    return solref, solimp, [mu, mu, 0.005, 0.0001, 0.0001]


def sponge_pair_params(cfg, calib: ContactCalib):
    if calib.sponge_params == "cpu_mix":
        solref, solimp, fr = cpu_mix_sponge(cfg)
    elif calib.sponge_params == "sponge":
        solref, solimp = list(cfg.sponge_solref), [*cfg.sponge_solimp, 0.5, 2]
        fr = [cfg.sponge_friction, cfg.sponge_friction, 0.005, 0.0001, 0.0001]
    else:
        raise ValueError(calib.sponge_params)
    if calib.sponge_solref is not None:
        solref = list(calib.sponge_solref)
    if calib.sponge_solimp is not None:
        solimp = list(calib.sponge_solimp) + [0.5, 2.0][len(calib.sponge_solimp) - 3:] if len(calib.sponge_solimp) < 5 \
            else list(calib.sponge_solimp)
    if calib.sponge_friction is not None:
        fr = [calib.sponge_friction, calib.sponge_friction, 0.005, 0.0001, 0.0001]
    return solref, solimp, fr


def cone_enum(calib: ContactCalib):
    return {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[calib.cone]


# The calibrated setting (chosen in v0.4.3 from scripts/mjx_calib_diag.py sweeps; see results/v0.4.3_mjx_calibration.md)
CPU_MATCH = ContactCalib(cone="elliptic", iterations=30, ls_iterations=20, sponge_params="cpu_mix",
                         sponge_table=False, sponge_force_sign=-1.0, left_count_cap=4)

PRESETS = {"default": DEFAULT, "cpu_match": CPU_MATCH}


def resolve(calib) -> ContactCalib:
    if calib is None:
        return DEFAULT
    if isinstance(calib, str):
        return PRESETS[calib]
    if isinstance(calib, dict):
        return ContactCalib(**calib)
    return calib


def describe(m: mujoco.MjModel) -> dict:
    return dict(cone=int(m.opt.cone), iterations=int(m.opt.iterations), ls_iterations=int(m.opt.ls_iterations),
                impratio=float(m.opt.impratio), npair=int(m.npair),
                pairs={m.pair(i).name: dict(solref=np.round(m.pair_solref[i], 4).tolist(),
                                            solimp=np.round(m.pair_solimp[i], 4).tolist(),
                                            friction=np.round(m.pair_friction[i], 4).tolist(), dim=int(m.pair_dim[i]))
                       for i in range(m.npair) if "lip" not in m.pair(i).name or m.pair(i).name.endswith("lip0")})


# Dynamic parity gate (tests/test_mjx_calibration.py, scripts/mjx_calib_diag.py): the CPU scripted teacher's actions
# replayed open loop in both sims from the same reset, compared step by step.
DYN_TOL = dict(
    fn_ratio=(0.85, 1.15),     # mean MJX / CPU sponge normal force while both are in contact (10-step smoothing)
    fn_meanabs=0.6,            # [N] mean |MJX - CPU| sponge normal force over all steps
    cov_maxabs=0.08,           # coverage trajectory gap
    drift_maxabs=8.0,          # [mm] plate xy drift trajectory gap
    fz_sign_agree=0.9,         # fraction of both-in-contact steps where the obs sponge force z (dim 68) agrees in sign
)


def dyn_gap(cpu_rows, mjx_rows):
    """Per-step gaps between two diag traces (rows from scripts/mjx_calib_diag.py: fn, cov, drift, obs)."""
    n = min(len(cpu_rows), len(mjx_rows))
    g = {}
    for k in ("fn", "cov", "drift"):
        c = np.array([r[k] for r in cpu_rows[:n]]); m = np.array([r[k] for r in mjx_rows[:n]])
        g[f"{k}_maxabs"] = float(np.abs(c - m).max())
        g[f"{k}_meanabs"] = float(np.abs(c - m).mean())
    c = np.array([r["fn"] for r in cpu_rows[:n]]); m = np.array([r["fn"] for r in mjx_rows[:n]])
    k = np.ones(10) / 10
    cs, ms = np.convolve(c, k, "same"), np.convolve(m, k, "same")
    both = (c > 0) & (m > 0)
    g["fn_ratio"] = float(ms[both].mean() / max(cs[both].mean(), 1e-9)) if both.any() else float("nan")
    if "obs" in cpu_rows[0] and "obs" in mjx_rows[0]:
        fc = np.array([r["obs"][68] for r in cpu_rows[:n]]); fm = np.array([r["obs"][68] for r in mjx_rows[:n]])
        sel = both & (np.abs(fc) > 0.02) & (np.abs(fm) > 0.02)
        g["fz_sign_agree"] = float((np.sign(fc[sel]) == np.sign(fm[sel])).mean()) if sel.any() else float("nan")
    g["n"] = n
    return g


def dyn_verdict(g, tol=DYN_TOL):
    v = dict(fn_ratio=tol["fn_ratio"][0] <= g["fn_ratio"] <= tol["fn_ratio"][1],
             fn_meanabs=g["fn_meanabs"] <= tol["fn_meanabs"], cov_maxabs=g["cov_maxabs"] <= tol["cov_maxabs"],
             drift_maxabs=g["drift_maxabs"] <= tol["drift_maxabs"])
    if "fz_sign_agree" in g:
        v["fz_sign_agree"] = g["fz_sign_agree"] >= tol["fz_sign_agree"]
    v["all_ok"] = all(v.values())
    return v
