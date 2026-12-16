"""HERA v0.2 evaluation: scripted bimanual controller under the stabilisation conditions.

  python scripts/eval_conditions.py                       # 10 seeds x {A, B, C, C+randomized}
  python scripts/eval_conditions.py --seeds 3 --out /tmp/x

The 90 % coverage threshold is applied HERE, at evaluation time; the controller runs its full plan regardless.
Success = coverage >= 90 % AND plate stable throughout (max deviation < tolerance) AND no safety violation AND both
arms in a valid final state (env.final_state_check). Writes <out>/v0.2_conditions.{json,md,png}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hera  # noqa: E402
from hera.controllers.stabilizer import BimanualScriptedController  # noqa: E402

CONDITIONS = {
    "A": ("configs/condition_A.json", "A: plate pinned (weld), left arm parked"),
    "B": ("configs/condition_B.json", "B: plate free, no stabilising arm"),
    "C": ("configs/condition_C.json", "C: plate free, left arm grasps the rim"),
    "C+rand": ("configs/condition_C_randomized.json", "C + plate_randomized (pose, mass, friction, dirt)"),
}
CLEARANCE_BODIES = ("upper_forearm_link", "lower_forearm_link", "wrist_link", "gripper_link", "gripper_base",
                    "left_finger_link", "right_finger_link")


def arm_geoms(u, arm):
    m = u.model
    names = [f"{('left', 'right')[arm]}/{b}" for b in CLEARANCE_BODIES]
    bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    if arm == 1:
        bids.add(u.ids.sponge_body)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bids and m.geom_contype[g]]


def min_clearance(u, gl, gr, distmax=0.25):
    ft = np.zeros(6)
    return min(mujoco.mj_geomDistance(u.model, u.data, a, b, distmax, ft) for a in gl for b in gr)


def run_episode(cfg_path, seed, clearance_every=5):
    env = gym.make(hera.ENV_ID, config=str(ROOT / cfg_path))
    u = env.unwrapped
    env.reset(seed=seed)
    ctl = BimanualScriptedController(env)
    gl, gr = arm_geoms(u, 0), arm_geoms(u, 1)
    f_sponge, f_grip, clear = [], [], []
    cross_contact_steps = 0
    t0 = time.time()
    for t in range(u.cfg.max_episode_steps):
        _, _, term, trunc, info = env.step(ctl.act())
        f_sponge.append(info["sponge_normal_force"])
        f_grip.append(info["gripper_normal_force"])
        if t % clearance_every == 0:
            clear.append(min_clearance(u, gl, gr))
        if info["safety_violation"] == "arm_collision":
            cross_contact_steps += 1
        if term or trunc or ctl.finished:
            break
    fs, fg = np.array(f_sponge), np.array(f_grip)
    s = ctl.summary()
    out = dict(
        seed=seed, steps=t + 1, controller_finished=ctl.finished, raster_aborted=s["raster_aborted"],
        coverage=info["coverage"],
        max_disp_pos_mm=1000 * info["max_plate_disp_pos"], final_disp_pos_mm=1000 * info["plate_disp_pos"],
        max_disp_yaw_deg=float(np.degrees(info["max_plate_disp_yaw"])),
        final_disp_yaw_deg=float(np.degrees(info["plate_disp_yaw"])),
        stable=info["max_plate_deviation"] < 1.0,
        sponge_force_peak=float(fs.max()), sponge_force_mean=float(fs[fs > 0].mean()) if (fs > 0).any() else 0.0,
        sponge_contact_frac=float((fs > 0).mean()),
        gripper_force_peak=float(fg.max()), gripper_force_mean=float(fg[fg > 0].mean()) if (fg > 0).any() else 0.0,
        grasp_established=s["grasp_established"], grasp_lost_steps=s["grasp_lost_steps"],
        safety_violation=info["safety_violation"], arm_collision=info["safety_violation"] == "arm_collision",
        cross_arm_contact_steps=cross_contact_steps, min_arm_clearance_mm=1000 * float(min(clear)),
        safety_interventions=info["safety_interventions"],
        final_state_ok=info["final_state_ok"], final_state_reasons=info["final_state_reasons"],
        success=info["is_success"], wall_s=round(time.time() - t0, 2),
    )
    env.close()
    return out


def aggregate(eps):
    def ms(k):
        v = np.array([e[k] for e in eps], float)
        return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}
    keys = ["coverage", "max_disp_pos_mm", "final_disp_pos_mm", "max_disp_yaw_deg", "final_disp_yaw_deg",
            "sponge_force_peak", "sponge_force_mean", "sponge_contact_frac", "gripper_force_peak",
            "gripper_force_mean", "min_arm_clearance_mm", "safety_interventions", "steps"]
    agg = {k: ms(k) for k in keys}
    n = len(eps)
    viol = {}
    for e in eps:
        if e["safety_violation"]:
            viol[e["safety_violation"]] = viol.get(e["safety_violation"], 0) + 1
    agg.update(
        episodes=n,
        success_rate=sum(e["success"] for e in eps) / n,
        coverage_ge_90_rate=sum(e["coverage"] >= 0.9 for e in eps) / n,
        stable_rate=sum(e["stable"] for e in eps) / n,
        collision_frequency=sum(e["arm_collision"] for e in eps) / n,
        safety_terminations=viol, safety_termination_rate=sum(bool(e["safety_violation"]) for e in eps) / n,
        final_state_ok_rate=sum(e["final_state_ok"] for e in eps) / n,
        grasp_established_rate=sum(e["grasp_established"] for e in eps) / n,
        raster_aborted_rate=sum(e["raster_aborted"] for e in eps) / n,
    )
    return agg


def write_md(results, path):
    pm = lambda a, k, f=1.0, d=1: f"{a[k]['mean'] * f:.{d}f} ± {a[k]['std'] * f:.{d}f}"
    lines = ["# HERA v0.2: stabilisation conditions (scripted controller, no learning)", "",
             f"{results['meta']['seeds']} seeds per condition (seeds 0..{results['meta']['seeds'] - 1}), "
             "reset_noise on (arm joints ±0.02 rad; free plate ±5 mm, ±0.05 rad). Mean ± std over seeds.", "",
             "Success = coverage ≥ 90 % AND plate stable (max drift < 20 mm and < 0.2 rad throughout) AND no safety "
             "violation AND both arms in a valid final state. 90 % is an evaluation threshold only.", "",
             "| condition | coverage % | success | max disp mm | final disp mm | max yaw ° | final yaw ° | "
             "sponge F peak / mean N | gripper F peak / mean N | collisions | safety terms | final state OK | "
             "min arm clearance mm |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results["conditions"].items():
        a = r["aggregate"]
        lines.append(
            f"| {name} | {pm(a, 'coverage', 100)} | {a['success_rate'] * a['episodes']:.0f}/{a['episodes']} | "
            f"{pm(a, 'max_disp_pos_mm')} | {pm(a, 'final_disp_pos_mm')} | {pm(a, 'max_disp_yaw_deg')} | "
            f"{pm(a, 'final_disp_yaw_deg')} | {a['sponge_force_peak']['mean']:.1f} / "
            f"{a['sponge_force_mean']['mean']:.1f} | {a['gripper_force_peak']['mean']:.1f} / "
            f"{a['gripper_force_mean']['mean']:.1f} | {a['collision_frequency'] * a['episodes']:.0f}/{a['episodes']} | "
            f"{sum(a['safety_terminations'].values())} {a['safety_terminations'] or ''} | "
            f"{a['final_state_ok_rate'] * a['episodes']:.0f}/{a['episodes']} | {pm(a, 'min_arm_clearance_mm')} |")
    lines += ["", "Conditions:"] + [f"- **{k}**: {v[1]} (`{v[0]}`)" for k, v in CONDITIONS.items()]
    lines += ["", "v0.1 baseline (frozen, `results/v0.1_baseline.json`, different plate/controller): plate_fixed 100 % "
              "full raster 10/10; plate_free 41.7 % 0/10 (all arm collisions); plate_randomized 79.4 % 5/10."]
    Path(path).write_text("\n".join(lines) + "\n")


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results["conditions"])
    ag = [results["conditions"][n]["aggregate"] for n in names]
    panels = [("Coverage (%)", "coverage", 100, 90), ("Max plate displacement (mm)", "max_disp_pos_mm", 1, 20),
              ("Max plate yaw (deg)", "max_disp_yaw_deg", 1, np.degrees(0.2))]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    colors = ["#7f8c8d", "#c0392b", "#27ae60", "#2980b9"]
    for ax, (title, k, f, thr) in zip(axs, panels):
        ax.bar(names, [a[k]["mean"] * f for a in ag], yerr=[a[k]["std"] * f for a in ag], color=colors, capsize=4)
        ax.axhline(thr, ls="--", c="k", lw=1)
        ax.set_title(title)
        if k != "coverage":
            ax.set_yscale("log")
    axs[3].bar(names, [100 * a["success_rate"] for a in ag], color=colors)
    axs[3].set_ylim(0, 105)
    axs[3].set_title("Success rate (%)")
    fig.suptitle(f"HERA v0.2 scripted controller, {results['meta']['seeds']} seeds per condition "
                 "(dashed = evaluation threshold)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--out", default=str(ROOT / "results"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"meta": {"env_id": hera.ENV_ID, "version": hera.__version__, "seeds": a.seeds,
                        "controller": "BimanualScriptedController (hera/controllers/stabilizer.py)",
                        "success_definition": "coverage>=0.9 & max plate deviation<1 (20 mm / 0.2 rad) & "
                                              "no safety violation & valid final state (both arms)"},
               "conditions": {}}
    for name in a.conditions.split(","):
        cfg_path, desc = CONDITIONS[name]
        eps = []
        for seed in range(a.seeds):
            e = run_episode(cfg_path, seed)
            eps.append(e)
            print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()}),
                  flush=True)
        results["conditions"][name] = {"config": cfg_path, "description": desc, "aggregate": aggregate(eps),
                                       "episodes": eps}
    (out / "v0.2_conditions.json").write_text(json.dumps(results, indent=1))
    write_md(results, out / "v0.2_conditions.md")
    plot(results, out / "v0.2_conditions.png")
    print((out / "v0.2_conditions.md").read_text())


if __name__ == "__main__":
    main()
