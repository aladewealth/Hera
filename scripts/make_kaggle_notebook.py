"""Generates the Kaggle GPU notebooks (pinned repo commit).

  python scripts/make_kaggle_notebook.py --version v04 --commit <sha>   # notebooks/hera_v04_bc_ppo.ipynb (v0.4)
  python scripts/make_kaggle_notebook.py --version v042 --commit <sha> --total-hours 1.75   # v0.4.2 PPO from bc_pose
  python scripts/make_kaggle_notebook.py --version v03 --commit <sha>   # notebooks/hera_ppo_mjx.ipynb (v0.3)

v0.4 notebook: teacher demos -> BC (+DAgger) -> eval -> PPO fine-tune (C then C_rand) -> final eval (deterministic
and stochastic, brax's own Evaluator) -> mp4, via scripts/train_bc_ppo.py, guarded to ~3.2 h of compute on a T4.
It keeps the v0.3 fixes: remove Kaggle's preinstalled jax-cuda13 plugins before installing jax[cuda12], and fail
loudly (raise) if a GPU session ends up on CPU.

v0.3 notebook (below):
The notebook: prints the GPU, pip-installs pinned versions (jax[cuda12], mujoco, mujoco-mjx, brax, flax), clones
https://github.com/aladewealth/Hera at the pinned commit, runs the A -> C -> C+randomized curriculum
(scripts/train_mjx.py) as a subprocess with live logs, and saves everything under /kaggle/working/hera_v03.
If the GPU JAX install or the GPU run fails, it prints the error and runs a short CPU smoke so the commit still
produces logs. Kaggle settings: Accelerator = GPU T4 x2 (or P100), Internet = On.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {"jax": "0.12.1", "mujoco": "4.1.0", "mujoco-mjx": "4.1.0", "brax": "0.14.2", "flax": "0.12.12"}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def build(commit: str, minutes: str, num_envs: int):
    cells = [
        md(f"""
# HERA v0.3 — PPO (state-only actor, asymmetric critic) on MJX

Research question: **can a compact policy learn grip-and-wipe without the scripted sequence?**

Curriculum (each phase warm-starts from the previous one): **A** pinned plate → **C** free plate, the left arm must
learn to grip → **C + randomized** plate pose / mass / friction / dirt. Brax PPO, actor sees only proprioception +
contact (70 numbers); the critic also sees privileged plate pose, cleanliness `c_i` etc. Evaluation uses the
unchanged v0.2 success metric (coverage ≥ 90 %, plate stable all episode, no safety violation, valid final state),
10 seeds per condition, deterministic policy.

**Settings:** Accelerator = *GPU T4 x2* (or P100), Internet = *On*. Then *Save Version → Save & Run All (Commit)*.
Outputs land in `/kaggle/working/hera_v03` (metrics.csv, checkpoints, final_eval.md/json, logs, optional mp4).

Repo: https://github.com/aladewealth/Hera, pinned commit `{commit}`.
"""),
        code(f"""
# ---- run configuration ----
REPO = "https://github.com/aladewealth/Hera"
COMMIT = "{commit}"
MINUTES = "{minutes}"          # wall-clock budget per phase: A, C, C_rand (Kaggle sessions cap at 12 h)
NUM_ENVS = {num_envs}
OUT = "/kaggle/working/hera_v03"
PINS = {json.dumps(PINS)}
import os, subprocess, sys, time, shutil
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def sh(cmd, check=False, quiet=False):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if not quiet or p.returncode:
        print(p.stdout[-4000:], p.stderr[-4000:], flush=True)
    if check and p.returncode:
        raise RuntimeError(f"command failed ({{p.returncode}}): {{cmd}}")
    return p
"""),
        code("""
# ---- which GPU did Kaggle give us? ----
gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader")
GPU_NAME = gpu.stdout.strip() if gpu.returncode == 0 else ""
print("GPU:", GPU_NAME or "none (CPU session)")
sh("nvidia-smi", quiet=False) if GPU_NAME else None
print(sys.version)
"""),
        code("""
# ---- pinned installs: GPU JAX first, CPU fallback if it can't see a GPU ----
FALLBACK_CPU = False
base = f"mujoco=={PINS['mujoco']} mujoco-mjx=={PINS['mujoco-mjx']} brax=={PINS['brax']} flax=={PINS['flax']} " \\
       "gymnasium>=1.1 imageio imageio-ffmpeg h5py matplotlib"
if GPU_NAME:
    # Kaggle preinstalls jax-cuda13 plugins (0.11.x) that clash with jaxlib 0.12.x (PJRT ALREADY_EXISTS) -> remove all first
    sh("pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt jax-cuda12-plugin jax-cuda12-pjrt jax jaxlib", quiet=True)
    r = sh(f'pip install -q "jax[cuda12]=={PINS["jax"]}" {base}', quiet=True)
    sh("pip list 2>/dev/null | grep -i -E '^jax'")
    probe = sh('python -c "import jax; d=jax.devices(); print(jax.__version__, d); '
               'assert jax.default_backend()==\\'gpu\\', jax.default_backend()"')
    if r.returncode or probe.returncode:
        print("!! GPU JAX install/probe failed -> falling back to a short CPU run (logs only, no learning).")
        FALLBACK_CPU = True
else:
    FALLBACK_CPU = True
if FALLBACK_CPU:
    sh(f'pip install -q "jax[cpu]=={PINS["jax"]}" {base}', quiet=True)
    sh('python -c "import jax; print(jax.__version__, jax.devices())"')
sh("pip list 2>/dev/null | grep -i -E '^(jax|jaxlib|mujoco|mujoco-mjx|brax|flax|optax|orbax)'")
# offscreen rendering for the eval mp4 (best effort; the run skips rendering if EGL is missing)
sh("apt-get -qq install -y libegl1 libgl1 > /dev/null 2>&1 || true", quiet=True)
"""),
        code("""
# ---- clone the repo at the pinned commit ----
if os.path.exists("/kaggle/working/Hera"):
    shutil.rmtree("/kaggle/working/Hera")
sh(f"git clone -q {REPO} /kaggle/working/Hera", check=True)
sh(f"cd /kaggle/working/Hera && git checkout -q {COMMIT} && git log -1 --oneline", check=True)
sh("cd /kaggle/working/Hera && pip install -q -e . --no-deps", check=True)
"""),
        code("""
# ---- train: A -> C -> C+randomized (live log, also saved to OUT/train.log) ----
def run(args, log_name):
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_MEM_FRACTION="0.85")
    cmd = f"cd /kaggle/working/Hera && python -u scripts/train_mjx.py {args}"
    print("$", cmd, flush=True)
    with open(f"{OUT}/{log_name}", "w") as log:
        p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "Failed to import warp" in line:
                continue
            print(line, end="", flush=True); log.write(line); log.flush()
        return p.wait()

if not FALLBACK_CPU:
    rc = run(f"--out {OUT} --minutes {MINUTES} --num-envs {NUM_ENVS}", "train.log")
    if rc != 0:
        print(f"!! GPU training exited with code {rc}; see the traceback above. Running a CPU smoke for logs.")
        FALLBACK_CPU = True
if FALLBACK_CPU:
    rc = run(f"--smoke --out {OUT}/cpu_smoke", "cpu_smoke.log")
    print("CPU smoke exit code", rc, "(a smoke run proves the pipeline, it says nothing about learning)")
    if GPU_NAME:
        raise SystemExit("!! GPU session fell back to CPU smoke: no training happened. Marking this version as failed.")
print(f"total wall time {(time.time() - T0) / 3600:.2f} h")
"""),
        code("""
# ---- results ----
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
res_dir = OUT if os.path.exists(f"{OUT}/metrics.csv") else f"{OUT}/cpu_smoke"
if os.path.exists(f"{res_dir}/final_eval.md"):
    print(open(f"{res_dir}/final_eval.md").read())
if os.path.exists(f"{res_dir}/metrics.csv"):
    df = pd.read_csv(f"{res_dir}/metrics.csv")
    print(df.tail(12).to_string())
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.5))
    for ph, g in df.groupby("phase", sort=False):
        for a, k in zip(ax, ["return", "coverage", "success", "safety_term"]):
            a.plot(g["wall_s"] / 60, g[k], marker="o", label=ph); a.set_title(k); a.set_xlabel("minutes")
    ax[0].legend(); plt.tight_layout(); plt.savefig(f"{res_dir}/curves.png", dpi=110)
    print("saved", f"{res_dir}/curves.png")
sh(f"cd /kaggle/working && tar czf hera_v03_outputs.tgz --exclude='*/orbax/*' $(basename {OUT})", quiet=True)
sh(f"ls -la {res_dir} /kaggle/working")
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                    "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


def build_v04(commit: str, phases: str, num_envs: int, total_hours: float):
    cells = [
        md(f"""
# HERA v0.4 — experiment C: scripted teacher → BC (+DAgger) → PPO fine-tune, on MJX

v0.3 (PPO from scratch, A → C → C_rand) learned to reach and wipe but never to grip: **0/10 success** in every
condition. v0.4 starts the state-only actor (proprioception + contact, 70 numbers) from the v0.2 scripted controller
(a privileged teacher that reads the true plate pose):

1. **demos**: the teacher, ported to JAX, runs batched in the MJX env for A, C, C_rand;
2. **BC** on C + C_rand demos (one student for the free-plate conditions), then **DAgger**: roll the student out,
   relabel with the teacher, aggregate, retrain (the student never sees the plate pose);
3. **PPO fine-tune** from the BC actor: privileged critic warm-up first (actor frozen), then PPO with a decaying
   KL(π ‖ π_BC) regularizer; C, then C_rand;
4. **final eval** with brax's own Evaluator (the v0.3 eval-mismatch fix), every policy × condition, deterministic and
   stochastic, unchanged v0.2 success metric; mp4 of the final policy.

**Settings:** Accelerator = *GPU T4 x2* (or P100), Internet = *On*. Then *Save Version → Save & Run All (Commit)*.
Outputs: `/kaggle/working/hera_v04` (final_eval.md/json, evals.json, demo_summary.json, dagger.json,
bc_history.csv, ft_metrics.csv, stages.json, params_*.pkl, mp4, logs). Compute guard: {total_hours} h.

Repo: https://github.com/aladewealth/Hera, pinned commit `{commit}`.
"""),
        code(f"""
# ---- run configuration ----
REPO = "https://github.com/aladewealth/Hera"
COMMIT = "{commit}"
FT_PHASES = "{phases}"          # PPO fine-tune phases cond:minutes (A optional, e.g. ",A:10")
NUM_ENVS = {num_envs}
TOTAL_HOURS = {total_hours}       # global guard inside the run (PPO phases shrink to fit)
OUT = "/kaggle/working/hera_v04"
PINS = {json.dumps(PINS)}
import os, subprocess, sys, time, shutil
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def sh(cmd, check=False, quiet=False):
    print("$", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if not quiet or p.returncode:
        print(p.stdout[-4000:], p.stderr[-4000:], flush=True)
    if check and p.returncode:
        raise RuntimeError(f"command failed ({{p.returncode}}): {{cmd}}")
    return p
"""),
        code("""
# ---- which GPU did Kaggle give us? ----
gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader")
GPU_NAME = gpu.stdout.strip() if gpu.returncode == 0 else ""
print("GPU:", GPU_NAME or "none (CPU session)")
print(sys.version)
"""),
        code("""
# ---- pinned installs: GPU JAX (after removing Kaggle's clashing cuda13 plugins); CPU only without a GPU ----
FALLBACK_CPU = False
base = f"mujoco=={PINS['mujoco']} mujoco-mjx=={PINS['mujoco-mjx']} brax=={PINS['brax']} flax=={PINS['flax']} " \\
       "gymnasium>=1.1 imageio imageio-ffmpeg h5py matplotlib"
if GPU_NAME:
    sh("pip uninstall -y -q jax-cuda13-plugin jax-cuda13-pjrt jax-cuda12-plugin jax-cuda12-pjrt jax jaxlib", quiet=True)
    r = sh(f'pip install -q "jax[cuda12]=={PINS["jax"]}" {base}', quiet=True)
    sh("pip list 2>/dev/null | grep -i -E '^jax'")
    probe = sh('python -c "import jax; d=jax.devices(); print(jax.__version__, d); '
               'assert jax.default_backend()==\\'gpu\\', jax.default_backend()"')
    if r.returncode or probe.returncode:
        print("!! GPU JAX install/probe failed.")
        FALLBACK_CPU = True
else:
    FALLBACK_CPU = True
if FALLBACK_CPU:
    sh(f'pip install -q "jax[cpu]=={PINS["jax"]}" {base}', quiet=True)
sh("pip list 2>/dev/null | grep -i -E '^(jax|jaxlib|mujoco|mujoco-mjx|brax|flax|optax)'")
sh("apt-get -qq install -y libegl1 libgl1 > /dev/null 2>&1 || true", quiet=True)
"""),
        code("""
# ---- clone the repo at the pinned commit ----
if os.path.exists("/kaggle/working/Hera"):
    shutil.rmtree("/kaggle/working/Hera")
sh(f"git clone -q {REPO} /kaggle/working/Hera", check=True)
sh(f"cd /kaggle/working/Hera && git checkout -q {COMMIT} && git log -1 --oneline", check=True)
sh("cd /kaggle/working/Hera && pip install -q -e . --no-deps", check=True)
"""),
        code("""
# ---- run: demos -> BC (+DAgger) -> eval -> PPO fine-tune -> final eval -> mp4 (live log, OUT/train.log) ----
def run(args, log_name):
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_MEM_FRACTION="0.85")
    cmd = f"cd /kaggle/working/Hera && python -u scripts/train_bc_ppo.py {args}"
    print("$", cmd, flush=True)
    with open(f"{OUT}/{log_name}", "w") as log:
        p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if "Failed to import warp" in line:
                continue
            print(line, end="", flush=True); log.write(line); log.flush()
        return p.wait()

if FALLBACK_CPU:
    rc = run(f"--smoke --out {OUT}/cpu_smoke", "cpu_smoke.log")
    print("CPU smoke exit code", rc, "(proves the pipeline only; no learning)")
    if GPU_NAME:
        raise SystemExit("!! GPU session fell back to CPU: no training happened. Marking this version as failed.")
else:
    rc = run(f"--out {OUT} --ft-phases {FT_PHASES} --num-envs {NUM_ENVS} --total-hours {TOTAL_HOURS}", "train.log")
    if rc != 0:
        raise SystemExit(f"!! GPU run exited with code {rc}; see the traceback above (partial outputs are in {OUT}).")
print(f"total wall time {(time.time() - T0) / 3600:.2f} h")
"""),
        code("""
# ---- results: compact table + curves ----
import json as _json, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
res_dir = OUT if os.path.exists(f"{OUT}/final_eval.json") else f"{OUT}/cpu_smoke"
if os.path.exists(f"{res_dir}/evals.json"):
    ev = _json.load(open(f"{res_dir}/evals.json"))
    rows = []
    for label, conds in ev.items():
        for c, r in conds.items():
            d, s = r["deterministic"]["aggregate"], r["stochastic"]["aggregate"]
            rows.append(dict(policy=label, cond=c, det_success=f"{d['success']}/{d['n']}",
                             det_cov=round(100 * d["coverage_mean"], 1), det_safety=d["safety_terminations"],
                             sto_success=f"{s['success']}/{s['n']}", sto_cov=round(100 * s["coverage_mean"], 1),
                             sto_safety=s["safety_terminations"], grasp=round(d["grasp_frac_mean"], 2)))
    print(pd.DataFrame(rows).to_string(index=False))
for f in ("demo_summary.json", "stages.json"):
    if os.path.exists(f"{res_dir}/{f}"):
        print(f, open(f"{res_dir}/{f}").read())
if os.path.exists(f"{res_dir}/ft_metrics.csv"):
    df = pd.read_csv(f"{res_dir}/ft_metrics.csv")
    keys = ["train/coverage_final", "train/success_final", "train/safety_term", "kl_bc", "eval/coverage",
            "eval/success"]
    fig, ax = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.3))
    for ph, g in df.groupby("phase", sort=False):
        for a, k in zip(ax, keys):
            if k in g:
                gg = g[["env_steps", k]].dropna()
                a.plot(gg["env_steps"], gg[k], marker=".", label=ph); a.set_title(k, fontsize=9)
    ax[0].legend(); plt.tight_layout(); plt.savefig(f"{res_dir}/ft_curves.png", dpi=110)
if os.path.exists(f"{res_dir}/bc_history.csv"):
    print(pd.read_csv(f"{res_dir}/bc_history.csv").groupby("stage").tail(1).to_string(index=False))
sh(f"cd /kaggle/working && tar czf hera_v04_outputs.tgz $(basename {OUT})", quiet=True)
sh(f"ls -la {res_dir}")
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                                    "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


def build_v042(commit: str, num_envs: int, total_hours: float, ppo_minutes: float):
    """v0.4.2: constrained PPO fine-tune from bc_pose (plate-pose actor obs) on MJX, C + C_rand mixed
    (scripts/train_ppo_pose.py). Same install / clone / GPU-fallback cells as v0.4."""
    import copy
    nb = copy.deepcopy(build_v04(commit, "", num_envs, total_hours))
    cells = nb["cells"]
    cells[0] = md(f"""
# HERA v0.4.2 — constrained PPO from bc_pose (noisy plate-pose obs), on MJX

`bc_pose` (BC, actor = proprio + contact with prev-action zeroed + noisy plate pose, 75 numbers) is the best CPU
policy so far (det A 20/20, C 13/20, C_rand 10/20); every remaining failure is plate drift during the hold.
This run fine-tunes it with PPO on a C / C_rand mix: actor initialised from bc_pose with its frozen normalizer,
policy std clamped to [0.1, 0.2], KL(π ‖ π_bc_pose) with a floor (never 0), large arm-collision penalty (+ safety
termination), critic warm-up with the actor frozen, and a plate-stillness reward during the hold.
Eval: brax's Evaluator, A / C / C_rand, det + sto, bc_pose (MJX baseline) vs PPO final / best checkpoint.
**MJX numbers only — every policy is re-checked in the CPU env before any claim.**

**Settings:** Accelerator = *GPU T4 x2*, Internet = *On*. Then *Save Version → Save & Run All (Commit)*.
Outputs: `/kaggle/working/hera_v042_ppo` (final_eval.md/json, evals.json, ft_metrics.csv, checkpoints.json,
params_*.pkl, logs). Compute guard: {total_hours} h.

Repo: https://github.com/aladewealth/Hera, pinned commit `{commit}`.
""")
    src = "".join(cells[1]["source"])
    src = src.replace('FT_PHASES = ""          # PPO fine-tune phases cond:minutes (A optional, e.g. ",A:10")\n',
                      f'PPO_MINUTES = {ppo_minutes}\n')
    src = src.replace("TOTAL_HOURS = ", "TOTAL_HOURS = ").replace('/kaggle/working/hera_v04"', '/kaggle/working/hera_v042_ppo"')
    cells[1] = code(src)
    run = "".join(cells[5]["source"])
    run = run.replace("scripts/train_bc_ppo.py", "scripts/train_ppo_pose.py")
    run = run.replace('--ft-phases {FT_PHASES} --num-envs {NUM_ENVS} --total-hours {TOTAL_HOURS}',
                      '--num-envs {NUM_ENVS} --total-hours {TOTAL_HOURS} --ppo-minutes {PPO_MINUTES}')
    run = run.replace("demos -> BC (+DAgger) -> eval -> PPO fine-tune -> final eval -> mp4",
                      "bc_pose MJX eval -> constrained PPO (C + C_rand) -> eval final + best")
    cells[5] = code(run)
    res = "".join(cells[6]["source"])
    res = res.replace('    df = pd.read_csv(f"{res_dir}/ft_metrics.csv")\n',
                      '    df = pd.read_csv(f"{res_dir}/ft_metrics.csv")\n    df["phase"] = "C+C_rand"\n')
    res = res.replace("hera_v04_outputs.tgz", "hera_v042_outputs.tgz")
    res = res.replace('for f in ("demo_summary.json", "stages.json"):', 'for f in ("checkpoints.json", "stages.json"):')
    cells[6] = code(res)
    assert "train_ppo_pose.py" in "".join(cells[5]["source"]) and "PPO_MINUTES" in "".join(cells[1]["source"])
    return nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    p.add_argument("--version", default="v04", choices=["v03", "v04", "v042"])
    p.add_argument("--ppo-minutes", type=float, default=75.0, help="v042: PPO wall-clock budget")
    p.add_argument("--minutes", default="30,65,45", help="v03: budget per curriculum phase")
    p.add_argument("--ft-phases", default="C:60,C_rand:45", help="v04: PPO fine-tune phases")
    p.add_argument("--total-hours", type=float, default=3.2, help="v04: compute guard inside the run")
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.version == "v042":
        nb = build_v042(a.commit, a.num_envs or 1024, a.total_hours, a.ppo_minutes)
        a.out = a.out or str(ROOT / "notebooks" / "hera_v042_ppo_pose.ipynb")
    elif a.version == "v04":
        nb = build_v04(a.commit, a.ft_phases, a.num_envs or 1024, a.total_hours)
        a.out = a.out or str(ROOT / "notebooks" / "hera_v04_bc_ppo.ipynb")
    else:
        nb = build(a.commit, a.minutes, a.num_envs or 2048)
        a.out = a.out or str(ROOT / "notebooks" / "hera_ppo_mjx.ipynb")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
