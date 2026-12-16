"""Generates notebooks/hera_ppo_mjx.ipynb: HERA v0.3 PPO curriculum on a free Kaggle GPU.

  python scripts/make_kaggle_notebook.py --commit <sha>          # pin the repo commit the notebook clones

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    p.add_argument("--minutes", default="30,65,45")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--out", default=str(ROOT / "notebooks" / "hera_ppo_mjx.ipynb"))
    a = p.parse_args()
    nb = build(a.commit, a.minutes, a.num_envs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
