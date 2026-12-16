"""HERA v0.3: Brax PPO curriculum (A -> C -> C+randomized) on MJX.

GPU (Kaggle T4/P100, or any CUDA box):
  python scripts/train_mjx.py --out /kaggle/working/hera_v03
  python scripts/train_mjx.py --out runs/x --minutes 30,65,45 --num-envs 2048
CPU smoke test (proves the code path end to end incl. checkpoint + eval + render; says nothing about learning):
  python scripts/train_mjx.py --smoke --out /tmp/hera_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hera.mjx.train import PhaseSpec, TrainConfig, train_curriculum  # noqa: E402


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/hera_v03")
    p.add_argument("--smoke", action="store_true", help="tiny CPU run: 8 envs, a few hundred steps per phase")
    p.add_argument("--phases", default="A,C,C_rand")
    p.add_argument("--minutes", default="30,65,45", help="wall-clock budget per phase")
    p.add_argument("--max-steps", default="60e6,120e6,80e6", help="env-step cap per phase")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--episode-length", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy-cost", type=float, default=5e-3)
    p.add_argument("--max-devices", type=int, default=1, help="GPUs to use (multi-GPU pmap path untested)")
    p.add_argument("--init-params", default=None, help="warm-start the first phase from a params_*.pkl")
    p.add_argument("--skip-final-eval", action="store_true")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--render-style", default="showcase", choices=["showcase", "basic"])
    a = p.parse_args(argv)
    names = a.phases.split(",")
    mins = [float(x) for x in a.minutes.split(",")]
    caps = [int(float(x)) for x in a.max_steps.split(",")]
    phases = [PhaseSpec(n, mins[i], caps[i]) for i, n in enumerate(names)]
    tc = TrainConfig(out_dir=a.out, phases=phases, num_envs=a.num_envs, episode_length=a.episode_length,
                     seed=a.seed, learning_rate=a.learning_rate, entropy_cost=a.entropy_cost,
                     render=not a.no_render, render_style=a.render_style,
                     max_devices=a.max_devices, init_params=a.init_params, skip_final_eval=a.skip_final_eval)
    if a.smoke:
        tc.smoke = True
        tc.num_envs, tc.episode_length = 8, 40
        tc.unroll_length, tc.batch_size, tc.num_minibatches, tc.num_updates_per_batch = 5, 8, 4, 1
        tc.num_eval_envs, tc.final_eval_seeds = 4, 2
        tc.policy_hidden, tc.value_hidden = (32, 32), (32, 32)
        tc.phases = [PhaseSpec(n, 0.5, 320) for n in names]
        tc.render_style = "basic"
    print(json.dumps(tc.to_json(), default=str))
    train_curriculum(tc)


if __name__ == "__main__":
    main()
