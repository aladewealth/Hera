"""Basic-style (cheap, training look) video of one v0.2 condition with the scripted controller.

  source scripts/egl_env.sh && python scripts/render_condition.py --condition C --out media/wiper_condition_C.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hera  # noqa: E402
from hera.controllers.stabilizer import BimanualScriptedController  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--condition", default="C")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--frame-skip", type=int, default=2)
p.add_argument("--out", default=str(ROOT / "media/wiper_condition_C.mp4"))
a = p.parse_args()
env = gym.make(hera.ENV_ID, config=str(ROOT / f"configs/condition_{a.condition}.json"), render_mode="rgb_array")
env.reset(seed=a.seed)
ctl = BimanualScriptedController(env)
frames = [env.render()]
for t in range(env.unwrapped.cfg.max_episode_steps):
    _, _, term, trunc, info = env.step(ctl.act())
    if t % a.frame_skip == 0:
        frames.append(env.render())
    if term or trunc or ctl.finished:
        break
import imageio.v2 as imageio  # noqa: E402
imageio.mimsave(a.out, frames, fps=env.metadata["render_fps"] // a.frame_skip, macro_block_size=8)
print(f"wrote {a.out}: {len(frames)} frames, steps={t + 1}, coverage={info['coverage']:.3f}, "
      f"success={info['is_success']}, violation={info['safety_violation']!r}")
