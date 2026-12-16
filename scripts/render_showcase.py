"""Showcase render of the v0.2 scripted controller (kitchen set, soft shadows, 1280x720, 30 fps).

The episode is simulated deterministically from reset, so frames can be rendered in chunks (software GL is slow:
~1.8 s/frame at 1280x720 with shadows) and assembled afterwards:

  source scripts/egl_env.sh
  python scripts/render_showcase.py frames --start 0 --end 60 --dir /tmp/hera_frames      # repeat per chunk
  python scripts/render_showcase.py assemble --dir /tmp/hera_frames --out media/hera_showcase_C.mp4
  python scripts/render_showcase.py still --step 212 --camera hera_hero --out media/hera_hero.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hera  # noqa: E402
from hera.controllers.stabilizer import BimanualScriptedController  # noqa: E402

FPS = 30


def make(args, camera):
    env = gym.make(hera.ENV_ID, config=str(ROOT / f"configs/condition_{args.condition}.json"),
                   visual_style="showcase", render_mode="rgb_array", render_camera=camera)
    env.reset(seed=args.seed)
    return env, BimanualScriptedController(env)


def frame_steps(n_steps, dt):
    """Env step index after which each 30 fps frame is taken."""
    t_end = n_steps * dt
    return [int(round(k / FPS / dt)) for k in range(int(t_end * FPS) + 1)]


def episode_length(args):
    env = gym.make(hera.ENV_ID, config=str(ROOT / f"configs/condition_{args.condition}.json"))
    env.reset(seed=args.seed)
    ctl = BimanualScriptedController(env)
    for t in range(env.unwrapped.cfg.max_episode_steps):
        _, _, term, trunc, info = env.step(ctl.act())
        if term or trunc or ctl.finished:
            break
    return t + 1, env.unwrapped.cfg.control_dt, info


def cmd_frames(args):
    import imageio.v2 as imageio
    n, dt, _ = episode_length(args)
    steps = frame_steps(n, dt)
    end = min(args.end, len(steps))
    out = Path(args.dir); out.mkdir(parents=True, exist_ok=True)
    env, ctl = make(args, args.camera)
    t = 0
    for k in range(end):
        while t < steps[k]:
            env.step(ctl.act()); t += 1
        if k >= args.start and not (out / f"f{k:05d}.png").exists():
            imageio.imwrite(out / f"f{k:05d}.png", env.render())
    print(f"frames {args.start}..{end - 1} of {len(steps)} written to {out}")


def cmd_assemble(args):
    import imageio.v2 as imageio
    files = sorted(Path(args.dir).glob("f*.png"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=None,
                           ffmpeg_params=["-crf", str(args.crf), "-preset", "slow", "-pix_fmt", "yuv420p"])
    for f in files:
        w.append_data(imageio.imread(f))
    for _ in range(FPS):                      # hold the final frame for a second
        w.append_data(imageio.imread(files[-1]))
    w.close()
    print(f"wrote {args.out} ({len(files)} frames, {Path(args.out).stat().st_size / 1e6:.1f} MB)")


def cmd_still(args):
    import imageio.v2 as imageio
    env, ctl = make(args, args.camera)
    for _ in range(args.step):
        env.step(ctl.act())
    u = env.unwrapped
    u._c_disp = u.c.copy()                     # show the true cleanliness, no easing lag
    u._update_grime_display()
    imageio.imwrite(args.out, env.render())
    print(f"wrote {args.out} at step {args.step}, coverage {u.coverage:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["frames", "assemble", "still"])
    p.add_argument("--condition", default="C")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--camera", default="hera_cinematic")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10 ** 6)
    p.add_argument("--dir", default="/tmp/hera_frames")
    p.add_argument("--out", default=str(ROOT / "media/hera_showcase_C.mp4"))
    p.add_argument("--crf", type=int, default=24)
    p.add_argument("--step", type=int, default=212)
    a = p.parse_args()
    {"frames": cmd_frames, "assemble": cmd_assemble, "still": cmd_still}[a.mode](a)
