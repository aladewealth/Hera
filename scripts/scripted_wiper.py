"""Run the scripted expert on HERA-DualArm-PlateClean-v0, report coverage, optionally save video and HDF5 demos.

Examples
  python scripts/scripted_wiper.py --episodes 3                                  # coverage only (no GL needed)
  source scripts/egl_env.sh && python scripts/scripted_wiper.py --video media/wiper_plate_fixed.mp4
  source scripts/egl_env.sh && python scripts/scripted_wiper.py --episodes 5 --hdf5 data/demos_plate_fixed.h5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hera  # noqa: E402  (registers the env)
from hera.controllers.scripted import ScriptedWiper  # noqa: E402


class HDF5DemoWriter:
    """One group per episode with the fields from the HERA spec:
    episode_id, timestamp, proprioception, vision, contact, action, next_observation (next_*), termination,
    task_success. Also stores reward, truncation and the privileged critic state."""

    def __init__(self, path, env_kwargs):
        import h5py
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = h5py.File(path, "w")
        self.f.attrs["env_id"] = hera.ENV_ID
        self.f.attrs["env_kwargs"] = json.dumps(env_kwargs)
        self.f.attrs["created_unix"] = time.time()

    def write_episode(self, episode_id, seed, steps):
        g = self.f.create_group(f"episode_{episode_id:05d}")
        g.attrs["episode_id"], g.attrs["seed"] = episode_id, seed
        g.attrs["task_success"] = bool(steps[-1]["task_success"])
        g.attrs["final_coverage"] = float(steps[-1]["coverage"])
        for key in steps[0]:
            arr = np.asarray([s[key] for s in steps])
            kw = dict(compression="gzip", compression_opts=4) if arr.ndim >= 3 else {}
            g.create_dataset(key, data=arr, **kw)

    def close(self):
        self.f.close()


def run(args):
    record_obs = args.hdf5 is not None
    env_kwargs = dict(curriculum=args.curriculum, terminate_on_success=not args.full_raster,
                      observation_mode="multimodal" if record_obs else "state")
    env = gym.make(hera.ENV_ID, render_mode="rgb_array" if args.video else None, **env_kwargs)
    writer = HDF5DemoWriter(args.hdf5, env_kwargs) if record_obs else None
    frames, results = [], []
    for ep in range(args.episodes):
        seed = args.seed + ep
        obs, info = env.reset(seed=seed)
        expert = ScriptedWiper(env, track_plate=args.curriculum != "plate_fixed")
        steps, t0 = [], time.time()
        for t in range(env.unwrapped.cfg.max_episode_steps):
            action = expert.act()
            nobs, rew, term, trunc, info = env.step(action)
            if writer:
                steps.append(dict(timestamp=float(env.unwrapped.data.time), proprioception=obs["proprioception"],
                                  vision=obs["vision"], contact=obs["contact"], action=action,
                                  next_proprioception=nobs["proprioception"], next_vision=nobs["vision"],
                                  next_contact=nobs["contact"], reward=rew, termination=term, truncation=trunc,
                                  task_success=info["is_success"], coverage=info["coverage"],
                                  privileged=info["privileged"]))
            if args.video and ep == 0 and t % args.frame_skip == 0:
                frames.append(env.render())
            obs = nobs
            if term or trunc or (args.full_raster and expert.done):
                break
        res = dict(episode=ep, seed=seed, steps=t + 1, coverage=round(info["coverage"], 4),
                   success=info["is_success"], safety_violation=info["safety_violation"],
                   plate_deviation=round(info["plate_deviation"], 3), wall_s=round(time.time() - t0, 2))
        results.append(res)
        print(json.dumps(res))
        if writer:
            writer.write_episode(ep, seed, steps)
    if writer:
        writer.close()
        print(f"wrote demos -> {args.hdf5}")
    if args.video and frames:
        save_media(frames, args.video, fps=env.metadata["render_fps"] // args.frame_skip)
    cov = np.array([r["coverage"] for r in results])
    print(json.dumps(dict(curriculum=args.curriculum, episodes=len(results), mean_coverage=float(cov.mean()),
                          min_coverage=float(cov.min()), success_rate=float(np.mean([r["success"] for r in results])))))
    env.close()
    return results


def save_media(frames, path, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    try:
        imageio.mimsave(path, frames, fps=fps, macro_block_size=8)
        print(f"wrote video -> {path} ({len(frames)} frames)")
    except Exception as exc:  # no ffmpeg: fall back to a few PNG frames
        print(f"mp4 failed ({exc}); writing PNG frames instead")
    for k in np.linspace(0, len(frames) - 1, 4).astype(int):
        imageio.imwrite(path.with_name(f"{path.stem}_frame{k:03d}.png"), frames[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--curriculum", default="plate_fixed", choices=["plate_fixed", "plate_free", "plate_randomized"])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--full-raster", action="store_true",
                   help="don't stop at 90%% coverage; finish the whole raster and report final coverage")
    p.add_argument("--video", default=None, help="mp4 path for episode 0 (needs offscreen GL)")
    p.add_argument("--frame-skip", type=int, default=2)
    p.add_argument("--hdf5", default=None, help="write demos (multimodal obs incl. 96x96 RGB) to this HDF5 file")
    run(p.parse_args())
