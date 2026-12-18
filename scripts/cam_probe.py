"""v0.4.2 probe: per-step cost of the overhead depth obs (mj_multiRay) vs software-GL rendering, plus sample frames.

  python scripts/cam_probe.py OUT_DIR [steps]      (GL rows need: source scripts/egl_env.sh)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402

import hera  # noqa: E402,F401
from hera.controllers.stabilizer import BimanualScriptedController  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
env = gym.make(hera.ENV_ID, config=str(ROOT / "configs/condition_C_randomized.json"), overhead_depth=True,
               overhead_depth_size=64, overhead_depth_every=1)
u = env.unwrapped
obs, info = env.reset(seed=3)
ctl = BimanualScriptedController(env)
res = {"steps": steps}
tsim = 0.0; tray = {32: 0.0, 48: 0.0, 64: 0.0, 84: 0.0}  # groups 0+3
frames = []
for t in range(steps):
    a = ctl.act()
    u.cfg.overhead_depth = False
    t0 = time.perf_counter(); obs, r, term, trunc, info = u.step(a); tsim += time.perf_counter() - t0
    u.cfg.overhead_depth = True
    for S in tray:  # noqa
        u.cfg.overhead_depth_size = S
        u._depth_rays = u.__dict__.setdefault("_rays_cache", {}).get(S)
        if u._depth_rays is None:
            u._depth_rays = u._overhead_depth_rays(); u._rays_cache[S] = u._depth_rays
        t0 = time.perf_counter(); img = u.overhead_depth_image(); tray[S] += time.perf_counter() - t0
        if S == 64 and t % 40 == 0:  # frames
            frames.append(img[..., 0])
res["sim_ms_per_step"] = 1000 * tsim / steps
res.update({f"ray_depth_{S}_ms": 1000 * v / steps for S, v in tray.items()})
# software GL, for comparison (a few frames only)
try:
    for S, label in ((64, "gl_rgb_64_all_groups_ms"),):
        R = mujoco.Renderer(u.model, S, S)
        t0 = time.perf_counter()
        for _ in range(5):
            R.update_scene(u.data, "hera_top"); R.render()
        res[label] = 1000 * (time.perf_counter() - t0) / 5
except Exception as e:  # noqa: BLE001
    res["gl_error"] = repr(e)
print(json.dumps(res, indent=1))
import imageio.v2 as iio  # noqa: E402
iio.imwrite(out / "overhead_depth_C_rand_seed3.png",
            np.concatenate([np.kron(f, np.ones((4, 4), np.uint8)) for f in frames], 1))
json.dump(res, open(out / "render_cost.json", "w"), indent=1)
