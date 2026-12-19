"""v0.4.3 probe: CPU contact parameters during the scripted teacher (sponge-plate, plate-table, pads)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gymnasium as gym
import mujoco
import numpy as np
import hera
from hera.controllers.stabilizer import BimanualScriptedController

env = gym.make(hera.ENV_ID, config="configs/condition_C.json")
u = env.unwrapped
env.reset(seed=0)
m, d = u.model, u.data
print("opt cone", m.opt.cone, "iters", m.opt.iterations, "ls", m.opt.ls_iterations, "dt", m.opt.timestep,
      "solver", m.opt.solver, "noslip", m.opt.noslip_iterations, "impratio", m.opt.impratio,
      "enableflags", m.opt.enableflags, "disableflags", m.opt.disableflags, "substeps", u.n_substeps)
ctl = BimanualScriptedController(env)
seen = set()
for t in range(300):
    env.step(ctl.act())
    for i in range(d.ncon):
        c = d.contact[i]
        n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        key = tuple(sorted((n1, n2)))
        if "sponge" in n1 + n2 or "plate_disk" in n1 + n2:
            if key not in seen or t % 50 == 0:
                seen.add(key)
                f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f)
                print(t, key, "dim", c.dim, "solref", np.round(c.solref, 4), "solimp", np.round(c.solimp, 4),
                      "fric", np.round(c.friction, 4), "dist", round(c.dist * 1000, 3), "mm f", np.round(f[:3], 2),
                      "incm", c.includemargin)
    if t % 25 == 0:
        sp = [i for i in range(d.ncon) if u._sponge_plate(d.contact[i].geom1, d.contact[i].geom2)]
        print("t", t, "n sponge-plate", len(sp), "fn", round(u._contact_sum(u._sponge_plate)[0], 2), "cov",
              round(u.coverage, 3))
