# MJX port design note (written for v0.2; implemented in v0.3 — see `hera/mjx/` and the README's v0.3 section)

The CPU env (`hera/envs/plate_clean_env.py`) runs ~700–2,900 env-steps/s per core in state mode on this ARM box.
That is fine for debugging and a few million PPO steps, too slow for the sweeps HERA's research question needs
(several policy variants × seeds × curricula). The fix is batched simulation on one GPU with MJX (JAX), via
MuJoCo Playground's environment and training conventions.

## What a port needs

1. **Model.** Menagerie ships MJX patches for ALOHA (`mjx_aloha.patch`, `mjx_scene.patch`,
   `mjx_filtered_cartesian_actuators.patch`; dropped from our vendored copy, fetch them again). Typical MJX changes:
   primitive collision geoms instead of meshes, `condim=3`, fewer contacts (`<option>` with `cone="pyramidal"`,
   smaller `iterations`), explicit contact pairs. Our plate/sponge are already primitives (cylinder, box).
2. **Env as pure functions.** `reset(rng) -> State`, `step(State, action) -> State` in JAX; no Python loops over
   `data.contact`. Replace:
   - contact-force loops → masked reductions over `data.contact` / `data.efc_force` arrays (or a touch/force
     sensor on the sponge and on the left fingers, which MJX supports and is simpler);
   - cleanliness update → vectorised footprint test (already vector math in numpy; port 1:1 to `jnp`);
   - cell recolouring → only for rendering; keep `c_i` in the state and colour at render time.
3. **Controller.** Differential IK in JAX: `mjx.forward` + Jacobian from `jax.jacfwd` of site position, or keep
   Menagerie's `filtered_cartesian_actuators` variant. Keep the same normalised 14-dim action and step bounds so
   policies and configs transfer.
4. **Safety.** Same rules as `hera/safety/monitor.py`, expressed as boolean reductions that set `done`.
5. **Training.** Brax PPO (as in Playground) with an asymmetric critic: Playground's locomotion envs use dict
   observations with `state` (actor) and `privileged_state` (critic) keys (verify against the current release) — map `proprioception+contact` and `privileged` onto
   them. 1–4k parallel envs is the usual range on a single GPU.
6. **Parity test before trusting results.** Run the scripted wiper in both backends with the same seed and check
   coverage curves and safety outcomes match within tolerance (MJX contact differs from CPU MuJoCo).

## Vision on GPU
Batched rendering is the bottleneck for the vision/multimodal variants. Options: Madrona-MJX batch renderer (used
by Playground for pixels), or render at 64×64 from a fixed camera. On this machine's software GL one 96×96 frame
costs ~0.3 s, which is why the vision variants are untrained here.
