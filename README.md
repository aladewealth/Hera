# HERA — Household Embodied Reinforcement-learning Arena

`HERA-DualArm-PlateClean-v0`: a bimanual MuJoCo + Gymnasium task. The left arm holds a plate still, the right arm
wipes it with a sponge, and every dirt region on the plate has a cleanliness value `c_i ∈ [0, 1]`.

Research question: **how much manipulation skill can a compact policy learn on a limited training budget?**

> Status: v0.1, first working version. The environment, safety layer, scripted expert, demo writer, tests and a
> PPO trainer all **run**. **No policy has been trained yet**: the PPO run here was a 4k-step CPU smoke test.
> Read "What works / what is untested" before relying on anything.

![scripted wiper](media/wiper_plate_fixed_frame037.png)

## Quick start

```bash
pip install -r requirements.txt            # torch CPU wheel: --index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest -q tests                  # 15 pass + 1 vision test that skips without offscreen GL
python scripts/scripted_wiper.py --episodes 3 --full-raster        # expert coverage, state mode, no GL needed
python scripts/train_ppo.py --total-timesteps 4096 --num-envs 2    # PPO smoke test
# Rendering (video / vision obs) needs offscreen GL: MUJOCO_GL=egl (GPU or libegl1) or osmesa.
# On a box without root or system GL: `source scripts/egl_env.sh` (user-space Mesa from conda-forge).
python scripts/scripted_wiper.py --episodes 1 --full-raster --video media/wiper_plate_fixed.mp4
python scripts/scripted_wiper.py --episodes 5 --hdf5 data/demos_plate_fixed.h5
```

```python
import gymnasium as gym, hera
env = gym.make(hera.ENV_ID, curriculum="plate_free", observation_mode="state")   # or config="configs/x.json"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["privileged"]   # critic-only simulator state; never part of obs
```

## Design (with the review changes applied)

| Piece | v0 implementation |
|---|---|
| Robot | **ALOHA 2 bimanual** (2× ViperX 300s, 6-DOF arms plus parallel grippers) from MuJoCo Menagerie, vendored unmodified in `hera/assets/aloha/` (BSD-3, attribution kept). HERA's additions are made at load time with `mujoco.MjSpec` (`hera/envs/scene.py`). |
| Plate | Free body, 0.20 kg, radius 15.5 cm. **Low plate–table friction (0.10, explicit contact pair)**, so sponge drag moves it and the holding arm has a real job. |
| Curriculum | `plate_fixed` (plate welded to the table by an equality constraint), `plate_free`, `plate_randomized` (plate xy ±3 cm, yaw, mass 0.15–0.40 kg, table friction 0.05–0.25, initial dirt `c_i ~ U(0, 0.2)`). |
| Cleanliness | 21 regions in a 5×5 grid of 3.4 cm cells inside r ≤ 9 cm (the rim stays free for holding). A region gets cleaner (`c_i += 0.25` per control step, capped at 1) only when **(a)** the sponge–plate contact normal force is inside a **force window** of [1, 40] N, **(b)** the sponge moves **tangentially** across the plate at ≥ 2 cm/s, and **(c)** the cell centre is under the sponge footprint. `c_i` never decreases. Each region's **rgba shifts from brown to white** as it cleans, so the camera sees progress. |
| Action | 14-dim in [-1, 1]: per arm `[dx, dy, dz, drx, dry, drz, gripper]`. Scaled to ≤ 1 cm and ≤ 0.05 rad per 20 ms step (configurable), applied to a Cartesian target, then **damped-least-squares Jacobian IK** (`hera/controllers/ik.py`) feeds Menagerie's joint position servos. Gripper is an absolute open/close target. |
| Proprioception | **Sizes are derived from the model, not hard-coded**: 12 joint positions + 12 joint velocities + 2 gripper positions + 2×(3 position + 6D rotation) end-effector pose + 14 previous action = **58**. (The spec's 54 came from 7-DOF arms with a 12-dim previous action. The previous action is 14-dim, and ALOHA arms are 6-DOF.) Normalised to [-1, 1]. |
| Contact | 12 = per arm `[contact flag, normal force, 3D force, n contacts]` (squashed with tanh). Left arm: fingers on the plate. Right arm: sponge on the plate. |
| Observation modes | `state` → {proprioception, contact}; `vision` → {vision 96×96×3 uint8}; `multimodal` → all three. |
| Asymmetric info | `info["privileged"]` (37 numbers): plate position offset, quaternion, linear and angular velocity, sponge position relative to the plate, all 21 `c_i`. Only the critic sees it. |
| Reward | `w_clean·(C_{t+1} − C_t)` (progress, so re-scrubbing earns nothing) `− w_stability·plate_deviation` (clipped to [0, 1]) `− w_energy·mean(a²)`. Weights live in the config. A safety termination costs a one-off `−safety_penalty`. |
| Safety layer | **Interventions** (clamps, no termination): workspace box on targets; a 4 cm leash between target and measured tool; joint limits (minus a margin) on IK output. **Terminations**: contact between the two arms; any robot or sponge contact force above 150 N (self-contact between one gripper's own fingers excluded); measured joint position more than 0.05 rad past a limit; plate dropped or tilted more than 0.6 rad; NaN or unstable physics. |
| Success | Coverage ≥ 90 %, plate within its stability tolerance, no safety violation. By default the episode ends on success (`terminate_on_success`). |
| Episode | 500 steps at 50 Hz (10 s), 10 physics substeps of 2 ms. |

All numbers are in `hera/config.py`. `configs/default.json` is a full dump of them, and `configs/plate_*.json` override
the curriculum.

## Results so far (CPU, aarch64, 2 cores)

**Scripted expert** (`scripts/scripted_wiper.py`; it uses privileged state, so it is not a learned policy):

| curriculum | episodes | mean coverage | success | notes |
|---|---|---|---|---|
| plate_fixed, full raster (`--full-raster`) | 10 | **100 %** (21/21 regions) | 10/10 | 171 steps (3.4 s sim). Deterministic: no randomness in this mode. |
| plate_fixed, default (stops at success) | 10 | 90.5 % | 10/10 | ends at step 146 when coverage crosses 90 % |
| plate_free | 10 | 41.7 % | 0/10 | the plate slides; ends in arm_collision. **The expert's stabilising strategy is not good enough yet.** |
| plate_randomized | 10 | 79.4 % (min 43.9 %) | 5/10 | 3/10 arm_collision, others drift past the stability tolerance |

The `plate_free` result is the point of the curriculum: pressure from the sponge really does push a light plate, so
holding it matters. The current expert just presses down on the rim with closed fingers. It needs a real hold
(pinch the rim, or press harder and closer to the sponge) before it is useful for demos in that mode.

**PPO smoke test** (`media/ppo_smoke_test.log`): 4,096 steps, 2 sync envs, about 460 steps/s end to end. This proves
the loop runs (rollout → GAE with truncation bootstrapping → clipped PPO update with an asymmetric critic). It is
**not evidence of learning**.

**Speed:** state mode runs about 700–2,900 env steps/s per core, depending on contact count. Rendering on
*software* GL (llvmpipe) costs about 0.3 s per frame even at 96×96, so vision and multimodal training here is
impractical. Use a GPU (see `scripts/train_mjx.md`).

**Random policy** (Gaussian, σ = 0.6, 20 episodes): 10 truncated, 9 arm_collision, 1 force_limit. Expect early
PPO episodes to end on safety terminations often.

## What works / what is untested

Works and tested (`tests/test_env.py`, 16 tests): observation and action spaces match what the env returns, in
every curriculum. Reset is deterministic for a given seed, including randomisation. `step` returns a 5-tuple with
the reward terms. Truncation happens at max steps. Cleanliness only goes up, and the summed clean reward equals
`w_clean × coverage`. Cell colours track `c_i`. The expert reaches ≥ 90 % in plate_fixed. The force-limit and
arm-collision terminations fire. Workspace clamping intervenes without terminating. The weld is on in plate_fixed
only. SyncVectorEnv works with the privileged info stacked. The vision observation is 96×96 uint8 when GL is
available.

Untested or known gaps:
- **No trained policy.** The PPO hyperparameters are CleanRL defaults with no tuning. The first update's KL is
  high (about 0.47), so consider `--target-kl 0.05` or a lower learning rate for real runs.
- **Sponge is tool-mounted.** It is rigidly attached beyond the right fingertips, so the right gripper command
  does nothing in v0. Grasping the sponge is future work.
- **Left "stabilisation" is press-down with closed fingers**, not a grasp. The left gripper action works but the
  expert doesn't use it.
- **Gravity compensation is turned on for the arm links.** The Menagerie servos are pure P control and sagged
  2–3 cm at the plate; this stands in for the real servos' integral action. It is a sim-to-real assumption.
- **Contact footprint is approximate.** Cleaning uses the sponge–plate contact force plus a "cell centre under the
  sponge box" test, not per-cell contact geoms (those snag the sponge at cell edges).
- Safety is checked once per control step (every 20 ms), not on every physics substep. There is no explicit
  self-collision termination inside one arm.
- The "both arms reach a valid final state" success clause from the spec is **not enforced** yet.
- `render_mode="human"` (passive viewer) is written but untested here (no display).
- Vision and multimodal policy networks (small CNN), SAC, behaviour cloning, and experiments A/B/C are **not
  implemented**. The HDF5 demo writer is there to feed BC next.
- The `plate_free` and `plate_randomized` expert is weak (see the results table).
- The weld in plate_fixed is a soft constraint, so the plate creeps by about 1 mm under wiping.
- `mink` was not used. A 40-line DLS IK was enough and avoids a dependency.

## Layout

```
hera/
  __init__.py              registers HERA-DualArm-PlateClean-v0
  config.py                HERAConfig: every tunable + JSON loading
  envs/scene.py            MjSpec scene builder (plate, dirt grid, sponge, cameras, weld, contact pair)
  envs/plate_clean_env.py  the Gymnasium env
  controllers/ik.py        damped-least-squares differential IK
  controllers/scripted.py  ScriptedWiper expert
  rewards/plate_clean.py   3-term reward + safety penalty
  safety/monitor.py        termination checks
  assets/aloha/            Menagerie ALOHA (BSD-3, unmodified) + HERA_SOURCE.txt
scripts/
  scripted_wiper.py        expert rollout, coverage report, mp4/PNG, HDF5 demos
  train_ppo.py             CleanRL-style PPO, state actor + asymmetric critic
  train_mjx.md             GPU next step (MJX / MuJoCo Playground), not implemented
  egl_env.sh               headless rendering helper (user-space Mesa)
configs/                   default.json (full) + per-curriculum overrides
tests/test_env.py          pytest suite
media/                     scripted wiper video/frames, 1-episode HDF5 demo, PPO smoke log
```

## HDF5 demo format

One group per episode, `episode_00000`, …, with attrs `episode_id`, `seed`, `task_success`, `final_coverage`.
Per-step datasets: `timestamp, proprioception, vision, contact, action, next_proprioception, next_vision,
next_contact, reward, termination, truncation, task_success, coverage, privileged`. File attrs: `env_id`,
`env_kwargs` (JSON).

## License

HERA code: MIT © 2026 Alade Wealth (`LICENSE`). `hera/assets/aloha/`: © 2023 Trossen Robotics, BSD-3-Clause
(`hera/assets/aloha/LICENSE`), from google-deepmind/mujoco_menagerie at commit `c78175e`.
