# HERA — Household Embodied Reinforcement-learning Arena

`HERA-DualArm-PlateClean-v0`: a bimanual MuJoCo + Gymnasium task. The left arm holds a plate still, the right arm
wipes it with a sponge, and every dirt region on the plate has a cleanliness value `c_i ∈ [0, 1]`.

Research question: **how much manipulation skill can a compact policy learn on a limited training budget?**

> Status: **v0.2 — Active Plate Stabilization** (scripted control only, no learning). The left arm now really grasps
> the plate's rim and holds it through the wipe; the scripted bimanual controller cleans a free plate to ≥ 90 % in
> **10/10 seeds with zero arm collisions** (and 10/10 with plate randomisation). **No policy has been trained yet.**
> v0.1 is preserved as an immutable baseline (git tag `v0.1`, numbers in `results/v0.1_baseline.json`).

![HERA showcase render](media/hera_hero.png)

Showcase video: [`media/hera_showcase_C.mp4`](media/hera_showcase_C.mp4) (1280×720, 30 fps, condition C).
Training-look video: [`media/wiper_condition_C.mp4`](media/wiper_condition_C.mp4).

## Quick start

```bash
pip install -r requirements.txt            # torch CPU wheel: --index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest -q tests                  # 31 tests (30 pass + 1 vision test that skips without offscreen GL)
python scripts/eval_conditions.py          # v0.2 ablation: 10 seeds x {A, B, C, C+rand} -> results/v0.2_conditions.*
python scripts/diagnose_collisions.py --condition C --controller v02    # log cross-arm contact pairs, if any
# Rendering needs offscreen GL: MUJOCO_GL=egl (GPU or libegl1) or osmesa. Without root/system GL:
source scripts/egl_env.sh                  # user-space Mesa from conda-forge
python scripts/render_condition.py --condition C --out media/wiper_condition_C.mp4
python scripts/render_showcase.py still --camera hera_hero --step 212 --out media/hera_hero.png
python scripts/render_showcase.py frames --start 0 --end 60 && python scripts/render_showcase.py assemble
```

```python
import gymnasium as gym, hera
from hera.controllers.stabilizer import BimanualScriptedController
env = gym.make(hera.ENV_ID, config="configs/condition_C.json")       # or condition="C" / curriculum="plate_free"
obs, info = env.reset(seed=0)
ctl = BimanualScriptedController(env)
while not ctl.finished:
    obs, reward, terminated, truncated, info = env.step(ctl.act())
info["coverage"], info["is_success"], info["final_state_ok"], info["max_plate_disp_pos"]
info["privileged"]   # critic-only simulator state; never part of obs
```

## v0.2 — Active Plate Stabilization

### Three stabilisation conditions (an ablation, as config)

| condition | config | plate | left arm |
|---|---|---|---|
| **A** pinned | `configs/condition_A.json` | welded to the table (`plate_fixed`) | parked away from the plate |
| **B** free, no stabiliser | `configs/condition_B.json` | free, light, low table friction (`plate_free`) | parked away from the plate |
| **C** active stabilisation | `configs/condition_C.json` | free (`plate_free`) | approaches, grasps the rim lip, holds, releases, parks |
| **C + randomized** | `configs/condition_C_randomized.json` | `plate_randomized` (xy ±3 cm, any yaw, mass 0.15–0.40 kg, friction 0.05–0.25, initial dirt) | as C |

`condition` is a config field (`""` keeps the legacy v0.1 behaviour). `condition="A"` alone picks `plate_fixed`, and
B/C pick `plate_free` unless a curriculum is given. A+free or B/C+fixed raise an error. The condition configs turn on
`reset_noise` (arm joints ±0.02 rad; a free plate ±5 mm and ±0.05 rad), so the 10 seeds are 10 different episodes.
Without it, A, B and C are fully deterministic.

### Making the plate graspable (design choice)

A flat 12 mm disk lying on a table **can't be pinched**: the lower finger would have to go under the plate. v0.2 adds
a **raised rim lip**, a ring of 40 thin boxes (20 mm high, 16 mm thick, massless, part of the plate body). It works
like the raised rim of a real dish. A ring is yaw-invariant, so the same grasp works for any plate yaw, which matters
for `plate_randomized`. A single tab would rotate away with the plate. The thickness is chosen against ALOHA's
finger geometry: gap = 2q − 15.7 mm, so the fingers stall at q ≈ 15.4 mm and squeeze with about 26 N.

The left fingers also get **30×20 mm flat pads** (high-friction boxes added via `MjSpec` on the finger links; the
vendored Menagerie XML is untouched). Menagerie's fingertips touch through three 0.6 mm spheres spread over about
1 cm, which is close to a point contact and lets the plate twist about the grasp. Real ALOHA 2 fingers have flat,
taped pads.

### Scripted stabilisation controller (`hera/controllers/stabilizer.py`)

- **Left arm (C):** approach above the back rim with the gripper open and the tool yawed so the finger axis is radial
  to the lip, then descend to straddle the lip and close. It waits until both fingers press the lip with
  ≥ 1 N ("grasp established"; the env exposes `grasp_state()`). Then it **holds**, with an outer loop on top of the
  joint servos that pushes back against plate drift in xy and yaw (both leads clipped). Menagerie's
  `wrist_rotate` servo is only 10.4 Nm/rad, so without this loop the plate twisted. It **releases only after the right arm has finished
  and lifted the sponge**, lifts clear of the lip, and returns to its park pose. **The left gripper action is now used**
  (+1 open, −1 close).
- **Right arm:** waits until the grasp is established, then runs the **full** boustrophedon raster, lifts, and moves to a
  safe final pose. Strokes run *along* the grasp axis (plate centre → grasp point), so sponge drag is mostly radial
  to the grasp instead of twisting the plate about it. The same raster is used in A, B and C.
- **90 % is evaluation-only.** The controller never reads coverage (a test checks that changing `success_coverage`
  leaves every action identical). It finishes its plan, or gives up chasing an escaping plate after a 320-step
  raster budget (this only happens in B), and then retreats.
- **Success** (env and eval): coverage ≥ 90 % **and** the plate stayed within tolerance *for the whole episode*
  (max drift < 20 mm and < 0.2 rad) **and** no safety violation **and** both arms are in a **valid final state**.
  A valid final state means both tools are ≥ 3 cm above the lip, no robot–plate contact (the plate has been
  released), and joint speeds < 0.5 rad/s (`env.final_state_check()`). This clause is new, so a policy can't
  "succeed" while still holding the plate or with the sponge on it.

### Collision diagnosis and fixes

`scripts/diagnose_collisions.py` logs every cross-arm contact pair at the terminating step.

| finding | cause | fix |
|---|---|---|
| v0.1 `plate_free`: 10/10 `arm_collision`, always **`left/gripper_base` ↔ `right/gripper_base`** at z ≈ 0.12 m, around (0.085, 0.14) | the plate slid about 11 cm in x and 13 cm in y toward the left arm's fixed press point. The right arm's raster tracks the plate, so it drove the sponge (and the gripper housing 12 cm above it) into the left housing | real grasp (the plate no longer escapes) + the plan layout below |
| v0.2 first attempt (grasp on the −x rim, nearest the left base): **same housing pair at z ≈ 0.19 m** before wiping even started | ALOHA gripper housings are about 15 cm wide along the finger rail. With both rails along world x, two grippers 15 cm apart already overlap | grasp the **back rim** (+y) with the left tool yawed −90° (wrist_rotate ≈ 0 rad, well inside limits; IK residual 0) |
| back-rim grasp, right strokes to y = +5 cm: housings touched at about (0.07, 0.08, 0.13) | the left rail now points 7.5 cm inward over the plate. The right housing reaches 2.8 cm past the sponge toward it | lean the left tool **0.3 rad outward** about the rim tangent (pushes its housing 2.5 cm outward), and limit strokes to ±4.5 cm along the grasp axis (the 7 cm sponge still covers the dirt cells) |
| (prevention) | nothing stopped a policy from commanding one tool into the other | new safety **intervention** (not a termination, not a reward term): the two tool targets are kept ≥ `min_tool_separation` (6 cm) apart in xy. The `arm_collision` termination is unchanged |

Result: **0 arm collisions in 40 episodes**. The minimum measured arm-to-arm clearance (geom distance between
forearm, wrist, gripper and sponge geoms) is 114 mm in A, 91 mm in B and about 18 mm in C and C+rand. C is tight
but always positive. The ~55 safety interventions per episode are the 4 cm target leash. The controller's
lag-compensating lead pushes the target past the measured tool during strokes. The separation intervention never
fires in C.

Also found while doing this: with MuJoCo's default stiff contact, the box sponge **chattered**, losing contact on
about 35 % of wiping steps and leaving cells partly cleaned even on a pinned plate. v0.2 gives the sponge a compliant
contact (`sponge_solref=(0.05, 1)`, `sponge_solimp=(0.3, 0.9, 0.01)`, like foam): contact on about 96 % of
wiping steps, and peak sponge force went from ~18 N to ~9 N.

### Results (10 seeds per condition, `results/v0.2_conditions.{json,md,png}`)

| condition | coverage % | success | max disp mm | final disp mm | max yaw ° | sponge F peak / mean N | gripper F peak / mean N | arm collisions | safety terminations | final state OK |
|---|---|---|---|---|---|---|---|---|---|---|
| A pinned | 99.5 ± 0.6 | **10/10** | 0.9 ± 0.0 | 0.0 ± 0.0 | 0.8 ± 0.0 | 9.0 / 5.0 | – | 0/10 | 0 | 10/10 |
| B free, no stabiliser | 38.2 ± 4.9 | **0/10** | 271 ± 8 | 246 ± 9 | 12.9 ± 11.1 | 16.8 / 3.6 | – | 0/10 | 0 | 10/10 |
| C active grasp | 99.8 ± 0.5 | **10/10** | 9.9 ± 2.0 | 3.5 ± 5.1 | 4.6 ± 0.5 | 8.8 / 4.3 | 68.9 / 32.1 | 0/10 | 0 | 10/10 |
| C + randomized | 98.6 ± 1.9 | **10/10** | 9.1 ± 2.8 | 2.7 ± 4.2 | 4.0 ± 1.2 | 9.1 / 4.7 | 52.9 / 30.8 | 0/10 | 0 | 10/10 |

(Gripper force = summed normal force of both left fingers on the plate. "Mean" is over steps with contact. Worst
single episodes in C / C+rand: 14 / 15 mm max drift, 5.4° / 6.7° max yaw, minimum coverage 98.8 % / 95.5 %.)

![v0.2 conditions](results/v0.2_conditions.png)

What this says: the wiping subsystem works on a pinned plate (A). With nobody holding it, the same raster pushes a
200 g plate 25–29 cm across the table and cleans only 38 % (B). An active rim grasp brings that back to pinned-plate
coverage with the plate held within about 1 cm (C), including randomised pose, mass and friction (C+rand). This is
still a **hand-designed sequence with privileged state**. It validates the mechanics and gives demos for BC. It is
not evidence of learned coordination.

### v0.2 visuals (`visual_style="showcase"`)

A render-only style: a kitchen set (stone countertop, subway-tile backsplash, oak floor, cabinets, a few props), a
glossy ceramic plate with a smooth rim, a yellow foam + green scour two-layer sponge, and grime blobs that fade out
smoothly as `c_i` rises. Key, fill and top lights with soft shadows (2048 shadow map, bulb radius), the skybox, and
`hera_cinematic` / `hera_hero` cameras. Everything is visual-only (no contacts), and a test checks the physics
matches the basic style step for step. The **basic style is the default** and is unchanged for training: the cheap
render path, no shadows, and the 96×96 `hera_view` policy camera. Showcase textures are procedural
(`scripts/make_textures.py`). Rendering costs about 1.8–2.7 s per 1280×720 frame on software GL, so
`render_showcase.py` renders in resumable chunks.

### Honest gaps (v0.2)

- **Still no learned policy.** Everything above is a scripted expert that reads privileged state (plate pose,
  contacts). PPO was not run for v0.2.
- **Geometry was adapted to the gripper.** The rim lip, the finger pads, the back-rim grasp with a leaned tool,
  shortened strokes along the grasp axis, and the compliant sponge were all chosen so the scripted plan works. Each
  is documented and configurable, but a learned policy might find different (or no) feasible strategies.
- **Arm clearance in C is only about 18 mm** at its closest. That is safe in every evaluated episode, with little
  margin.
- The stabiliser's anti-drift loop uses **privileged plate pose** (fine for an expert, not available to the actor).
- **Plate drift in C is ~1 cm.** It is within tolerance but not zero: the grasp is one point on the rim, and yaw is
  resisted only by the pads and the arm's wrist servo.
- The lip is a ring of boxes for collision (a smooth ring is drawn in the showcase style). Contacts can catch on
  segment edges.
- In B the controller gives up after a 320-step raster budget. B's "final state OK" only says the arms retreated
  safely: the plate is long gone.
- Safety is still checked once per 20 ms control step, not every physics substep. There is still no explicit
  self-collision check within one arm.
- The showcase video is condition C, seed 0, one episode. The showcase frame rate and look are tuned for software GL.

## Design (with the review changes applied)

| Piece | v0 implementation |
|---|---|
| Robot | **ALOHA 2 bimanual** (2× ViperX 300s, 6-DOF arms plus parallel grippers) from MuJoCo Menagerie, vendored unmodified in `hera/assets/aloha/` (BSD-3, attribution kept). HERA's additions are made at load time with `mujoco.MjSpec` (`hera/envs/scene.py`). |
| Plate | Free body, 0.20 kg, radius 15.5 cm, **v0.2: graspable 20 mm rim lip**. **Low plate–table friction (0.10, explicit contact pair)**, so sponge drag moves it and the holding arm has a real job. |
| Curriculum | v0.2 conditions A/B/C (above) layered on `plate_fixed` (plate welded to the table by an equality constraint), `plate_free`, `plate_randomized` (plate xy ±3 cm, yaw, mass 0.15–0.40 kg, table friction 0.05–0.25, initial dirt `c_i ~ U(0, 0.2)`). |
| Cleanliness | 21 regions in a 5×5 grid of 3.4 cm cells inside r ≤ 9 cm (the rim stays free for holding). A region gets cleaner (`c_i += 0.25` per control step, capped at 1) only when **(a)** the sponge–plate contact normal force is inside a **force window** of [1, 40] N, **(b)** the sponge moves **tangentially** across the plate at ≥ 2 cm/s, and **(c)** the cell centre is under the sponge footprint. `c_i` never decreases. Each region's **rgba shifts from brown to white** as it cleans, so the camera sees progress. |
| Action | 14-dim in [-1, 1]: per arm `[dx, dy, dz, drx, dry, drz, gripper]`. Scaled to ≤ 1 cm and ≤ 0.05 rad per 20 ms step (configurable), applied to a Cartesian target, then **damped-least-squares Jacobian IK** (`hera/controllers/ik.py`) feeds Menagerie's joint position servos. Gripper is an absolute open/close target. |
| Proprioception | **Sizes are derived from the model, not hard-coded**: 12 joint positions + 12 joint velocities + 2 gripper positions + 2×(3 position + 6D rotation) end-effector pose + 14 previous action = **58**. (The spec's 54 came from 7-DOF arms with a 12-dim previous action. The previous action is 14-dim, and ALOHA arms are 6-DOF.) Normalised to [-1, 1]. |
| Contact | 12 = per arm `[contact flag, normal force, 3D force, n contacts]` (squashed with tanh). Left arm: fingers on the plate. Right arm: sponge on the plate. |
| Observation modes | `state` → {proprioception, contact}; `vision` → {vision 96×96×3 uint8}; `multimodal` → all three. |
| Asymmetric info | `info["privileged"]` (37 numbers): plate position offset, quaternion, linear and angular velocity, sponge position relative to the plate, all 21 `c_i`. Only the critic sees it. |
| Reward | `w_clean·(C_{t+1} − C_t)` (progress, so re-scrubbing earns nothing) `− w_stability·plate_deviation` (clipped to [0, 1]) `− w_energy·mean(a²)`. Weights live in the config. A safety termination costs a one-off `−safety_penalty`. |
| Safety layer | **Interventions** (clamps, no termination): workspace box on targets; a 4 cm leash between target and measured tool; v0.2: the two tool targets kept ≥ 6 cm apart in xy; joint limits (minus a margin) on IK output. **Terminations**: contact between the two arms; any robot or sponge contact force above 150 N (self-contact between one gripper's own fingers excluded); measured joint position more than 0.05 rad past a limit; plate dropped or tilted more than 0.6 rad; NaN or unstable physics. |
| Success | v0.2: coverage ≥ 90 %, plate within tolerance for the whole episode, no safety violation, both arms in a valid final state (`require_final_state`). The episode ends on success when `terminate_on_success` is set (the condition configs turn it off, so evaluation sees full episodes). |
| Episode | 500 steps at 50 Hz (10 s; the condition configs use 600), 10 physics substeps of 2 ms. |

All numbers are in `hera/config.py`. `configs/default.json` is a full dump of them, and `configs/plate_*.json` override
the curriculum.

## v0.1 baseline results (frozen; tag `v0.1`; CPU, aarch64, 2 cores)

These numbers are from the v0.1 plate (no lip), stiff sponge contact and the v0.1 expert. They are kept for the
record in `results/v0.1_baseline.json` and are not directly comparable to v0.2.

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

## v0.1 notes: what works / what is untested (as of v0.1)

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
  controllers/scripted.py  ScriptedWiper (v0.1 expert, legacy curricula)
  controllers/stabilizer.py BimanualScriptedController (v0.2: grasp + hold + full raster + release + park)
  envs/showcase.py         showcase visuals (kitchen, materials, lights, cameras), visual-only
  rewards/plate_clean.py   3-term reward + safety penalty
  safety/monitor.py        termination checks
  assets/aloha/            Menagerie ALOHA (BSD-3, unmodified) + HERA_SOURCE.txt
  assets/hera_textures/    procedural showcase textures (generated, MIT)
scripts/
  scripted_wiper.py        v0.1 expert rollout, coverage report, mp4/PNG, HDF5 demos
  eval_conditions.py       v0.2 ablation (A/B/C/C+rand x 10 seeds) -> results/v0.2_conditions.{json,md,png}
  diagnose_collisions.py   logs cross-arm contact pairs on safety terminations
  render_condition.py      basic-style mp4 of a condition
  render_showcase.py       showcase stills / chunked 1280x720 video
  make_textures.py         procedural showcase textures
  train_ppo.py             CleanRL-style PPO, state actor + asymmetric critic
  train_mjx.md             GPU next step (MJX / MuJoCo Playground), not implemented
  egl_env.sh               headless rendering helper (user-space Mesa)
configs/                   default.json (full) + per-curriculum and per-condition overrides
results/                   v0.1_baseline.json (frozen) + v0.2_conditions.{json,md,png}
tests/                     test_env.py (v0.1 suite, updated) + test_v02.py
media/                     v0.2 showcase mp4 + hero still, condition C mp4; v0.1 wiper video/frames, HDF5 demo, PPO log
```

## HDF5 demo format

One group per episode, `episode_00000`, …, with attrs `episode_id`, `seed`, `task_success`, `final_coverage`.
Per-step datasets: `timestamp, proprioception, vision, contact, action, next_proprioception, next_vision,
next_contact, reward, termination, truncation, task_success, coverage, privileged`. File attrs: `env_id`,
`env_kwargs` (JSON).

## License

HERA code: MIT © 2026 Alade Wealth (`LICENSE`). `hera/assets/aloha/`: © 2023 Trossen Robotics, BSD-3-Clause
(`hera/assets/aloha/LICENSE`), from google-deepmind/mujoco_menagerie at commit `c78175e`.
