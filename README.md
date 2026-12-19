# HERA — Household Embodied Reinforcement-learning Arena

`HERA-DualArm-PlateClean-v0`: a bimanual MuJoCo + Gymnasium task. The left arm holds a plate still, the right arm
wipes it with a sponge, and every dirt region on the plate has a cleanliness value `c_i ∈ [0, 1]`.

Research question: **how much manipulation skill can a compact policy learn on a limited training budget?**

> **Learned-policy results on CPU (v0.4.1 + v0.4.2, 2026-12-18, 20 seeds per cell, unchanged v0.2 success metric):**
>
> | policy | A det | A sto | C det | C sto | C_rand det | C_rand sto |
> |---|---|---|---|---|---|---|
> | BC, full obs (CPU demos) | 0/20 | 5/20 | 0/20 | 1/20 | 0/20 | 1/20 |
> | BC, no prev-action obs (v0.4.1 best) | 14/20 | 5/20 | **15/20** | **3/20** | 2/20 | **1/20** |
> | BC → DAgger r1b (synced labeller, C+C_rand) | 6/20 | 1/20 | 4/20 | 0/20 | 0/20 | 0/20 |
> | BC → DAgger r1b, C-only data | 18/20 | 2/20 | 12/20 | 0/20 | 1/20 | 0/20 |
> | **v0.4.2 BC + noisy plate-pose obs (best)** | **20/20** | **11/20** | 13/20 | 2/20 | **10/20** | **1/20** |
> | v0.4.2 BC + overhead depth camera (64x64, residual on bc_noprev) | 12/20 | 5/20 | 6/20 | 0/20 | 2/20 | 1/20 |
> | v0.4.2 BC+pose → DAgger r1 (synced labeller) | 8/20 | 3/20 | 10/20 | 1/20 | 0/20 | 0/20 |
> | v0.4.2 BC+pose → DAgger r1, release-sync fix | 17/20 | 5/20 | 8/20 | 2/20 | 3/20 | 0/20 |
> | v0.4.2 BC+pose → PPO on MJX (Kaggle T4, 1h38m), final it 974 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
> | v0.4.2 BC+pose → PPO, checkpoint it70 (10 actor iters, post-hoc pick) | 20/20 | 10/20 | 13/20 | 1/20 | 14/20 | 1/20 |
>
> **v0.4.2:** with a perception-like plate estimate (`plate_pose_obs`, default off: 5 mm / 2° noise every step plus a
> 3 mm per-episode bias), plain BC reaches C_rand det 10/20 (12/20 on fresh seeds 20-39): C_rand grasp failures and
> collisions are gone, and what remains is plate drift. DAgger still trails BC. A second labeller bug (it never released after a
> student-driven wipe) is fixed (`sync_release`), but the labeller's coverage-based stop is unobservable to the student.
> CPU only (MJX env has no plate-pose obs yet). See `results/v0.4.2_plate_pose.md`.
>
> **v0.4.3 MJX contact calibration (`HeraMJXEnv(..., calib="cpu_match")`, opt-in; default unchanged):** the MJX
> sponge-plate contact used the sponge's own solref/solimp/friction instead of CPU MuJoCo's mixed values, a pyramidal
> instead of an elliptic cone, and its sponge-force obs was sign-flipped (pair order capsule→plate vs CPU's
> plate→sponge). Fixed behind the flag, with a dynamic parity test. bc_pose det in MJX on matched seeds: A 0→20/20,
> C 0→20/20, C_rand 0→14/20 (CPU 20 / 13 / 10). C and C_rand are still too optimistic: MJX plate drift is ~15 % lower than CPU's.
> See `results/v0.4.3_mjx_calibration.md`.
>
> **v0.4.2 PPO from bc_pose (MJX, CPU-rechecked):** the plate-pose obs is ported to MJX (exact, CPU/MJX parity 6/6), and
> an mjx 4.1.0 plane-cylinder contact bug that launched the plate on ~1/3 of C_rand resets is fixed. Constrained PPO
> (std 0.1-0.2, KL floor 0.3, collision penalty, critic warm-up, stillness reward) **did not beat bc_pose**: the final
> policy learned to never grasp or wipe (reward hack through the hold-gated stillness and safety penalties), 0/20 on CPU
> everywhere. The early it70 checkpoint ties or trails on C and is +4 on C_rand det (39/60 vs 31/60 over seeds 0-59,
> p = 0.057), so the gate is not met. bc_pose stays best. bc_pose itself is 0/32 in MJX (sponge contact and cleaning
> differ). See `results/v0.4.2_ppo_pose.md`.
>
> **v0.4.2 camera variant:** an overhead depth image (`overhead_depth`, default off) from the existing `hera_top`
> camera, as a 64x64 height map ray-cast with `mj_multiRay` (~23 ms per frame, refreshed every 4 steps; software-GL
> RGB costs ~0.8 s per frame here). BC with a small CNN (spatial soft-argmax) warm-started from bc_noprev did **not**
> help: C_rand det 2/20 (same as bc_noprev), C det down to 6/20 (more hold drift). A from-scratch CNN actor was
> undertrained at the CPU budget (0/20 C_rand det at 2.1k steps). DAgger was skipped (gate not met). See
> `results/v0.4.2_overhead_cam.md`.
>
> DAgger did not beat BC. The state-only actor has no plate pose, while the teacher's grasp point (C_rand: ±3 cm)
> and its drift correction depend on it, so DAgger adds labels the student can't explain. PPO was skipped (gate:
> C_rand det ≥ 10/20). The plain v0.2 teacher was also a broken DAgger labeller (its phase never advanced when the
> student drove); `hera/controllers/dagger_labeller.py` fixes that. See `results/v0.4.1_dagger_cpu.md` and
> `results/v0.4.1_bc_cpu_retrain.md`. Next: give the actor plate pose / vision / history.
>
> **v0.4.1 (CPU only, 2026-12-17):** the v0.4 GPU BC policy scored 0/120 in the CPU env because the CPU gripper
> fingers interpenetrated when closed (convex-hull overlap) and pushed apart; MJX has no finger-finger contact. Fixed by
> excluding finger-finger self contact on CPU (`exclude_finger_self_contact`, default on); v0.2 scripted results are
> unchanged (A/C/C_rand 10/10, 0 collisions), scripted CPU-MJX parity 9/9, and a new dynamic actor-obs parity test
> (identical actions, 70 dims every step, gripper included) cuts gripper divergence from 1.16-1.29 to <= 0.055. BC now
> gets a gripper std floor (0.3) and obs noise (0.02). Demos/BC must be regenerated. See `results/v0.4.1_sim_fix.md`.
>
> Status: **v0.4 — experiment C (scripted teacher → BC + DAgger → PPO fine-tune) built and CPU-smoke-tested; GPU run
> not launched yet.** The first GPU run of v0.3 (PPO from scratch, Kaggle T4, 2 h 42 min) gave **0/10 v0.2 successes
> in every condition**: the policy learned to reach and wipe but never to grip the plate. v0.4 also explains and fixes
> the v0.3 eval mismatch (in-training eval ≈ 100 % coverage vs final eval 64.6 % with 10/10 safety stops on A): the
> rollout math was fine, the final eval scored a different policy (see "v0.3 results" below).
> v0.2 (scripted bimanual control: free plate cleaned to ≥ 90 % in 10/10 seeds with zero arm collisions) is tag
> `v0.2`; v0.1 is the frozen baseline (tag `v0.1`, `results/v0.1_baseline.json`).

![HERA showcase render](media/hera_hero.png)

Showcase video: [`media/hera_showcase_C.mp4`](media/hera_showcase_C.mp4) (1280×720, 30 fps, condition C).
Training-look video: [`media/wiper_condition_C.mp4`](media/wiper_condition_C.mp4).

## Quick start

```bash
pip install -r requirements.txt            # torch CPU wheel: --index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest -q tests                  # 31 v0.1/v0.2 tests (1 vision test skips without offscreen GL)
                                           # + tests/test_mjx.py (4 + 1 opt-in) + tests/test_eval_parity.py (2),
                                           #   skipped if the MJX stack isn't installed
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

## v0.4 — Experiment C: scripted teacher → BC (+DAgger) → PPO fine-tune

> **Status: built, CPU-smoke-tested, not trained.** Nothing below is a learning result. The Kaggle notebook
> `notebooks/hera_v04_bc_ppo.ipynb` runs it on a T4 (not launched yet).

### v0.3 results (Kaggle T4, first real GPU run) — honest

One run, Kaggle "V2" (T4, 2 h 42 min wall), curriculum A (30 min) → C (65 min) → C_rand (45 min), 2048 envs, Brax
PPO, state-only actor + privileged critic, shaping on for training only.

| | A (pinned) | C (free, grip) | C_rand |
|---|---|---|---|
| v0.2 success, final eval (10 seeds, deterministic) | **0/10** | **0/10** | **0/10** |
| coverage, final eval | 64.6 ± 10.7 % | 59.2 ± 21.7 % | 52.4 ± 25.2 % |
| safety terminations, final eval | 10/10 | (see run outputs) | (see run outputs) |
| training coverage (stochastic rollouts) | 0.00 → 0.99 over phase A | | |
| in-training eval (128 envs, deterministic) | ~100 % coverage, no safety stops | | |

What it learned: reaching the plate and wiping (coverage rises to ~1.0 on A in training). What it did not learn: the
left-arm grasp, at all (grasp never appears), so C/C_rand cannot meet the stability clause, and the final-state clause
(tools lifted clear, arms still) was never met either. **PPO from scratch did not solve the task in this budget.**

**The eval mismatch, and what it actually was.** On A the in-training eval read ~100 % coverage with no safety stops
while the final eval read 64.6 % with 10/10 safety stops. Suspects checked (`scripts/diag_eval_parity.py` →
`results/v0.4_eval_parity_diag.json`):

- *Different rollout math / env config / episode length / reset / normalizer / action scaling between Brax's eval and
  ours?* **No.** On identical params and identical reset keys, the v0.3 `evaluate` loop reproduces Brax's evaluator
  exactly, both for a trained-for-a-few-steps policy and for a deliberately saturated policy (deterministic actions
  pinned at ±1) that trips the 150 N force limit in 6/8 episodes: same terminations, same episode lengths, same return
  to 1e-7. The normalizer is inside the (normalizer, policy, value) params tuple Brax returns, and `make_policy` applies
  it in both paths; the tanh squashing and the env's `clip(-1, 1)` are the same in both.
- *Deterministic mean actions saturating?* Both evals were deterministic, so this cannot explain a gap between them.
  (Saturated, contact-heavy policies are numerically fragile, though: an earlier hand-written v0.4 loop, compiled
  differently, flipped 1 of those 8 episodes. Brax's own Evaluator is now used for scoring to remove that class of
  difference.)
- *Wrong checkpoint?* **Yes, by design.** `final_eval` evaluated only the *last* curriculum policy (after C_rand) on
  all three conditions. Its "A" row is the C_rand-trained policy on a pinned plate, not the A-phase policy that the
  ~100 % in-training eval measured. The A-phase policy's own 10-seed eval is in `eval_A.json` of the run outputs.
  A secondary difference: in-training evals average 128 episodes from Brax's keys, the final eval used 10 seeds.

So the root cause is a reporting bug (comparing two different policies), not a physics or harness bug. Why the
C_rand policy hits safety stops on the pinned plate is not established: the scripted C behaviour (grip, hold, push back
against drift) on A's pinned plate stays at ~15 N peak robot force and succeeds 3/3 (`results/v0.4_teacher_parity.json`,
`grip_behaviour_on_pinned_plate_A`), so it is something the learned policy does, not gripping a welded plate as such.
The per-seed `safety_violation` names in the run's `final_eval.json` would say which limit tripped.

Two smaller findings from the same review: `init_noise_std=0.6` in v0.3's config was silently ignored (Brax's
tanh-normal policy head learns its std through a softplus, ≈0.69 at init); and v0.3 never reported the stochastic
policy, which is the one PPO actually optimises.

### The fix (all evaluation goes through `hera/mjx/evaluation.py`)

- Scoring is **brax's own `acting.Evaluator`** (per-episode metrics with `aggregate_episodes=False`) on
  `envs.training.wrap` (Vmap + Episode + AutoReset + EvalWrapper) with the training env, the same episode length and
  the same params tuple / `make_policy`. A fixed key gives every policy the same reset states.
- **Every policy × every condition × {deterministic, stochastic}** is reported (v0.3 curriculum: the final policy and
  each phase's own policy; v0.4: BC, BC + DAgger, after PPO-C, after PPO-C_rand).
- The v0.2 success metric is unchanged.
- Regression test `tests/test_eval_parity.py`: a tiny Brax PPO run, then `evaluate_policy` on the reconstructed
  in-training eval key must reproduce Brax's logged `eval/episode_*` metrics (return to 1e-5, coverage, safety
  terminations, episode length).
- `hera/mjx/train.py` (the v0.3 curriculum) uses the same evaluator now.

### What v0.4 adds

| piece | where | notes |
|---|---|---|
| JAX teacher | `hera/mjx/teacher.py` | line-by-line port of the v0.2 `BimanualScriptedController` (same phases, gains, waypoints, arrival tests) as a pure, vmappable function; its state machine (`TState`) advances on whatever state the env is in, so it can label student states (DAgger) |
| teacher parity | `scripts/teacher_parity.py` → `results/v0.4_teacher_parity.json` | JAX teacher vs the numpy controller driving the same MJX env from the same reset |
| demos / BC / DAgger / PPO fine-tune | `hera/mjx/bcppo.py` | batched collection on Brax's wrapper stack; BC of the Brax tanh-Gaussian actor; DAgger; custom PPO loop reusing Brax's PPO loss (critic warm-up + decaying KL to the BC policy) |
| pipeline | `scripts/train_bc_ppo.py` | demos → BC → DAgger → eval → PPO C → PPO C_rand → final eval (det + sto) → mp4; per-stage wall times in `stages.json`; global time guard |
| eval | `hera/mjx/evaluation.py`, `scripts/diag_eval_parity.py` | above |
| Kaggle | `notebooks/hera_v04_bc_ppo.ipynb` (`scripts/make_kaggle_notebook.py --version v04`) | keeps the cuda13-plugin uninstall and the loud failure on CPU fallback; prints a compact results table |

### Experiment C design (decisions and why)

1. **Teacher demos** in the MJX env (privileged teacher: reads the true plate pose, targets, finger forces), 256
   episodes × 600 steps per condition for A, C, C_rand, batched 128 envs at a time. Executed teacher arm actions get
   N(0, 0.1²) noise (labels stay clean; grippers excluded), DART-style: the observation contains the previous action,
   and without noise BC can learn "repeat the last action" (the copycat shortcut) instead of reacting to the state.
2. **One student for the free-plate conditions.** BC trains on **C + C_rand** demos only. A demos are generated and
   scored but not cloned: in A the teacher parks the left arm, in C it grips, and a state-only student cannot tell A
   from C at t = 0 (same home pose, plate pose unobserved). Mixing them would teach it to average two incompatible
   behaviours. A is still evaluated (transfer) and can be fine-tuned with `--ft-phases ...,A:10`.
3. **BC**: the same actor PPO uses (Brax tanh-Gaussian MLP 256-256-128 on the 70-dim state obs). Loss = MSE between
   tanh(mean) and the teacher action + 0.1 × (std − 0.25)², so PPO starts from a sensible exploration std. 5 % of
   demo steps are held out (held-out MSE is logged).
4. **Normalizer**: fitted on the demo data, std floored (0.1 for actor obs, which are bounded in [−1, 1]), then
   **frozen** through DAgger and PPO, so PPO cannot shift the BC actor's inputs under it. (Without the floor, obs dims
   that never vary in the demos blew up to huge normalized values on student states: the CPU smoke caught it.)
5. **DAgger** (because the student lacks the plate pose and the teacher's phase): 3 iterations, each rolls the student
   out with the teacher's action executed with probability β = 0.5, 0.25, 0.125, relabels every visited state with the
   teacher, aggregates, and continues BC for 8k steps at half the learning rate.
6. **PPO fine-tune** from the BC + DAgger actor (C for 60 min, then C_rand for 45 min, both shrunk by the global
   guard): Brax's PPO loss (clipped surrogate, value loss, entropy, GAE λ 0.95, γ 0.99), separate Adam optimisers for
   actor (1e-4) and critic (3e-4). **Critic warm-up**: the first 40 iterations (10 in later phases) update only the
   privileged critic, which starts from scratch. **KL regulariser**: + w · KL(π ‖ π_anchor) on the rollout states,
   analytic Gaussian KL in pre-tanh space, w decaying linearly 1.0 → 0 over 60 % of the actor phase (in iterations or
   wall-clock, whichever runs out first). The anchor is the policy the phase started from (the BC + DAgger actor for C).
   Shaping is the v0.3 training shaping (logged in `run_config.json`); evaluation never uses it.
7. **Logged**: demo summary (teacher success/coverage/safety/grasp per condition), BC and DAgger loss curves
   (`bc_history.csv`), DAgger rollout stats and held-out MSE per iteration (`dagger.json`), BC-only and
   BC + DAgger evals, the PPO curve (`ft_metrics.csv`: train coverage/success/safety from finished episodes, KL to the
   anchor, value loss, in-loop eval every 6 min), and the final table (`final_eval.md`).

### Teacher parity (JAX port vs numpy controller, same MJX env, seed 0, 600 steps)

| cond | numpy controller cov / success | JAX teacher cov / success | actions identical (|Δ| < 1e-3) until step |
|---|---|---|---|
| C | 100 % / ✓ | 100 % / ✓ | 64 |
| A | 98.8 % / ✓ | 97.6 % / ✓ | 9 |
| C_rand | 100 % / ✓ | 100 % / ✓ | 65 |

The port is float32 JAX vs float64 numpy on the same float32 state, so threshold tests (arrival, grasp) and the
rotation error (divided by the 0.05 rad step) drift apart after some steps; the outcome is what has to agree, and it
does (3/3, both grasp in C/C_rand). One seed per condition: a sanity check, not a proof.

### Batched teacher demos on CPU (`results/v0.4_demo_check_cpu.json`, 4 episodes each, full 600 steps)

| cond | demo noise | success | coverage | safety terms | grasp established |
|---|---|---|---|---|---|
| C | 0.0 | 3/4 | 74.7 ± 43.1 % | 1 | 3/4 |
| C | 0.1 | 3/4 | 99.4 ± 0.6 % | 0 | 4/4 |
| C_rand | 0.0 | 4/4 | 96.9 ± 2.7 % | 0 | 4/4 |
| C_rand | 0.1 | 4/4 | 97.9 ± 3.0 % | 0 | 4/4 |

So the teacher is a good but not perfect demonstrator in MJX (v0.3's parity run had it 3/3 per condition; here one
C episode ends in a safety stop). Demos are not filtered by outcome: every label is still what the teacher would do
in that state. The noisy demos are at least as good as the clean ones on this tiny sample.

### CPU smoke (no learning claims)

`python scripts/train_bc_ppo.py --smoke --out /tmp/hera_v04_smoke` (aarch64, 2 cores, 8 GB, jax CPU): condition C
only, 40-step episodes, 8 demo episodes, 200 BC steps, 1 DAgger iteration (8 episodes, 100 BC steps), 4 PPO
iterations at 8 envs (critic warm-up 1), 32×32 nets, 4 eval episodes per mode. Every stage ran end to end in
**7.6 min**, nearly all of it JIT compilation:

| stage | demo gen | BC | eval BC (det + sto) | DAgger 1 | eval BC+DAgger | PPO C (4 iters + 2 in-loop evals) | eval PPO-C | final + render |
|---|---|---|---|---|---|---|---|---|
| wall s | 40 | 3 | 122 | 2 | 1 | 125 | 116 | 39 |

BC loss 0.151 → 0.007 on the 304 demo steps (held-out MSE 0.009); DAgger continued it to 0.006 on 624 steps; PPO ran
critic-only then actor updates with the KL term (KL to anchor ≈ 0.007). All evals are 0/4 at 0 % coverage, as they
must be: 40 steps is shorter than the teacher's approach, so even the demos are 0/8. Rendering was skipped (no
offscreen GL on this box; the run carries on, as designed). **This proves the pipeline runs; it says nothing about
learning.**

### Budget (T4, planned; guarded, never measured on a GPU)

| stage | planned | how it is bounded |
|---|---|---|
| installs + clone | ~5 min | notebook |
| demo gen (3 × 256 episodes × 600 steps) | ~5–10 min | episode count |
| BC (20k steps, batch 4096) | ~3–5 min | step count |
| DAgger (3 × 2 conditions × 128 episodes + 3 × 8k BC steps) | ~10–15 min | counts |
| evals (BC, BC+DAgger, PPO-C, PPO-C_rand) × 3 conditions × det/sto × 20 episodes | ~10–15 min | counts; evaluators compiled once and reused on GPU |
| PPO fine-tune C | 60 min | wall-clock budget |
| PPO fine-tune C_rand | 45 min | wall-clock budget |
| final table + mp4 | ~5 min | 20 min reserved |
| **total** | **~2.5–2.8 h** | `--total-hours 3.2` guard shrinks the PPO phases to fit; ≤ 3.5 h with installs |

```bash
pip install -r requirements-mjx.txt && pip install -e .
python scripts/diag_eval_parity.py --cond A --out results/v0.4_eval_parity_diag.json   # eval harness diagnosis
python scripts/teacher_parity.py --conds C,A,C_rand --cross --out results/v0.4_teacher_parity.json
python scripts/train_bc_ppo.py --smoke --out /tmp/hera_v04_smoke                     # CPU, every stage, tiny
python scripts/train_bc_ppo.py --out runs/hera_v04                                    # GPU, ~3 h
python scripts/make_kaggle_notebook.py --version v04 --commit <sha>                    # regenerate the notebook
```

### Risks / honest gaps (v0.4)

- **Untrained.** Whether BC + DAgger reproduces the grip from proprioception + contact alone is the open question.
  The student has no plate pose and no phase variable; it must infer phase from its own joint state, previous action
  and contact. A recurrent or frame-stacked actor may be needed if DAgger plateaus.
- **Copycat risk**: the previous action is in the observation; demo noise and DAgger are the mitigations, not a proof.
- **MJX ≠ CPU physics in the grip.** Any GPU-trained policy still has to be re-checked in the CPU env before a result
  is claimed (same obs/action layout).
- **KL anchor and warm-up lengths are first guesses**; if PPO erodes the BC grip, raise `--kl-coef` or
  `--kl-decay-frac`, or lower `--lr`.
- **Frozen normalizer**: protects the BC actor, but PPO cannot adapt it to states the demos never visited (floored std
  bounds the damage).
- **Throughput unknown on T4** for the teacher-in-the-loop collection and the custom PPO loop; the PPO phases are
  wall-clock bounded, the collection stages are count bounded (watch `stages.json`).
- Condition A is not cloned (see design 2), so A results are transfer numbers.

## v0.3 — PPO on MJX (GPU-batched), state-only actor + privileged critic

> **Status: one GPU run made (Kaggle T4; results and the eval-mismatch diagnosis are in the v0.4 section above):
> 0/10 success in every condition.** The rest of this section describes the v0.3 code as built; its final-eval design
> was fixed in v0.4 (`hera/mjx/train.py` now scores the final AND each phase's policy, det + stochastic, with brax's
> Evaluator).

### What v0.3 adds

| piece | where | notes |
|---|---|---|
| MJX scene | `hera/mjx/model.py` | the exact v0.2 scene (`hera.envs.scene.build_spec`) with MJX collision simplifications applied (listed below and in `SIMPLIFICATIONS`) |
| MJX env (Brax `Env`) | `hera/mjx/env.py` | conditions **A** (pinned), **C** (free + left-arm grip), **C+randomized**; 14-dim Cartesian-delta action → batched damped-least-squares IK in JAX → Menagerie joint servos; same safety interventions (workspace box, 4 cm leash, 6 cm tool separation) and terminations; same cleanliness grid rule (force window + tangential speed + sponge footprint); same 3-term reward + safety penalty; same v0.2 success definition |
| observations | | `state` (actor) = proprioception 58 + contact 12 = **70** real-sensor numbers; `privileged_state` (critic only) = state + v0.2 privileged vector (37) + 10 extras = 117 |
| parity harness | `hera/mjx/parity.py`, `scripts/mjx_parity.py` | CPU env vs MJX env from the identical reset state, v0.2 scripted controller run closed-loop in both |
| trainer | `hera/mjx/train.py`, `scripts/train_mjx.py` | Brax PPO (`policy_obs_key="state"`, `value_obs_key="privileged_state"`), curriculum **A → C → C+rand**, each phase warm-starting normalizer + policy + value from the previous one |
| Kaggle notebook | `notebooks/hera_ppo_mjx.ipynb` (generated by `scripts/make_kaggle_notebook.py`) | pinned installs, clones this repo at a pinned commit, prints the GPU, runs the curriculum, saves to `/kaggle/working/hera_v03`; falls back to a short CPU smoke if GPU JAX fails |
| tests | `tests/test_mjx.py` | shapes, collision simplifications, reward/cleanliness sanity, condition-A parity (C parity opt-in: `HERA_MJX_PARITY_C=1`) |

Install the optional stack with `pip install -r requirements-mjx.txt` (tested pins: jax 0.12.1, mujoco/mujoco-mjx 4.1.0,
brax 0.14.2, flax 0.12.12). Brax 0.14.2 still calls `jax.device_put_replicated`, which JAX ≥ 0.10 removed;
`hera/mjx/compat.py` adds a shim automatically (single-device path tested; multi-GPU pmap path untested).

### Training setup

- **Reward used for learning** = v0.2's 3-term reward + safety penalty + dense shaping (`Shaping` in `env.py`):
  potential-based reach terms for each arm (Φ(s′) − Φ(s), so hovering earns nothing), small per-step bonuses for a
  two-pad grasp and for sponge force inside the cleaning window (only while coverage < 90 %), a potential for lifting
  the tool clear after coverage is reached, and a small per-step bonus while the full success condition holds. All
  shaping weights are written to `run_config.json`; every term is logged per eval in `metrics.csv`.
- **Evaluation uses the unchanged v0.2 success metric**: coverage ≥ 90 % AND plate within tolerance the whole
  episode AND no safety violation AND both arms in a valid final state, read at the end of a full episode;
  deterministic policy, shaping off. "Success at any step" is reported separately and is not the headline number.
- **Budget**: default 2048 envs, episode 600 steps, per-phase wall-clock budgets **30 / 65 / 45 min** (A / C / C+rand).
  A short throughput benchmark at the start of each phase sets `num_timesteps` from measured env steps/s; a time
  guard stops a phase that overruns by > 5 % and keeps its latest params. Intended total ≤ 3.5 h on one T4 / P100
  including installs, compiles and evals (an estimate; never measured on a GPU).
- **Outputs** (`--out`, `/kaggle/working/hera_v03` in the notebook): `metrics.csv`, `run_config.json`,
  `<phase>/params_<step>.pkl` checkpoints (+ Brax/orbax checkpoints when available), `eval_<phase>.json`,
  `final_eval.{json,md}` (final policy × A, C, C+rand × 10 seeds), `eval_rollouts.npz`, and an optional mp4
  (`MUJOCO_GL=egl`; the MJX rollout is replayed in the CPU model for rendering).

```bash
pip install -r requirements-mjx.txt && pip install -e .
python scripts/mjx_parity.py                                     # -> results/v0.3_mjx_parity.json
python scripts/train_mjx.py --smoke --out /tmp/hera_smoke        # CPU, tiny, proves the pipeline only
python scripts/train_mjx.py --out runs/hera_v03                  # GPU: 2048 envs, 30/65/45 min
python scripts/make_kaggle_notebook.py --commit <sha>            # regenerate the notebook with a new pin
```

On Kaggle: upload/open `notebooks/hera_ppo_mjx.ipynb`, set Accelerator = GPU (T4 or P100) and Internet = On,
then *Save & Run All (Commit)*.

### MJX simplifications (physics differs from the CPU env)

MJX's JAX backend has no box–cylinder collider and is slow with mesh pairs, so the MJX scene uses only explicit
primitive contact pairs:

1. No implicit (contype/conaffinity) collisions; explicit pairs only: plate–table, sponge–plate, sponge–table, left pads–lip.
2. All mesh geoms (ALOHA links, table) removed; masses/inertias unchanged (explicit inertials). Rendering uses the CPU model.
3. Menagerie fingertip spheres removed; the left gripper touches the plate only through its pads.
4. Robot links don't physically touch the plate or table (only pads and sponge do).
5. Arm–arm collision is *detected* with sphere proxies fitted to the collision meshes (conservative) and terminates the
   episode (`arm_collision`), as in v0.2; arms never push each other.
6. Table box → plane at table-top height for plate/sponge support.
7. Sponge box collides through 2 capsules (radius = half thickness); the cleaning footprint test is unchanged.
8. Pyramidal cone (was elliptic), condim 3 everywhere (pads were 4), fewer solver iterations.
9. Pad–lip box–box pairs culled to the nearest `max_geom_pairs`; contacts per pair type capped.
10. Force/contact features come from pyramidal efc forces and MJX's fixed contact slots, so contact counts differ from CPU.

### Parity (CPU MuJoCo vs MJX, `results/v0.3_mjx_parity.json`)

Same reset state in both backends, v0.2 scripted controller closed loop. Tolerances (not bit-exact): initial
observation |diff| < 1e-4; coverage monotonic and clean-reward sign consistent with coverage; final coverage within
5 points; max plate drift within 10 mm; scripted success must agree.

| cond | seed | CPU cov / succ / drift mm | MJX cov / succ / drift mm | MJX violation | init obs max diff | all checks |
|---|---|---|---|---|---|---|
| A | 0 | 98.8 % / True / 0.9 | 98.8 % / True / 1.1 | — | 1.7e-07 | pass |
| A | 1 | 100.0 % / True / 0.9 | 98.8 % / True / 1.1 | — | 1.3e-07 | pass |
| A | 2 | 100.0 % / True / 0.9 | 100.0 % / True / 0.9 | — | 3.0e-07 | pass |
| C | 0 | 98.8 % / True / 8.6 | 100.0 % / True / 10.0 | — | 1.7e-07 | pass |
| C | 1 | 98.8 % / True / 8.2 | 95.2 % / True / 9.2 | — | 1.3e-07 | pass |
| C | 2 | 100.0 % / True / 8.9 | 98.8 % / True / 9.5 | — | 3.0e-07 | pass |
| C_rand | 0 | 100.0 % / True / 8.6 | 100.0 % / True / 7.0 | — | 1.8e-07 | pass |
| C_rand | 1 | 100.0 % / True / 6.5 | 100.0 % / True / 5.9 | — | 2.0e-07 | pass |
| C_rand | 2 | 95.5 % / True / 8.1 | 94.0 % / True / 7.0 | — | 1.8e-07 | pass |

**Reading it honestly:** all 9 runs pass every check with the current code: initial observations agree to ~1e-7,
the scripted controller succeeds in both backends, coverage is within 4 points and drift within 2 mm. This is a narrow
test: 3 seeds per condition, one controller (tuned on CPU physics), on-distribution states. A learning policy will
visit states the scripted controller never does (links sweeping through the plate, which the MJX scene does not
collide; hard presses; odd grasps), where the simplified contacts can diverge. An earlier iteration of the MJX env
failed 2 of 3 condition-C seeds (MJX `force_limit` / `arm_collision`) before the port was fixed, which shows how
sensitive the grip is. So any GPU-trained policy should be re-evaluated in the CPU env before a result is claimed
(same action/obs layout, so this is cheap to do).

### CPU smoke run (no learning claims)

`python scripts/train_mjx.py --smoke --out /tmp/hera_smoke` on this CPU box (aarch64, 2 cores, 8 GB, jax CPU):
8 envs, 40-step episodes, 320 env steps and one PPO update per phase, 32×32 networks, 2 eval seeds. It runs the
full path: throughput benchmark → Brax PPO with the asymmetric critic → pickled + orbax checkpoints → per-phase
eval → warm start into the next phase → final eval on A, C, C+rand → `final_eval.md` → mp4 replay.

| phase | wall time | of which | raw env steps/s (8 envs, CPU) |
|---|---|---|---|
| A | 5.2 min | almost all JIT compilation | 417 |
| C (warm start from A) | 5.1 min | " | 426 |
| C+rand (warm start from C) | 5.2 min | " | 425 |
| final eval (3 conditions) + total | 18.2 min total | | |

All evals are 0 / 2 success with 0 % coverage (9.9 % on C+rand, which is its randomised initial dirt): exactly what an
untrained policy should score. **This proves the pipeline runs end to end; it says nothing about learning.** The
mp4 replay works with offscreen GL (`source scripts/egl_env.sh`); without GL the run logs "rendering skipped" and
carries on. Peak RSS was ~3.8 GB; JIT caches are cleared between phases (without that the 3-phase CPU smoke ran out
of memory on 8 GB).

### Honest gaps (v0.3)

- **One GPU run, no success** (v0.4 section). Its final eval scored only the last curriculum policy (fixed in v0.4).
- MJX physics ≠ CPU physics in the grip (see parity). Sim-to-sim transfer back to the CPU env is untested.
- Shaping weights are first guesses, not tuned; PPO hyperparameters are Playground-style defaults.
- Multi-GPU (T4 ×2) is not used: `--max-devices 1`; the pmap path with the compat shim is untested.
- The vision / multimodal variants remain untrained (no batched renderer wired up).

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
  mjx/model.py             v0.3 MJX scene: v0.2 scene + documented collision simplifications
  mjx/env.py               v0.3 MJX env (Brax Env): IK, safety, cleanliness, reward, shaping, v0.2 success
  mjx/parity.py            CPU vs MJX closed-loop parity harness
  mjx/train.py             Brax PPO curriculum, eval (v0.2 metric), checkpoints, metrics.csv, mp4 replay
  mjx/compat.py            jax>=0.10 shim for brax 0.14.2 (device_put_replicated)
  mjx/evaluation.py        v0.4 eval: brax's own Evaluator, per episode, det + stochastic, v0.2 metric
  mjx/teacher.py           v0.4 JAX port of the v0.2 scripted controller (privileged teacher, vmappable)
  mjx/bcppo.py             v0.4 demos, BC, DAgger, PPO fine-tune (critic warm-up + decaying KL to BC)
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
  train_mjx.md             v0.2-era design note for the MJX port (implemented in v0.3, see hera/mjx/)
  train_mjx.py             v0.3 Brax PPO curriculum on MJX (GPU; --smoke for a tiny CPU run)
  mjx_parity.py            CPU vs MJX parity -> results/v0.3_mjx_parity.json
  make_kaggle_notebook.py  generates notebooks/hera_v04_bc_ppo.ipynb (--version v04) / hera_ppo_mjx.ipynb (v03)
  train_bc_ppo.py          v0.4 pipeline: demos -> BC (+DAgger) -> eval -> PPO fine-tune -> final eval -> mp4
  diag_eval_parity.py      v0.4 eval-harness diagnosis -> results/v0.4_eval_parity_diag.json
  teacher_parity.py        v0.4 JAX teacher vs numpy controller -> results/v0.4_teacher_parity.json
  egl_env.sh               headless rendering helper (user-space Mesa)
configs/                   default.json (full) + per-curriculum and per-condition overrides
results/                   v0.1_baseline.json (frozen) + v0.2_conditions.{json,md,png} + v0.3_mjx_parity.json
                           + v0.4_eval_parity_diag.json, v0.4_teacher_parity.json, v0.4_demo_check_cpu.json
notebooks/                 hera_v04_bc_ppo.ipynb (v0.4 experiment C) + hera_ppo_mjx.ipynb (v0.3 curriculum)
tests/                     test_env.py (v0.1 suite, updated) + test_v02.py + test_mjx.py + test_eval_parity.py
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
