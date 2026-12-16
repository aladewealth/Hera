import gymnasium as gym
import numpy as np
import pytest

import hera
from hera.controllers.scripted import ScriptedWiper


def make(**kw):
    kw.setdefault("observation_mode", "state")
    return gym.make(hera.ENV_ID, **kw)


@pytest.mark.parametrize("curriculum", ["plate_fixed", "plate_free", "plate_randomized"])
def test_spaces_match_observations(curriculum):
    env = make(curriculum=curriculum)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(5):
        a = env.action_space.sample()
        assert env.action_space.contains(a)
        obs, *_ = env.step(a)
        assert env.observation_space.contains(obs)
    u = env.unwrapped
    assert env.action_space.shape == (14,)
    # proprio dim is derived from the model: 2*12 joint pos/vel + 2 grippers + 2*(3+6) EE pose + 14 prev action
    assert u.proprio_dim == 2 * u.n_arm_joints + u.n_grippers + u.ee_pose_dim + u.action_dim == 58
    assert obs["proprioception"].shape == (u.proprio_dim,)
    assert obs["contact"].shape == (12,)
    assert info["privileged"].shape == (u.privileged_dim,)


def test_state_actor_obs_has_no_privileged_keys():
    env = make()
    obs, info = env.reset(seed=0)
    assert set(obs) == {"proprioception", "contact"}
    assert "privileged" in info and "cleanliness" in info


def test_reset_determinism_with_seed():
    for curriculum in ("plate_fixed", "plate_randomized"):
        e1, e2 = make(curriculum=curriculum), make(curriculum=curriculum)
        o1, i1 = e1.reset(seed=123)
        o2, i2 = e2.reset(seed=123)
        for k in o1:
            np.testing.assert_array_equal(o1[k], o2[k])
        np.testing.assert_array_equal(i1["privileged"], i2["privileged"])
        rng = np.random.default_rng(0)
        for _ in range(10):
            a = rng.uniform(-1, 1, 14).astype(np.float32)
            s1, s2 = e1.step(a), e2.step(a)
            np.testing.assert_allclose(s1[0]["proprioception"], s2[0]["proprioception"])
            assert s1[1] == s2[1]
    # different seeds randomise the plate in plate_randomized
    e = make(curriculum="plate_randomized")
    pa = e.reset(seed=1)[1]["privileged"][:7]
    pb = e.reset(seed=2)[1]["privileged"][:7]
    assert not np.allclose(pa, pb)


def test_step_returns_5_tuple():
    env = make()
    env.reset(seed=0)
    out = env.step(env.action_space.sample())
    assert len(out) == 5
    obs, rew, term, trunc, info = out
    assert isinstance(rew, float) and isinstance(term, bool) and isinstance(trunc, bool) and isinstance(info, dict)
    assert set(info["reward_terms"]) == {"clean", "stability", "energy", "safety"}


def test_truncation_at_max_steps():
    env = make(max_episode_steps=7)
    env.reset(seed=0)
    for t in range(7):
        _, _, term, trunc, _ = env.step(np.zeros(14, np.float32))
    assert trunc and not term


def test_cleanliness_monotonic_and_rewarded():
    env = make(terminate_on_success=False)
    env.reset(seed=0)
    expert = ScriptedWiper(env, track_plate=False)
    prev = env.unwrapped.c.copy()
    clean_reward = 0.0
    for _ in range(200):
        _, _, term, trunc, info = env.step(expert.act())
        c = info["cleanliness"]
        assert np.all(c >= prev - 1e-12) and np.all((c >= 0) & (c <= 1))
        clean_reward += info["reward_terms"]["clean"]
        prev = c
        if term or trunc or expert.done:
            break
    assert info["coverage"] > 0.5
    assert clean_reward == pytest.approx(env.unwrapped.cfg.w_clean * info["coverage"], rel=1e-6)


def test_cells_recolor_with_cleaning():
    env = make(terminate_on_success=False)
    env.reset(seed=0)
    u = env.unwrapped
    rgba0 = u.model.geom_rgba[u.ids.cell_geoms].copy()
    expert = ScriptedWiper(env, track_plate=False)
    for _ in range(80):
        env.step(expert.act())
    changed = np.any(u.model.geom_rgba[u.ids.cell_geoms] != rgba0, axis=1)
    np.testing.assert_array_equal(changed, u.c > 0)


def test_scripted_wiper_reaches_90_percent_plate_fixed():
    # legacy v0.1 expert: it stops mid-plate, so the v0.2 final-state clause is switched off for this check
    env = make(curriculum="plate_fixed", require_final_state=False)
    env.reset(seed=0)
    expert = ScriptedWiper(env, track_plate=False)
    for _ in range(500):
        _, _, term, trunc, info = env.step(expert.act())
        if term or trunc:
            break
    assert info["is_success"] and info["coverage"] >= 0.9 and info["safety_violation"] == ""


def test_safety_force_limit_terminates():
    env = make(force_limit=2.0, clean_force_window=(0.5, 1.5))   # tiny limit: pressing the plate must trip it
    env.reset(seed=0)
    a = np.zeros(14, np.float32)
    a[9] = -1.0                                                     # right arm straight down into the plate
    for _ in range(100):
        _, rew, term, trunc, info = env.step(a)
        if term:
            break
    assert term and info["safety_violation"] == "force_limit"
    assert info["reward_terms"]["safety"] == -env.unwrapped.cfg.safety_penalty


def _drive_tools_together(env, steps=200):
    u = env.unwrapped
    for _ in range(steps):
        pl, pr = (u.data.site_xpos[s].copy() for s in u.ids.ee_sites)
        mid = (pl + pr) / 2
        a = np.zeros(14, np.float32)
        a[0:3] = np.clip((mid - pl) / 0.01, -1, 1)
        a[7:10] = np.clip((mid - pr) / 0.01, -1, 1)
        _, _, term, _, info = env.step(a)
        if term:
            return True, info
    return False, info


def test_safety_arm_collision_terminates():
    env = make(min_tool_separation=0.0)                              # intervention off: the termination must fire
    env.reset(seed=0)
    term, info = _drive_tools_together(env)
    assert term and info["safety_violation"] in ("arm_collision", "force_limit")


def test_tool_separation_intervention_prevents_collision():
    env = make(min_tool_separation=0.25)                             # wide enough to keep the housings apart
    env.reset(seed=0)
    term, info = _drive_tools_together(env, steps=120)
    assert not term and info["safety_interventions"] > 0
    u = env.unwrapped
    (pl, _), (pr, _) = u.targets
    assert np.linalg.norm(pl[:2] - pr[:2]) >= 0.25 - 1e-9


def test_workspace_clamp_is_an_intervention_not_a_termination():
    env = make()
    env.reset(seed=0)
    a = np.zeros(14, np.float32)
    a[2] = a[9] = 1.0                                                # both arms straight up, past workspace z max
    for _ in range(60):
        _, _, term, _, info = env.step(a)
        assert not term
    u = env.unwrapped
    assert info["safety_interventions"] > 0
    for p, _ in u.targets:
        assert p[2] <= u.cfg.workspace_hi[2] + 1e-9


def test_plate_free_vs_fixed_weld():
    for mode, active in (("plate_fixed", 1), ("plate_free", 0), ("plate_randomized", 0)):
        env = make(curriculum=mode)
        env.reset(seed=0)
        assert env.unwrapped.data.eq_active[env.unwrapped.ids.plate_eq] == active


def test_vector_env_runs():
    envs = gym.vector.SyncVectorEnv([lambda: make() for _ in range(2)])
    obs, info = envs.reset(seed=0)
    assert obs["proprioception"].shape == (2, 58)
    obs, r, te, tr, info = envs.step(envs.action_space.sample())
    assert info["privileged"].shape == (2, envs.envs[0].unwrapped.privileged_dim)


def test_multimodal_vision_obs_if_gl_available():
    try:
        env = make(observation_mode="multimodal")
        obs, _ = env.reset(seed=0)
    except Exception as exc:  # no offscreen GL on this machine
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    assert env.observation_space.contains(obs)
    assert obs["vision"].shape == (96, 96, 3) and obs["vision"].dtype == np.uint8
