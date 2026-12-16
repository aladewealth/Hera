"""v0.2 tests: stabilisation conditions, rim grasp, final-state check, 90 % as an evaluation-only threshold."""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import hera
from hera.config import HERAConfig
from hera.controllers.stabilizer import BimanualScriptedController

ROOT = Path(__file__).resolve().parents[1]


def make_cond(name, **kw):
    return gym.make(hera.ENV_ID, config=str(ROOT / f"configs/condition_{name}.json"), **kw)


def run(env, seed=0, until=None, **ckw):
    env.reset(seed=seed)
    ctl = BimanualScriptedController(env, **ckw)
    info, trace = None, []
    for _ in range(env.unwrapped.cfg.max_episode_steps):
        _, _, term, trunc, info = env.step(ctl.act())
        trace.append((ctl.left_phase, ctl.right_phase, info["grasped"]))
        if term or trunc or ctl.finished or (until and until(ctl, info)):
            break
    return ctl, info, trace


@pytest.mark.parametrize("name,curriculum,role,weld", [("A", "plate_fixed", "park", 1), ("B", "plate_free", "park", 0),
                                                      ("C", "plate_free", "grip", 0),
                                                      ("C_randomized", "plate_randomized", "grip", 0)])
def test_conditions_load(name, curriculum, role, weld):
    env = make_cond(name)
    obs, info = env.reset(seed=0)
    u = env.unwrapped
    assert u.cfg.curriculum == curriculum and u.cfg.left_role == role
    assert u.data.eq_active[u.ids.plate_eq] == weld
    assert env.observation_space.contains(obs)
    # v0.2 conditions start with the left arm parked away from the plate
    left = u.data.site_xpos[u.ids.ee_sites[0]]
    assert np.linalg.norm(left - np.array(u.cfg.left_park_pos)) < 0.03
    assert len(u.ids.plate_geoms) == 1 + u.cfg.lip_segments          # disk + graspable rim lip


def test_condition_alone_picks_curriculum_and_bad_combos_raise():
    assert HERAConfig.from_any(condition="A").curriculum == "plate_fixed"
    assert HERAConfig.from_any(condition="C").curriculum == "plate_free"
    assert HERAConfig.from_any(condition="C", curriculum="plate_randomized").curriculum == "plate_randomized"
    with pytest.raises(AssertionError):
        HERAConfig.from_any(condition="A", curriculum="plate_free")
    with pytest.raises(ValueError):
        HERAConfig.from_any({"condition": "C", "curriculum": "plate_fixed"})


def test_legacy_controller_rejected_for_old_curricula():
    env = gym.make(hera.ENV_ID, curriculum="plate_free")
    env.reset(seed=0)
    with pytest.raises(ValueError):
        BimanualScriptedController(env)


def test_grasp_established_and_held_then_released():
    env = make_cond("C")
    ctl, info, trace = run(env, seed=0)
    u = env.unwrapped
    assert ctl.grasp_established, "both fingers must press the lip with >= grasp_min_force"
    hold = [g for lp, rp, g in trace if lp == "hold" and rp == "raster"]
    assert len(hold) > 100 and all(hold), "grasp must hold through the whole wipe"
    assert ctl.grasp_lost_steps == 0
    # released at the end: no finger contact, left arm back at its park pose
    assert not info["grasped"] and info["gripper_normal_force"] == 0.0
    assert np.linalg.norm(u.data.site_xpos[u.ids.ee_sites[0]] - np.array(u.cfg.left_park_pos)) < 0.01


def test_grasp_force_per_finger_during_hold():
    env = make_cond("C")
    ctl, info, _ = run(env, seed=1, until=lambda c, i: c.right_phase == "raster" and c.raster_steps > 30)
    g = env.unwrapped.grasp_state()
    assert g["grasped"] and np.all(g["finger_force"] >= env.unwrapped.cfg.grasp_min_force)


def test_condition_C_full_episode_safe_and_successful():
    env = make_cond("C")
    ctl, info, _ = run(env, seed=2)
    assert ctl.finished and not ctl.raster_aborted
    assert info["safety_violation"] == ""
    assert info["coverage"] >= 0.9 and info["max_plate_deviation"] < 1.0
    assert info["final_state_ok"] and info["is_success"]


def test_final_state_check():
    env = make_cond("C")
    env.reset(seed=0)
    ok, reasons = env.unwrapped.final_state_check()
    assert not ok and "right_tool_low" in reasons                  # right sponge starts just above the plate
    # mid-grasp: left fingers are on the plate -> not a valid final state, so no success even at high coverage
    ctl, info, _ = run(env, seed=0, until=lambda c, i: c.left_phase == "hold")
    ok, reasons = env.unwrapped.final_state_check()
    assert not ok and "robot_touching_plate" in reasons and "left_tool_low" in reasons
    env.unwrapped.c[:] = 1.0                                        # even a fully clean plate can't succeed now
    assert not env.unwrapped._success("")


def test_success_threshold_is_evaluation_only():
    """The controller never reads coverage: changing the success threshold must not change a single action."""
    out = []
    for thr in (0.9, 0.5):
        env = make_cond("C", success_coverage=thr)
        env.reset(seed=3)
        ctl = BimanualScriptedController(env)
        acts = []
        for _ in range(env.unwrapped.cfg.max_episode_steps):
            a = ctl.act()
            acts.append(a)
            _, _, term, trunc, _ = env.step(a)
            if term or trunc or ctl.finished:
                break
        out.append(np.array(acts))
    assert out[0].shape == out[1].shape
    np.testing.assert_array_equal(out[0], out[1])


def test_condition_B_left_arm_stays_parked_and_plate_escapes():
    env = make_cond("B")
    ctl, info, trace = run(env, seed=0)
    u = env.unwrapped
    assert not any(g for _, _, g in trace)                          # nobody ever grasps the plate
    assert np.linalg.norm(u.data.site_xpos[u.ids.ee_sites[0]] - np.array(u.cfg.left_park_pos)) < 0.01
    assert info["max_plate_disp_pos"] > u.cfg.stability_pos_tol and not info["is_success"]


def test_v01_baseline_is_frozen():
    b = json.loads((ROOT / "results/v0.1_baseline.json").read_text())
    r = b["results"]
    assert b["commit"] == "6411361" and r["plate_free"]["success"] == "0/10"
    assert r["plate_fixed_full_sweep"]["mean_coverage"] == 1.0 and r["plate_randomized"]["success"] == "5/10"


def test_showcase_style_is_visual_only():
    """Showcase visuals add geoms/lights/materials but must not change physics or the basic training path."""
    basic, show = make_cond("C"), make_cond("C", visual_style="showcase")
    ob, _ = basic.reset(seed=4)
    os_, _ = show.reset(seed=4)
    assert basic.unwrapped.cfg.visual_style == "basic" and basic.unwrapped._grime is None
    assert show.unwrapped._grime is not None and show.unwrapped.model.ngeom > basic.unwrapped.model.ngeom
    cb, cs = BimanualScriptedController(basic), BimanualScriptedController(show)
    for _ in range(150):
        rb, rs = basic.step(cb.act()), show.step(cs.act())
        np.testing.assert_allclose(rb[0]["proprioception"], rs[0]["proprioception"], atol=1e-9)
        np.testing.assert_allclose(rb[4]["privileged"], rs[4]["privileged"], atol=1e-9)
    assert basic.unwrapped.cfg.image_size == 96 and basic.unwrapped.cfg.vision_camera == "hera_view"
