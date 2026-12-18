"""The flat actor 'state' vector the learned policies read on the CPU env.

Layout: proprioception (58) | contact (12) [| plate_pose (5 or 8) when the env has cfg.plate_pose_obs on].
Indices 0-69 are identical with the flag on or off, so the gripper std-floor dims (24, 25) and the
previous-action dims (44-57) keep their meaning.
"""
from __future__ import annotations

import numpy as np

BASE_DIM = 70
PREV_A = slice(44, 58)


def actor_state(obs) -> np.ndarray:
    parts = [obs["proprioception"], obs["contact"]]
    if "plate_pose" in obs:
        parts.append(obs["plate_pose"])
    return np.concatenate(parts).astype(np.float32)


def plate_pose_overrides(obs_dim: int) -> dict:
    """Env config overrides that produce an actor state of obs_dim dims (70 = flag off, 75 = pose, 78 = pose+vel)."""
    if obs_dim == BASE_DIM:
        return {}
    if obs_dim == BASE_DIM + 5:
        return dict(plate_pose_obs=True)
    if obs_dim == BASE_DIM + 8:
        return dict(plate_pose_obs=True, plate_pose_vel=True)
    raise ValueError(f"unknown actor obs dim {obs_dim}")


def obs_spec(obs_dim: int = BASE_DIM):
    """Shape-only stand-in for the MJX env (make_networks / fit_normalizer read observation_size, action_size)."""
    class _Spec:
        observation_size = {"state": (obs_dim,), "privileged_state": (117,)}
        action_size = 14
    return _Spec()
