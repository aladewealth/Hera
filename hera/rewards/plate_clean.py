"""HERA v0 reward: 3 terms + safety termination penalty. Weights come from HERAConfig."""
from __future__ import annotations

import numpy as np


def plate_deviation(cfg, pos_xy, pos_xy0, yaw, yaw0, tilt) -> float:
    """Plate instability in [0, 1]: 0 = at its reset pose, 1 = at/over tolerance."""
    dyaw = abs((yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi)
    dev = max(np.linalg.norm(pos_xy - pos_xy0) / cfg.stability_pos_tol, max(dyaw, tilt) / cfg.stability_rot_tol)
    return float(min(dev, 1.0))


def compute_reward(cfg, coverage_prev, coverage, deviation, action, safety_violation: bool):
    terms = {
        "clean": cfg.w_clean * (coverage - coverage_prev),         # progress, not level: no reward for re-scrubbing
        "stability": -cfg.w_stability * deviation,
        "energy": -cfg.w_energy * float(np.mean(np.square(action))),
        "safety": -cfg.safety_penalty if safety_violation else 0.0,
    }
    return float(sum(terms.values())), terms
