"""HERA: Household Embodied Reinforcement-learning Arena."""
import gymnasium as gym

from hera.config import HERAConfig

ENV_ID = "HERA-DualArm-PlateClean-v0"

if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="hera.envs.plate_clean_env:HERADualArmPlateCleanEnv")

__all__ = ["ENV_ID", "HERAConfig"]
__version__ = "0.1.0"
