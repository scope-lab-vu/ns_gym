"""SURF: Surprise -> smooth -> forget -> refit, with a CVaR-CEM planner.

``SURFDiscrete`` targets ns_gym FrozenLake and Bridge; ``SURFContinuous``
targets continuous-control envs such as MuJoCo Ant.
"""
from .surf_discrete import SURFDiscrete
from .surf_continuous import SURFContinuous, ant_reward, ant_termination

__all__ = ["SURFDiscrete", "SURFContinuous", "ant_reward", "ant_termination"]
