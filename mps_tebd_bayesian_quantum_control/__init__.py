"""MPS/TEBD Bayesian Quantum Control.

A classical simulation of a quantum system: an MPS/TEBD simulator of
a 1D transverse-field Ising spin chain, closed in a Gaussian Process /
Expected Improvement loop that tunes the J-coupling multiplier to
minimize the final energy of the time-evolved state.
"""

from .gp import GaussianProcess, expected_improvement
from .mps import MPS
from .optimizer import evaluations_to_band, random_search, run_optimization
from .tebd import evolve, run_experiment, total_energy

__all__ = [
    "MPS",
    "GaussianProcess",
    "expected_improvement",
    "evolve",
    "run_experiment",
    "total_energy",
    "run_optimization",
    "random_search",
    "evaluations_to_band",
]

__version__ = "1.0.0"
