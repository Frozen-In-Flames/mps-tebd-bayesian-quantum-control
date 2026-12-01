"""MPS/TEBD Bayesian Quantum Control.

A classical simulation of a quantum system: an MPS/TEBD simulator of
a 1D transverse-field Ising spin chain, with Pauli noise channels
(dephasing and depolarizing) available through quantum
trajectories, closed in a Gaussian Process / Expected Improvement
loop that tunes a parameter vector (v1: the J-coupling multiplier;
v2: also the transverse field) to minimize the final energy of the
time-evolved state. An optional Qiskit backend (Aer verification
and an IBM Quantum submission path) lives in qiskit_backend.py
and needs the qiskit extra.
"""

from .gp import GaussianProcess, GaussianProcessND, expected_improvement
from .mps import MPS
from .optimizer import evaluations_to_band, random_search, run_optimization
from .optimizer2d import random_search_nd, run_optimization_nd
from .tebd import evolve, run_experiment, total_energy

__all__ = [
    "MPS",
    "GaussianProcess",
    "GaussianProcessND",
    "expected_improvement",
    "evolve",
    "run_experiment",
    "total_energy",
    "run_optimization",
    "random_search",
    "evaluations_to_band",
    "run_optimization_nd",
    "random_search_nd",
]

__version__ = "2.0.1"
