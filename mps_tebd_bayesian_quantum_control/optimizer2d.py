"""Multi-parameter Bayesian optimization loop (v2).

The v1 loop (optimizer.py) tunes one scalar. This module tunes a
parameter vector, at minimum (J multiplier, transverse field h),
with the same discipline as v1:

- the random-search baseline shares the GP run's opening points;
- the shuffled-history negative control deranges the energies
  across the parameter vectors, so every energy is paired with a
  different point;
- the objective is a plain callable from parameter vector to
  final energy, so the loop does not care which simulator (or
  noise level) produced it.

Points are represented as tuples of floats, JSON-friendly.
"""

import numpy as np

from .gp import GaussianProcessND
from .optimizer import derangement, evaluations_to_band  # noqa: F401


def _draw_points(rng, bounds, count):
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    pts = rng.uniform(lo, hi, size=(count, len(bounds)))
    return [tuple(float(v) for v in p) for p in pts]


def random_search_nd(objective, bounds, budget, seed, init_points=None):
    """Baseline: evaluate the objective at random points in bounds.

    init_points: optional fixed opening points, shared with the GP
    run (see random_search in optimizer.py for why sharing matters).
    Returns (energies, points).
    """
    rng = np.random.default_rng(seed)
    if init_points is None:
        points = _draw_points(rng, bounds, budget)
    else:
        rest = _draw_points(rng, bounds, max(0, budget - len(init_points)))
        points = [tuple(float(v) for v in p) for p in init_points] + rest
    return [float(objective(p)) for p in points], points


def run_optimization_nd(objective, bounds, budget=30, n_init=6, seed=0,
                        xi=0.01, shuffle_history=False, init_points=None,
                        grid_per_dim=41):
    """Run the five-phase loop over a parameter vector.

    objective: callable taking a point (tuple of floats), returning
    final energy. shuffle_history: negative-control mode, as in v1.
    Returns a list of per-evaluation records with "point",
    "final_energy", "phase", and "ei" fields.
    """
    rng = np.random.default_rng(seed)
    if init_points is None:
        init_points = _draw_points(rng, bounds, n_init)
    history = []
    for p in init_points:
        history.append({
            "point": tuple(float(v) for v in p),
            "final_energy": float(objective(p)),
            "phase": "random_init",
            "ei": None,
        })
    while len(history) < budget:
        xs = np.array([h["point"] for h in history])
        energies = np.array([h["final_energy"] for h in history])
        if shuffle_history:
            energies = energies[derangement(rng, len(energies))]
        gp = GaussianProcessND().fit(xs, energies, bounds)
        point, ei_at, _ = gp.max_expected_improvement(
            grid_per_dim=grid_per_dim, xi=xi
        )
        point = tuple(float(v) for v in point)
        history.append({
            "point": point,
            "final_energy": float(objective(point)),
            "phase": "ei_guided",
            "ei": float(ei_at),
        })
    return history


def history_as_band_records(history):
    """Adapt ND records to the shape evaluations_to_band expects."""
    return [{"final_energy": h["final_energy"]} for h in history]
