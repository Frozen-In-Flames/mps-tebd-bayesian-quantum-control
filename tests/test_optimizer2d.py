"""Tests for the multi-parameter optimization loop (v2).

Runs real TEBD evaluations at N=8 with the fixed target
Hamiltonian (target J multiplier 1.0, target h 1.0), so the
landscape varies in both parameters. Small budget: the recorded
headline screen lives in results/headline2d_run.json.
"""

import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.optimizer import evaluations_to_band
from mps_tebd_bayesian_quantum_control.optimizer2d import (
    history_as_band_records,
    random_search_nd,
    run_optimization_nd,
)
from mps_tebd_bayesian_quantum_control.tebd import run_experiment

BOUNDS = [(0.2, 3.0), (0.2, 2.0)]
BUDGET = 12
N_INIT = 4
SEED = 1


def make_objective():
    def objective(point):
        return run_experiment(
            float(point[0]), h_field=float(point[1]), n=8, chi_max=16,
            total_time=1.0, dt=0.05, target_j_multiplier=1.0,
            target_h_field=1.0,
        )["final_energy"]

    return objective


def shared_init():
    rng = np.random.default_rng(SEED)
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    return [
        tuple(float(v) for v in p)
        for p in rng.uniform(lo, hi, size=(N_INIT, 2))
    ]


class TestOptimizer2D(unittest.TestCase):
    def test_histories_have_budget_length_and_shared_opening(self):
        objective = make_objective()
        init_points = shared_init()
        gp_history = run_optimization_nd(
            objective, BOUNDS, budget=BUDGET, n_init=N_INIT, seed=SEED,
            init_points=init_points, grid_per_dim=15,
        )
        rand_energies, rand_points = random_search_nd(
            objective, BOUNDS, BUDGET, seed=SEED + 1000,
            init_points=init_points,
        )
        self.assertEqual(len(gp_history), BUDGET)
        self.assertEqual(len(rand_points), BUDGET)
        # The baseline shares the GP run's opening points exactly.
        self.assertEqual(
            [h["point"] for h in gp_history[:N_INIT]],
            [tuple(p) for p in init_points],
        )
        self.assertEqual(
            [tuple(p) for p in rand_points[:N_INIT]],
            [tuple(p) for p in init_points],
        )
        self.assertEqual(
            [h["final_energy"] for h in gp_history[:N_INIT]],
            rand_energies[:N_INIT],
        )

    def test_gp_finds_lower_energy_than_opening(self):
        objective = make_objective()
        init_points = shared_init()
        gp_history = run_optimization_nd(
            objective, BOUNDS, budget=BUDGET, n_init=N_INIT, seed=SEED,
            init_points=init_points, grid_per_dim=15,
        )
        opening_best = min(h["final_energy"] for h in gp_history[:N_INIT])
        gp_best = min(h["final_energy"] for h in gp_history)
        self.assertLess(gp_best, opening_best)

    def test_shuffled_history_control_runs_and_records(self):
        objective = make_objective()
        init_points = shared_init()
        shuffled = run_optimization_nd(
            objective, BOUNDS, budget=BUDGET, n_init=N_INIT, seed=SEED,
            shuffle_history=True, init_points=init_points,
            grid_per_dim=15,
        )
        self.assertEqual(len(shuffled), BUDGET)
        self.assertTrue(
            all(np.isfinite(h["final_energy"]) for h in shuffled)
        )
        # evaluations_to_band consumes the adapted records.
        band = min(h["final_energy"] for h in shuffled) - 1.0
        self.assertIsNone(
            evaluations_to_band(history_as_band_records(shuffled), band)
        )


if __name__ == "__main__":
    unittest.main()
