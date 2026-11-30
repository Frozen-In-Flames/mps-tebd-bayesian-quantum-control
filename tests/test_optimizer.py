"""Tests for the Bayesian optimization loop, including negative controls.

The optimizer tests run real TEBD evaluations at N=10, so they take
a minute or two. The headline comparison (N=20, budget 25) is recorded
in results/headline_run.json instead.

The GP run and the random baseline share the same random opening, so
differences in evaluations-to-band come from EI guidance, not from
one method drawing a luckier opening set. The band is tight (grid
optimum + 0.005): the optimum region is a few percent of the range,
so reaching it quickly is guidance, not luck.
"""

import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.gp import GaussianProcess
from mps_tebd_bayesian_quantum_control.optimizer import (
    derangement,
    evaluations_to_band,
    random_search,
    run_optimization,
)
from mps_tebd_bayesian_quantum_control.tebd import run_experiment

BOUNDS = (0.2, 3.0)
BAND = 0.005
SEED = 1
BUDGET = 15
N_INIT = 5


def make_objective(n=10, chi_max=16):
    def objective(j_multiplier):
        return run_experiment(
            j_multiplier, n=n, chi_max=chi_max, total_time=1.0, dt=0.05
        )["final_energy"]

    return objective


def shared_init(seed=SEED, n_init=N_INIT):
    rng = np.random.default_rng(seed)
    return [float(rng.uniform(BOUNDS[0], BOUNDS[1])) for _ in range(n_init)]


class TestDerangement(unittest.TestCase):
    def test_derangement_is_a_permutation_with_no_fixed_points(self):
        rng = np.random.default_rng(0)
        for n in (2, 5, 8):
            for _ in range(20):
                perm = derangement(rng, n)
                self.assertEqual(sorted(perm.tolist()), list(range(n)))
                self.assertTrue(np.all(perm != np.arange(n)))


class TestOptimizer(unittest.TestCase):
    def test_gp_beats_random_search_to_band(self):
        objective = make_objective()
        grid_js = np.linspace(BOUNDS[0], BOUNDS[1], 15)
        grid_e = [objective(float(j)) for j in grid_js]
        band_energy = min(grid_e) + BAND
        init_js = shared_init()
        gp_history = run_optimization(
            objective, bounds=BOUNDS, budget=BUDGET, n_init=N_INIT,
            seed=SEED, init_js=init_js,
        )
        random_energies, random_js = random_search(
            objective, BOUNDS, BUDGET, seed=SEED + 1000, init_js=init_js
        )
        random_history = [
            {"j_multiplier": j, "final_energy": e}
            for j, e in zip(random_js, random_energies)
        ]
        gp_to_band = evaluations_to_band(gp_history, band_energy)
        random_to_band = evaluations_to_band(random_history, band_energy)
        self.assertIsNotNone(
            gp_to_band, "GP/EI never reached the band within budget"
        )
        self.assertTrue(
            random_to_band is None or gp_to_band < random_to_band,
            f"GP reached band in {gp_to_band}, random in {random_to_band}",
        )

    def test_shuffled_history_does_not_beat_random_search(self):
        objective = make_objective()
        init_js = shared_init()
        gp_history = run_optimization(
            objective, bounds=BOUNDS, budget=BUDGET, n_init=N_INIT,
            seed=SEED, init_js=init_js,
        )
        shuffled_history = run_optimization(
            objective, bounds=BOUNDS, budget=BUDGET, n_init=N_INIT,
            seed=SEED, shuffle_history=True, init_js=init_js,
        )
        random_energies, random_js = random_search(
            objective, BOUNDS, BUDGET, seed=SEED + 1000, init_js=init_js
        )
        gp_best = min(h["final_energy"] for h in gp_history)
        shuffled_best = min(h["final_energy"] for h in shuffled_history)
        random_best = min(random_energies)
        # Destroying the history must destroy the optimization: the
        # shuffled run must not reach the GP's optimum, and must not
        # beat the plain random baseline.
        self.assertGreater(
            shuffled_best, gp_best + 0.01,
            "shuffled history still reached the GP optimum",
        )
        self.assertGreaterEqual(
            shuffled_best, random_best - 0.005,
            "shuffled history beat plain random search",
        )

    def test_constant_objective_gives_near_zero_ei(self):
        rng = np.random.default_rng(0)
        js = rng.uniform(0.2, 3.0, size=8)
        constant = -21.97
        gp = GaussianProcess().fit(js, np.full(8, constant))
        _, _, ei_max = gp.max_expected_improvement(BOUNDS)
        self.assertLess(ei_max, 0.05, f"max EI on constant objective: {ei_max}")

    def test_random_j_does_not_minimize_energy(self):
        objective = make_objective()
        grid_js = np.linspace(BOUNDS[0], BOUNDS[1], 15)
        grid_e = [objective(float(j)) for j in grid_js]
        grid_best = min(grid_e)
        rng = np.random.default_rng(SEED + 2000)
        random_energies = [
            objective(float(j))
            for j in rng.uniform(BOUNDS[0], BOUNDS[1], size=5)
        ]
        # A random J multiplier does not minimize the energy: the mean
        # of random draws sits far above the optimum.
        self.assertGreater(
            float(np.mean(random_energies)), grid_best + 1.0,
            "mean random-J energy is suspiciously close to the optimum",
        )


if __name__ == "__main__":
    unittest.main()
