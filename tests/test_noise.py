"""Tests for the quantum-trajectory noise module (v2).

The binding verification bars (energy within 0.05 with SEM
<= 0.025, averaged-state entropy within 0.05) are checked on the
recorded 8192-trajectory run in results/noise_verification.json
(scripts/run_noise_verification.py), because a fast unit test
cannot reach the required standard error: the per-trajectory
energy standard deviation at the verification point is about
2.0. This test asserts the statistical form of the same
comparison at 128 trajectories, plus the exact sanity checks.
"""

import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.exact import run_exact_noisy
from mps_tebd_bayesian_quantum_control.noise import (
    noisy_objective,
    run_noisy_experiment,
    run_trajectory,
)
from mps_tebd_bayesian_quantum_control.tebd import run_experiment

POINT = {
    "j_multiplier": 1.7,
    "h_field": 1.0,
    "n": 6,
    "chi_max": 8,
    "total_time": 0.5,
    "dt": 0.05,
    "p_dephase": 0.02,
    "p_depolarize": 0.01,
}


class TestNoise(unittest.TestCase):
    def test_zero_rates_reproduce_noiseless_energy(self):
        rng = np.random.default_rng(0)
        traj = run_trajectory(
            POINT["j_multiplier"], rng, n=POINT["n"],
            chi_max=POINT["chi_max"], total_time=POINT["total_time"],
            dt=POINT["dt"], p_dephase=0.0, p_depolarize=0.0,
        )
        ref = run_experiment(
            POINT["j_multiplier"], n=POINT["n"],
            chi_max=POINT["chi_max"], total_time=POINT["total_time"],
            dt=POINT["dt"],
        )
        self.assertAlmostEqual(
            traj["final_energy"], ref["final_energy"], places=9
        )

    def test_exact_channel_preserves_trace(self):
        exact = run_exact_noisy(
            POINT["j_multiplier"], n=POINT["n"],
            total_time=POINT["total_time"], dt=POINT["dt"],
            p_dephase=POINT["p_dephase"],
            p_depolarize=POINT["p_depolarize"],
        )
        self.assertAlmostEqual(exact["trace"], 1.0, places=10)

    def test_trajectories_agree_with_exact_reference(self):
        traj = run_noisy_experiment(
            POINT["j_multiplier"], n=POINT["n"],
            chi_max=POINT["chi_max"], total_time=POINT["total_time"],
            dt=POINT["dt"], p_dephase=POINT["p_dephase"],
            p_depolarize=POINT["p_depolarize"], n_trajectories=128,
            seed=99, averaged_state_entropy=True,
        )
        exact = run_exact_noisy(
            POINT["j_multiplier"], n=POINT["n"],
            total_time=POINT["total_time"], dt=POINT["dt"],
            p_dephase=POINT["p_dephase"],
            p_depolarize=POINT["p_depolarize"],
        )
        energy_diff = abs(traj["final_energy"] - exact["final_energy"])
        self.assertLessEqual(
            energy_diff,
            max(4.0 * traj["final_energy_sem"], 0.05),
            f"energy diff {energy_diff} with SEM "
            f"{traj['final_energy_sem']}",
        )
        entropy_diff = abs(
            traj["entanglement_entropy"] - exact["entanglement_entropy"]
        )
        self.assertLess(
            entropy_diff, 0.2,
            f"averaged-state entropy diff {entropy_diff} at 128 "
            "trajectories (the binding 0.05 bar is on the recorded "
            "8192-trajectory run)",
        )

    def test_noisy_objective_is_deterministic(self):
        config = {
            "j0": 1.0, "h_field": 1.0, "n": 6, "chi_max": 8,
            "total_time": 0.5, "dt": 0.05, "p_dephase": 0.02,
            "p_depolarize": 0.01, "n_trajectories": 4,
            "target_j_multiplier": 1.0,
        }
        objective = noisy_objective(config, seed=4242)
        first = objective(1.7)
        second = objective(1.7)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
