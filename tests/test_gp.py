"""Tests for the GP regressor and Expected Improvement."""

import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.gp import (
    GaussianProcess,
    expected_improvement,
)


class TestExpectedImprovement(unittest.TestCase):
    def test_zero_sigma_gives_zero_ei(self):
        ei = expected_improvement(np.array([0.0]), np.array([0.0]), f_best=-1.0)
        self.assertAlmostEqual(float(ei[0]), 0.0)

    def test_ei_positive_where_improvement_is_possible(self):
        ei = expected_improvement(
            np.array([-2.0]), np.array([1.0]), f_best=-1.0
        )
        self.assertGreater(float(ei[0]), 0.0)

    def test_ei_near_zero_when_mean_is_far_above_best(self):
        ei = expected_improvement(
            np.array([10.0]), np.array([0.1]), f_best=-1.0
        )
        self.assertLess(float(ei[0]), 1e-6)


class TestGaussianProcess(unittest.TestCase):
    def test_predicts_training_data(self):
        rng = np.random.default_rng(0)
        x = np.linspace(0.2, 3.0, 8)
        y = -((x - 2.0) ** 2) - 10.0
        gp = GaussianProcess().fit(x, y)
        mu, sigma = gp.predict(x)
        np.testing.assert_allclose(mu, y, atol=0.05)

    def test_predictive_variance_grows_away_from_data(self):
        x = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        y = -((x - 2.0) ** 2)
        gp = GaussianProcess().fit(x, y)
        _, sigma_near = gp.predict(np.array([1.5]))
        _, sigma_far = gp.predict(np.array([3.0]))
        self.assertGreater(float(sigma_far[0]), float(sigma_near[0]))

    def test_max_ei_finds_the_minimum_region_of_a_quadratic(self):
        # The minimum at x=2.0 is sampled, so EI refines near it
        # instead of exploring the far boundary.
        x = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
        y = (x - 2.0) ** 2
        gp = GaussianProcess().fit(x, y)
        j_next, _, _ = gp.max_expected_improvement((0.2, 3.0))
        self.assertTrue(1.5 <= j_next <= 2.5, f"EI picked J={j_next}")


if __name__ == "__main__":
    unittest.main()
