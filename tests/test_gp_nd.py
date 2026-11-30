"""Tests for the multi-dimensional Gaussian Process (v2)."""

import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.gp import GaussianProcessND

BOUNDS = [(0.2, 3.0), (0.2, 2.0)]


def bowl(point):
    """Synthetic 2D objective with a known interior minimum."""
    jm, h = point
    return (jm - 1.9) ** 2 + 2.0 * (h - 1.1) ** 2 - 5.0


class TestGaussianProcessND(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        lo = np.array([b[0] for b in BOUNDS])
        hi = np.array([b[1] for b in BOUNDS])
        self.x = rng.uniform(lo, hi, size=(14, 2))
        self.y = np.array([bowl(p) for p in self.x])
        self.gp = GaussianProcessND().fit(self.x, self.y, BOUNDS)

    def test_predict_shapes_and_finite(self):
        mu, sigma = self.gp.predict(np.array([[1.9, 1.1], [0.2, 0.2]]))
        self.assertEqual(mu.shape, (2,))
        self.assertEqual(sigma.shape, (2,))
        self.assertTrue(np.all(np.isfinite(mu)))
        self.assertTrue(np.all(sigma >= 0))

    def test_prediction_is_lowest_near_the_true_minimum(self):
        mu, _ = self.gp.predict(
            np.array([[1.9, 1.1], [0.2, 0.2], [3.0, 2.0]])
        )
        self.assertLess(mu[0], mu[1])
        self.assertLess(mu[0], mu[2])

    def test_max_expected_improvement_inside_bounds(self):
        point, ei_at, ei_max = self.gp.max_expected_improvement(
            grid_per_dim=21
        )
        for value, (lo, hi) in zip(point, BOUNDS):
            self.assertGreaterEqual(value, lo)
            self.assertLessEqual(value, hi)
        self.assertGreater(ei_max, 0.0)
        self.assertAlmostEqual(ei_at, ei_max)

    def test_anisotropic_lengthscales_are_per_dimension(self):
        self.assertEqual(len(self.gp.lengthscales), 2)
        self.assertTrue(np.all(self.gp.lengthscales > 0))


if __name__ == "__main__":
    unittest.main()
