"""Gaussian Process regression with an RBF kernel, from scratch.

Only NumPy is used: Cholesky solves for conditioning, and the kernel
hyperparameters (lengthscale, signal variance, noise variance) are fit
by maximizing the log marginal likelihood over a grid with a local
coordinate refinement. No SciPy, no scikit-learn.
"""

import math

import numpy as np


def _phi(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def expected_improvement(mu, sigma, f_best, xi=0.01):
    """Expected Improvement over the current best value f_best.

    Returns 0 when sigma is 0 (no uncertainty, no improvement to
    expect). Works on scalars or NumPy arrays.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    improvement = f_best - xi - mu
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 0, improvement / np.where(sigma > 0, sigma, 1.0), 0.0)
        ei = np.where(
            sigma > 0,
            improvement * np.vectorize(_Phi)(z) + sigma * np.vectorize(_phi)(z),
            0.0,
        )
    return np.maximum(ei, 0.0)


class GaussianProcess:
    """GP regressor with an RBF kernel, hyperparameters by marginal likelihood."""

    def __init__(self):
        self.x_train = None
        self.y_train = None
        self.lengthscale = 1.0
        self.signal_variance = 1.0
        self.noise_variance = 1e-6
        self._chol = None
        self._alpha = None
        self.y_mean = 0.0

    @staticmethod
    def _kernel(x1, x2, lengthscale, signal_variance):
        diff = (x1[:, None] - x2[None, :]) / lengthscale
        return signal_variance * np.exp(-0.5 * diff ** 2)

    def _log_marginal_likelihood(self, x, y, lengthscale, signal_variance,
                                 noise_variance):
        n = len(x)
        k = self._kernel(x, x, lengthscale, signal_variance)
        k[np.diag_indices(n)] += noise_variance
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4):
            try:
                chol = np.linalg.cholesky(k + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                continue
        else:
            return -np.inf
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
        logdet = 2.0 * np.sum(np.log(np.diag(chol)))
        return float(
            -0.5 * y @ alpha - 0.5 * logdet - 0.5 * n * math.log(2.0 * math.pi)
        )

    def fit(self, x, y):
        """Fit hyperparameters by marginal likelihood, then condition."""
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        self.x_train = x
        self.y_train = y
        self.y_mean = float(np.mean(y))
        yc = y - self.y_mean
        best = (-np.inf, 1.0, 1.0, 1e-6)
        y_scale = float(np.std(y)) if np.std(y) > 0 else 1.0
        for ls in (0.1, 0.2, 0.4, 0.8, 1.6):
            for sf in (0.25, 1.0, 4.0):
                for sn in (1e-6, 1e-4, 1e-2):
                    lml = self._log_marginal_likelihood(
                        x, yc, ls, sf * y_scale ** 2, sn * y_scale ** 2
                    )
                    if lml > best[0]:
                        best = (lml, ls, sf * y_scale ** 2, sn * y_scale ** 2)
        _, ls, sf, sn = best
        for _ in range(3):
            improved = False
            for factor in (0.7, 1.0 / 0.7):
                for which in ("ls", "sf", "sn"):
                    trial = {"ls": ls, "sf": sf, "sn": sn}
                    trial[which] *= factor
                    lml = self._log_marginal_likelihood(
                        x, yc, trial["ls"], trial["sf"], trial["sn"]
                    )
                    if lml > best[0]:
                        best = (lml, trial["ls"], trial["sf"], trial["sn"])
                        ls, sf, sn = trial["ls"], trial["sf"], trial["sn"]
                        improved = True
            if not improved:
                break
        self.lengthscale, self.signal_variance, self.noise_variance = ls, sf, sn
        n = len(x)
        k = self._kernel(x, x, ls, sf)
        k[np.diag_indices(n)] += sn
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            try:
                self._chol = np.linalg.cholesky(k + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise np.linalg.LinAlgError("GP kernel matrix is not positive definite")
        self._alpha = np.linalg.solve(
            self._chol.T, np.linalg.solve(self._chol, yc)
        )
        return self

    def predict(self, x_new):
        """Predictive mean and standard deviation at new points."""
        x_new = np.asarray(x_new, dtype=float).ravel()
        k_star = self._kernel(self.x_train, x_new, self.lengthscale,
                              self.signal_variance)
        mu = self.y_mean + k_star.T @ self._alpha
        v = np.linalg.solve(self._chol, k_star)
        var = self.signal_variance - np.sum(v ** 2, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0))

    def max_expected_improvement(self, bounds, grid_size=400, xi=0.01):
        """Point in bounds maximizing Expected Improvement, plus its EI."""
        grid = np.linspace(bounds[0], bounds[1], grid_size)
        mu, sigma = self.predict(grid)
        f_best = float(np.min(self.y_train))
        ei = expected_improvement(mu, sigma, f_best, xi=xi)
        idx = int(np.argmax(ei))
        return float(grid[idx]), float(ei[idx]), float(np.max(ei))
