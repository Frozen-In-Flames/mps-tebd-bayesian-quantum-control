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


class GaussianProcessND:
    """GP regressor over a vector parameter, anisotropic RBF kernel.

    Inputs are normalized to the unit cube by the bounds given to
    fit(), so lengthscales are comparable across dimensions. One
    lengthscale per dimension (ARD), fit by log marginal likelihood:
    a grid over a shared lengthscale, signal variance, and noise
    variance (the v1 pattern), then coordinate refinement that also
    moves each per-dimension lengthscale independently. NumPy only,
    same as the 1D class.
    """

    def __init__(self):
        self.x_train = None
        self.y_train = None
        self.bounds = None
        self.lengthscales = None
        self.signal_variance = 1.0
        self.noise_variance = 1e-6
        self.noise_variances = None
        self._chol = None
        self._alpha = None
        self.y_mean = 0.0

    # -- scaling ------------------------------------------------------

    def _scale(self, x):
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        return (np.asarray(x, dtype=float) - lo) / (hi - lo)

    def _unscale(self, u):
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        return lo + np.asarray(u, dtype=float) * (hi - lo)

    # -- kernel and likelihood ----------------------------------------

    @staticmethod
    def _kernel(u1, u2, lengthscales, signal_variance):
        diff = (u1[:, None, :] - u2[None, :, :]) / np.asarray(lengthscales)
        return signal_variance * np.exp(-0.5 * np.sum(diff ** 2, axis=2))

    def _log_marginal_likelihood(self, u, y, lengthscales, signal_variance,
                                 noise_variance):
        n = len(u)
        k = self._kernel(u, u, lengthscales, signal_variance)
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

    def fit(self, x, y, bounds, noise_variances=None):
        """Fit hyperparameters by marginal likelihood, then condition.

        x: (n_points, n_dims) array in parameter units.
        bounds: list of (lo, hi) per dimension.
        noise_variances: optional per-point observation noise
        variances, in y units squared, one per training point.
        When given, the observation noise is treated as known
        (for example measured bootstrap variances) and is not
        fitted: the marginal-likelihood search covers only the
        lengthscales and the signal variance, and the kernel
        diagonal carries the per-point values. When omitted,
        a single noise variance is fitted as before.
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        y = np.asarray(y, dtype=float).ravel()
        fixed_noise = None
        if noise_variances is not None:
            fixed_noise = np.asarray(
                noise_variances, dtype=float
            ).ravel()
            if fixed_noise.shape != y.shape:
                raise ValueError(
                    "noise_variances must match y in length"
                )
            if np.any(fixed_noise < 0):
                raise ValueError(
                    "noise_variances must be non-negative"
                )
        self.bounds = [(float(lo), float(hi)) for lo, hi in bounds]
        self.x_train = x
        self.y_train = y
        d = x.shape[1]
        u = self._scale(x)
        self.y_mean = float(np.mean(y))
        yc = y - self.y_mean
        y_scale = float(np.std(y)) if np.std(y) > 0 else 1.0
        noise_options = (
            (None,) if fixed_noise is not None
            else (1e-6, 1e-4, 1e-2)
        )
        best = (-np.inf, np.full(d, 0.4), 1.0, 1e-6)
        for ls in (0.15, 0.3, 0.6, 1.2):
            for sf in (0.25, 1.0, 4.0):
                for sn in noise_options:
                    noise = (
                        fixed_noise if sn is None
                        else sn * y_scale ** 2
                    )
                    lml = self._log_marginal_likelihood(
                        u, yc, np.full(d, ls), sf * y_scale ** 2,
                        noise,
                    )
                    if lml > best[0]:
                        best = (lml, np.full(d, ls), sf * y_scale ** 2,
                                noise)
        _, ls_vec, sf, sn = best
        ls_vec = ls_vec.copy()
        # Coordinate refinement: shared sf/sn moves plus one
        # lengthscale move per dimension. With known per-point
        # noise the noise is not a refinement coordinate.
        for _ in range(3):
            improved = False
            moves = []
            for dim in range(d):
                for factor in (0.7, 1.0 / 0.7):
                    trial = ls_vec.copy()
                    trial[dim] *= factor
                    moves.append((trial, sf, sn))
            for factor in (0.7, 1.0 / 0.7):
                moves.append((ls_vec, sf * factor, sn))
                if fixed_noise is None:
                    moves.append((ls_vec, sf, sn * factor))
            for trial_ls, trial_sf, trial_sn in moves:
                lml = self._log_marginal_likelihood(
                    u, yc, trial_ls, trial_sf, trial_sn
                )
                if lml > best[0]:
                    best = (lml, trial_ls.copy(), trial_sf, trial_sn)
                    ls_vec, sf, sn = trial_ls.copy(), trial_sf, trial_sn
                    improved = True
            if not improved:
                break
        self.lengthscales = ls_vec
        self.signal_variance = sf
        self.noise_variances = fixed_noise
        self.noise_variance = (
            float(np.mean(sn)) if fixed_noise is not None
            else float(sn)
        )
        n = len(u)
        k = self._kernel(u, u, ls_vec, sf)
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
        self._u_train = u
        return self

    def predict(self, x_new):
        """Predictive mean and standard deviation at new points.

        x_new: (n_points, n_dims) in parameter units.
        """
        x_new = np.asarray(x_new, dtype=float)
        if x_new.ndim == 1:
            x_new = x_new.reshape(1, -1)
        u_new = self._scale(x_new)
        k_star = self._kernel(self._u_train, u_new, self.lengthscales,
                              self.signal_variance)
        mu = self.y_mean + k_star.T @ self._alpha
        v = np.linalg.solve(self._chol, k_star)
        var = self.signal_variance - np.sum(v ** 2, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0))

    def max_expected_improvement(self, grid_per_dim=41, xi=0.01):
        """Grid point in bounds maximizing Expected Improvement.

        The grid is deterministic (grid_per_dim points per dimension
        on the unit cube). Returns (point, ei_at_point, ei_max) with
        the point in parameter units.
        """
        d = len(self.bounds)
        axes = [np.linspace(0.0, 1.0, grid_per_dim) for _ in range(d)]
        mesh = np.meshgrid(*axes, indexing="ij")
        u_grid = np.stack([m.ravel() for m in mesh], axis=1)
        x_grid = self._unscale(u_grid)
        mu, sigma = self.predict(x_grid)
        f_best = float(np.min(self.y_train))
        ei = expected_improvement(mu, sigma, f_best, xi=xi)
        idx = int(np.argmax(ei))
        return x_grid[idx], float(ei[idx]), float(np.max(ei))
