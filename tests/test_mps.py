"""Tests for the MPS core: states, gates, environments, entropy."""

import math
import time
import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control.exact import (
    exact_entropy,
    full_hamiltonian,
    ghz_state_vector,
    run_exact,
)
from mps_tebd_bayesian_quantum_control.mps import (
    MPS,
    force_svd_fallback,
    robust_svd,
)
from mps_tebd_bayesian_quantum_control.tebd import (
    X,
    Z,
    bond_gate,
    evolve,
    run_experiment,
    total_energy,
)


def state_vector(mps):
    """Reconstruct the full state vector from an MPS (small N only)."""
    t = mps.tensors[0]
    for i in range(1, mps.n):
        t = np.tensordot(t, mps.tensors[i], axes=([-1], [0]))
    return t.reshape(-1)


class TestStates(unittest.TestCase):
    def test_ghz_entropy_is_log_two(self):
        mps = MPS.ghz(10, 16)
        self.assertAlmostEqual(mps.entanglement_entropy(), math.log(2), places=6)

    def test_ghz_norm_is_one(self):
        mps = MPS.ghz(10, 16)
        self.assertAlmostEqual(mps.norm(), 1.0, places=9)

    def test_product_state_entropy_is_zero(self):
        mps = MPS.product(8, 16)
        self.assertAlmostEqual(mps.entanglement_entropy(), 0.0, places=9)


class TestSvdRetry(unittest.TestCase):
    def test_fallback_matches_numpy_svd_on_near_singular_matrix(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
        a[:, -1] = a[:, 0] * 1e-13  # near-singular column
        u1, s1, vh1 = np.linalg.svd(a, full_matrices=False)
        u2, s2, vh2 = force_svd_fallback(a)
        # The significant spectrum must agree. The smallest singular
        # value is numerically zero; the two methods only differ in
        # the noise floor they report for it (1e-8 vs 1e-29), so it is
        # checked as "tiny" rather than compared directly.
        significant = s1 > 1e-6
        np.testing.assert_allclose(
            s2[significant], s1[significant], rtol=1e-6, atol=1e-12
        )
        self.assertLess(s1[~significant].max(), 1e-6)
        self.assertLess(s2[~significant].max(), 1e-6)
        recon = (u2 * s2) @ vh2
        np.testing.assert_allclose(recon, a, rtol=1e-6, atol=1e-9)

    def test_robust_svd_recovers_ordinary_matrix(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        u, s, vh = robust_svd(a)
        np.testing.assert_allclose((u * s) @ vh, a, rtol=1e-10, atol=1e-12)


class TestExpectationValues(unittest.TestCase):
    def test_two_site_expectation_matches_brute_force(self):
        rng = np.random.default_rng(2)
        mps = MPS.ghz(6, 16)
        evolve(mps, 1.3, 1.0, 0.3, 0.05)
        psi = state_vector(mps)
        op = np.kron(Z, Z)
        for site in (0, 2, 4):
            got = mps.expect_two_site(site, op).real
            mats = [np.eye(2)] * 6
            mats[site] = Z
            mats[site + 1] = Z
            full = np.eye(1, dtype=complex)
            for m in mats:
                full = np.kron(full, m)
            want = float(np.real(psi.conj() @ (full @ psi)))
            self.assertAlmostEqual(got, want, places=6)

    def test_single_site_expectation_matches_brute_force(self):
        mps = MPS.ghz(6, 16)
        evolve(mps, 1.3, 1.0, 0.3, 0.05)
        psi = state_vector(mps)
        for site in (0, 3, 5):
            got = mps.expect_single_site(site, X).real
            mats = [np.eye(2)] * 6
            mats[site] = X
            full = np.eye(1, dtype=complex)
            for m in mats:
                full = np.kron(full, m)
            want = float(np.real(psi.conj() @ (full @ psi)))
            self.assertAlmostEqual(got, want, places=6)


class TestTebdVsExact(unittest.TestCase):
    def test_energy_and_entropy_match_exact_diagonalization(self):
        for n in (6, 8, 10):
            for j_mult in (0.5, 1.0, 1.7):
                got = run_experiment(
                    j_mult, n=n, chi_max=32, total_time=1.0, dt=0.02
                )
                want = run_exact(j_mult, n=n, total_time=1.0)
                self.assertLess(
                    abs(got["final_energy"] - want["final_energy"]), 0.005,
                    f"N={n} J={j_mult} energy mismatch",
                )
                self.assertLess(
                    abs(got["entanglement_entropy"] - want["entanglement_entropy"]),
                    0.01,
                    f"N={n} J={j_mult} entropy mismatch",
                )

    def test_norm_stays_one_over_long_evolution(self):
        # Truncation at finite bond dimension is the only norm loss;
        # at chi=32 it stays far below 1e-3 over a long evolution.
        mps = MPS.ghz(12, 32)
        evolve(mps, 1.3, 1.0, 2.0, 0.05)
        self.assertLess(abs(mps.norm() - 1.0), 1e-3)

    def test_entropy_matches_exact_state_vector(self):
        mps = MPS.ghz(8, 16)
        evolve(mps, 1.3, 1.0, 1.0, 0.05)
        psi = state_vector(mps)
        want = exact_entropy(psi, 4)
        self.assertAlmostEqual(mps.entanglement_entropy(), want, places=6)


class TestScaling(unittest.TestCase):
    def test_expectation_value_wall_time_is_linear_in_n(self):
        # Ratio test at N=20, 40, 80. Linear scaling predicts a ratio
        # of 2 per doubling. The N=20 point is faster per site than
        # the trend because a large fraction of its bonds sit near the
        # chain ends with small bond dimension, so the 20-to-40 bound
        # is looser (4.0); from N=40 up most bonds are interior at
        # full bond dimension and the per-site cost is uniform.
        #
        # Timing protocol, chosen because single-call wall times are
        # not trustworthy on this shared machine: one total_energy
        # call takes tens of milliseconds, so scheduling jitter is a
        # large fraction of the signal, and repeats of a single-call
        # measurement gave t40/t20 anywhere from 2.25 to 9.04. Each
        # sample here therefore averages 50 consecutive calls, which
        # makes jitter negligible next to the sample, and samples are
        # taken in interleaved rounds (20, 40, 80 per round) so
        # ambient load affects all three alike. The reported time per
        # N is the minimum across rounds: contention can only slow a
        # measurement, never speed it, so the minimum best estimates
        # the true cost. With this protocol the measured ratios are
        # 2.25 and 2.55. The bounds are unchanged.
        def build(n):
            mps = MPS.ghz(n, 16)
            evolve(mps, 1.5, 1.0, 0.5, 0.05)
            return mps

        states = {n: build(n) for n in (20, 40, 80)}

        def time_energy(mps, reps=50):
            t0 = time.perf_counter()
            for _ in range(reps):
                total_energy(mps, 1.5, 1.0)
            return (time.perf_counter() - t0) / reps

        best = {n: float("inf") for n in (20, 40, 80)}
        for _ in range(3):
            for n in (20, 40, 80):
                best[n] = min(best[n], time_energy(states[n]))
        t20, t40, t80 = best[20], best[40], best[80]
        self.assertLess(t40 / t20, 4.0, f"t40/t20 = {t40 / t20:.2f}")
        self.assertLess(t80 / t40, 3.0, f"t80/t40 = {t80 / t40:.2f}")


if __name__ == "__main__":
    unittest.main()
