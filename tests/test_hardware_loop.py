"""Tests for the hardware-in-the-loop optimization driver (v2.2).

The loop bookkeeping, bar checks, opening points, and
parameterization tests are pure NumPy and run in the core
suite with a fake evaluator: no quantum evaluation happens
here. The circuit parameterization test needs the Qiskit
extra and skips without it, following the pattern of
test_qiskit_backend.py.
"""

import copy
import importlib.util
import unittest

import numpy as np

from mps_tebd_bayesian_quantum_control import hardware_loop as hl

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None and \
    importlib.util.find_spec("qiskit_aer") is not None


def bowl(point):
    """Synthetic objective with a known interior minimum."""
    jm, h = point
    return (jm - 1.9) ** 2 + 2.0 * (h - 0.775) ** 2 - 5.4


class FakeEvaluator:
    """Deterministic stand-in for one hardware evaluation.

    Returns the exact bowl value as the "mitigated" estimate
    with a fixed sigma, plus record extras shaped like the
    real evaluator's. Counts calls and can be told to fail
    after a number of successful evaluations, to rehearse an
    interrupted run.
    """

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def __call__(self, point):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("simulated interruption")
        self.calls += 1
        return {
            "energy": bowl(point),
            "sigma": 0.05,
            "job_id": f"fake-{self.calls}",
            "ru_usage": 0.41,
            "ru_usage_is_estimate": True,
        }


class TestOpeningPoints(unittest.TestCase):
    def test_quarter_points_of_default_bounds(self):
        points = hl.opening_points()
        self.assertEqual(len(points), 2)
        self.assertAlmostEqual(points[0][0], 0.9)
        self.assertAlmostEqual(points[0][1], 0.325)
        self.assertAlmostEqual(points[1][0], 2.3)
        self.assertAlmostEqual(points[1][1], 0.775)

    def test_quarter_points_of_custom_bounds(self):
        points = hl.opening_points([(0.0, 4.0), (10.0, 12.0)])
        self.assertEqual(points[0], (1.0, 10.5))
        self.assertEqual(points[1], (3.0, 11.5))


class TestEvaluationParameters(unittest.TestCase):
    def test_evolution_varies_target_fixed(self):
        for point in [(0.2, 0.1), (3.0, 1.0), (1.0, 1.0),
                      (2.3, 0.775)]:
            params = hl.evaluation_parameters(point)
            self.assertEqual(params["j_multiplier"], point[0])
            self.assertEqual(params["h_field"], point[1])
            self.assertEqual(params["j0"], 1.0)
            self.assertEqual(params["target_j_coupling"], 1.0)
            self.assertEqual(params["target_h_field"], 1.0)


class TestBarChecks(unittest.TestCase):
    def test_bar1_passes_on_the_v21_campaign_numbers(self):
        check = hl.bar1_check(-5.3963, 0.0757, -5.4267)
        self.assertTrue(check["passed"])
        self.assertTrue(check["precision_ok"])
        self.assertAlmostEqual(check["abs_error"], 0.0304, places=3)

    def test_bar1_fails_on_bias(self):
        check = hl.bar1_check(-4.0, 0.05, -5.4267)
        self.assertFalse(check["passed"])
        self.assertGreater(check["abs_error"], check["bar"])

    def test_bar1_precision_clause_fails_a_wide_estimate(self):
        # The estimate sits exactly on the exact value, so the
        # 3-sigma arm passes trivially; the precision clause
        # must still fail it.
        check = hl.bar1_check(-5.0, 0.30, -5.0)
        self.assertLessEqual(check["abs_error"], check["bar"])
        self.assertFalse(check["precision_ok"])
        self.assertFalse(check["passed"])

    def test_bar2_gap_against_tolerance(self):
        self.assertTrue(hl.bar2_check(-5.30, -5.4267)["passed"])
        self.assertFalse(hl.bar2_check(-5.10, -5.4267)["passed"])
        self.assertAlmostEqual(
            hl.bar2_check(-5.30, -5.4267)["gap"], 0.1267, places=3
        )


class TestProposeNextPoint(unittest.TestCase):
    def test_deterministic_and_inside_bounds(self):
        points = [(0.9, 0.325), (2.3, 0.775)]
        energies = [bowl(p) for p in points]
        sigmas = [0.05, 0.05]
        first = hl.propose_next_point(points, energies, sigmas)
        second = hl.propose_next_point(points, energies, sigmas)
        self.assertEqual(first, second)
        for value, (lo, hi) in zip(first[0], hl.BOUNDS):
            self.assertGreaterEqual(value, lo)
            self.assertLessEqual(value, hi)


class TestLoopBookkeeping(unittest.TestCase):
    def run_full(self):
        record = hl.new_record("test")
        saves = []
        evaluator = FakeEvaluator()
        hl.run_loop(
            evaluator, bowl, record,
            save=lambda rec: saves.append(copy.deepcopy(rec)),
        )
        return record, evaluator, saves

    def test_full_run_shape(self):
        record, evaluator, saves = self.run_full()
        self.assertEqual(evaluator.calls, 6)
        entries = record["evaluations"]
        self.assertEqual(len(entries), 6)
        phases = [(e["phase"], e["step_index"]) for e in entries]
        self.assertEqual(
            phases,
            [("opening", 0), ("opening", 1), ("ei_guided", 1),
             ("ei_guided", 2), ("ei_guided", 3),
             ("confirmation", 0)],
        )
        # The record is written after every evaluation, plus a
        # final write: persistence is incremental, not end-only.
        self.assertGreaterEqual(len(saves), 6)
        for entry in entries:
            self.assertIn("bar1", entry)
            self.assertEqual(entry["job_id"][:5], "fake-")
            self.assertAlmostEqual(
                entry["exact_energy"], bowl(entry["point"])
            )
        opening = [tuple(e["point"]) for e in entries[:2]]
        self.assertEqual(opening, hl.opening_points())

    def test_recommendation_and_confirmation(self):
        record, _, _ = self.run_full()
        loop_entries = [
            e for e in record["evaluations"]
            if e["phase"] != "confirmation"
        ]
        best = min(loop_entries, key=lambda e: e["mitigated_energy"])
        self.assertEqual(
            record["recommendation"]["point"], best["point"]
        )
        confirmation = record["evaluations"][-1]
        self.assertEqual(confirmation["point"], best["point"])
        self.assertEqual(
            record["recommendation"]["confirmation_mitigated_energy"],
            confirmation["mitigated_energy"],
        )

    def test_scoring_against_small_grid(self):
        record, _, _ = self.run_full()
        hl.score_run(record, bowl, grid=(21, 19))
        scoring = record["scoring"]
        self.assertAlmostEqual(scoring["total_ru_usage"], 6 * 0.41)
        self.assertTrue(scoring["within_ru_budget"])
        self.assertTrue(scoring["bar1_all_passed"])
        self.assertLessEqual(
            scoring["grid_optimum_exact_energy"],
            scoring["recommended_exact_energy"],
        )
        self.assertEqual(
            scoring["bar2"]["passed"],
            scoring["bar2"]["gap"] <= hl.BAR2_TOLERANCE,
        )

    def test_resume_after_interruption(self):
        record = hl.new_record("test")
        saves = []
        failing = FakeEvaluator(fail_after=3)
        with self.assertRaises(RuntimeError):
            hl.run_loop(
                failing, bowl, record,
                save=lambda rec: saves.append(copy.deepcopy(rec)),
            )
        self.assertEqual(len(record["evaluations"]), 3)
        self.assertEqual(len(saves), 3)
        snapshot = copy.deepcopy(record["evaluations"])

        resuming = FakeEvaluator()
        hl.run_loop(resuming, bowl, record, save=lambda rec: None)
        # Only the missing steps are evaluated: two EI steps
        # and the confirmation.
        self.assertEqual(resuming.calls, 3)
        self.assertEqual(len(record["evaluations"]), 6)
        self.assertEqual(record["evaluations"][:3], snapshot)

    def test_resumed_run_matches_uninterrupted_points(self):
        full, _, _ = self.run_full()
        record = hl.new_record("test")
        with self.assertRaises(RuntimeError):
            hl.run_loop(
                FakeEvaluator(fail_after=2), bowl, record,
                save=lambda rec: None,
            )
        hl.run_loop(FakeEvaluator(), bowl, record, save=lambda rec: None)
        full_points = [e["point"] for e in full["evaluations"]]
        resumed_points = [e["point"] for e in record["evaluations"]]
        np.testing.assert_allclose(resumed_points, full_points)

    def test_budget_below_opening_is_rejected(self):
        with self.assertRaises(ValueError):
            hl.run_loop(
                FakeEvaluator(), bowl, hl.new_record("test"),
                budget=1,
            )


@unittest.skipUnless(HAS_QISKIT, "needs the qiskit extra")
class TestCircuitParameterization(unittest.TestCase):
    """The evolution circuits carry the point; the structure is fixed."""

    @staticmethod
    def _params_and_structure(point):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            build_measurement_circuits_native,
        )

        params = hl.evaluation_parameters(point)
        circ_z, _ = build_measurement_circuits_native(
            params["j_multiplier"], j0=params["j0"],
            h_field=params["h_field"], n=5,
            total_time=1.0, dt=0.1,
        )
        angles = [
            float(p) for inst in circ_z.data
            for p in inst.operation.params
        ]
        two_qubit = sum(
            1 for inst in circ_z.data
            if inst.operation.num_qubits == 2
        )
        return angles, two_qubit

    def test_angles_vary_with_the_point(self):
        angles_a, count_a = self._params_and_structure((0.9, 0.325))
        angles_b, count_b = self._params_and_structure((2.3, 0.775))
        self.assertEqual(count_a, count_b)
        self.assertFalse(np.allclose(angles_a, angles_b))

    def test_same_point_same_circuit(self):
        angles_a, _ = self._params_and_structure((1.0, 1.0))
        angles_b, _ = self._params_and_structure((1.0, 1.0))
        np.testing.assert_allclose(angles_a, angles_b)


if __name__ == "__main__":
    unittest.main()
