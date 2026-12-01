"""Tests for the hardware-in-the-loop optimization driver (v2.2).

The loop bookkeeping, bar checks, opening points, and
parameterization tests are pure NumPy and run in the core
suite with a fake evaluator: no quantum evaluation happens
here. The circuit parameterization test needs the Qiskit
extra and skips without it, following the pattern of
test_qiskit_backend.py. The Amendment 2 shape (7 loop
evaluations, a 2-point replication round, 1 confirmation,
10 evaluations and 4.1 RUs total) and the Amendment 3
sampling design (3 boundary-covering openings, boundary EI
candidates, same budget) are covered alongside the
Amendment 1 recommendation rule. Amendment 4 (the boundary
EI bonus restricted to the h faces) is covered by replay
tests on the recorded Amendment 3 histories that produced
its two failing proposals.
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
    def test_amendment3_points_of_default_bounds(self):
        points = hl.opening_points()
        self.assertEqual(len(points), 3)
        self.assertAlmostEqual(points[0][0], 0.9)
        self.assertAlmostEqual(points[0][1], 0.325)
        self.assertAlmostEqual(points[1][0], 1.6)
        self.assertAlmostEqual(points[1][1], 1.0)
        self.assertAlmostEqual(points[2][0], 2.3)
        self.assertAlmostEqual(points[2][1], 1.0)

    def test_amendment3_points_of_custom_bounds(self):
        points = hl.opening_points([(0.0, 4.0), (10.0, 12.0)])
        self.assertEqual(points[0], (1.0, 10.5))
        self.assertEqual(points[1], (2.0, 12.0))
        self.assertEqual(points[2], (3.0, 12.0))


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
        self.assertEqual(evaluator.calls, 10)
        entries = record["evaluations"]
        self.assertEqual(len(entries), 10)
        phases = [(e["phase"], e["step_index"]) for e in entries]
        self.assertEqual(
            phases,
            [("opening", 0), ("opening", 1), ("opening", 2),
             ("ei_guided", 1), ("ei_guided", 2), ("ei_guided", 3),
             ("ei_guided", 4), ("replication", 0),
             ("replication", 1), ("confirmation", 0)],
        )
        # The record is written after every evaluation, plus a
        # final write: persistence is incremental, not end-only.
        self.assertGreaterEqual(len(saves), 10)
        for entry in entries:
            self.assertIn("bar1", entry)
            self.assertEqual(entry["job_id"][:5], "fake-")
            self.assertAlmostEqual(
                entry["exact_energy"], bowl(entry["point"])
            )
        opening = [tuple(e["point"]) for e in entries[:3]]
        self.assertEqual(opening, hl.opening_points())

    def test_recommendation_and_confirmation(self):
        record, _, _ = self.run_full()
        loop_entries = [
            e for e in record["evaluations"]
            if e["phase"] != "confirmation"
        ]
        # The recommendation follows the Amendment 1 rule: the
        # evaluated point with the lowest GP posterior mean,
        # recomputed here independently with the repo GP.
        from mps_tebd_bayesian_quantum_control.gp import (
            GaussianProcessND,
        )
        xs = np.array([e["point"] for e in loop_entries])
        ys = np.array([e["mitigated_energy"] for e in loop_entries])
        noise = np.array([e["sigma"] for e in loop_entries]) ** 2
        gp = GaussianProcessND().fit(
            xs, ys, hl.BOUNDS, noise_variances=noise
        )
        mu, _ = gp.predict(xs)
        best = loop_entries[int(np.argmin(mu))]
        recommendation = record["recommendation"]
        self.assertEqual(recommendation["rule"], "gp_posterior_mean")
        self.assertEqual(recommendation["point"], best["point"])
        self.assertAlmostEqual(
            recommendation["loop_posterior_mean"], float(np.min(mu))
        )
        # The raw estimate of the recommended point is recorded
        # alongside the posterior mean that selected it.
        self.assertAlmostEqual(
            recommendation["loop_mitigated_energy"],
            best["mitigated_energy"],
        )
        confirmation = record["evaluations"][-1]
        self.assertEqual(confirmation["point"], best["point"])
        self.assertEqual(
            recommendation["confirmation_mitigated_energy"],
            confirmation["mitigated_energy"],
        )

    def test_scoring_against_small_grid(self):
        record, _, _ = self.run_full()
        hl.score_run(record, bowl, grid=(21, 19))
        scoring = record["scoring"]
        self.assertEqual(scoring["n_evaluations"], 10)
        self.assertAlmostEqual(scoring["total_ru_usage"], 10 * 0.41)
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
        # Only the missing steps are evaluated: four EI steps,
        # the two replication steps, and the confirmation.
        self.assertEqual(resuming.calls, 7)
        self.assertEqual(len(record["evaluations"]), 10)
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


class TestAmendment2Replication(unittest.TestCase):
    """Amendment 2: budget shape and the replication round."""

    def run_full(self):
        record = hl.new_record("test")
        evaluator = FakeEvaluator()
        hl.run_loop(evaluator, bowl, record, save=lambda rec: None)
        return record, evaluator

    def test_budget_constants_hold_the_approved_cap(self):
        self.assertEqual(hl.LOOP_BUDGET, 7)
        self.assertEqual(hl.N_REPLICATION, 2)
        self.assertEqual(hl.TOTAL_EVALUATIONS, 10)
        self.assertEqual(hl.RU_BUDGET, 4.1)
        # Ten evaluations at the v2.1 campaign's measured
        # 0.41 RUs land exactly on the cap once the total is
        # rounded to the measured figure's own precision.
        self.assertEqual(round(10 * 0.41, 6), hl.RU_BUDGET)
        record = hl.new_record("test")
        self.assertEqual(record["loop_budget"], 7)
        self.assertEqual(record["replication_count"], 2)
        self.assertEqual(record["total_evaluations"], 10)
        self.assertEqual(record["ru_budget"], 4.1)

    def test_replication_targets_are_the_top_two_loop_points(self):
        record, _ = self.run_full()
        replication = [
            e for e in record["evaluations"]
            if e["phase"] == "replication"
        ]
        self.assertEqual(len(replication), 2)
        points = [tuple(e["point"]) for e in replication]
        # Two distinct points, each already evaluated in the
        # loop phase, and exactly the top two distinct loop
        # points by GP posterior mean.
        self.assertEqual(len(set(points)), 2)
        loop_points = {
            tuple(e["point"])
            for e in hl.pre_replication_entries(record)
        }
        for point in points:
            self.assertIn(point, loop_points)
        expected = hl.replication_candidates(record)
        self.assertEqual(
            points, [tuple(e["point"]) for e in expected]
        )
        self.assertEqual(
            record["replication"]["points"],
            [list(p) for p in points],
        )
        self.assertEqual(record["replication"]["count"], 2)

    def test_replicates_fold_into_the_recommendation(self):
        record, _ = self.run_full()
        entries = hl.loop_entries(record)
        # 7 loop + 2 replication observations feed the final
        # GP; the confirmation does not.
        self.assertEqual(len(entries), 9)
        self.assertEqual(
            len(hl.pre_replication_entries(record)), 7
        )
        details = hl.recommendation_details(record)
        self.assertEqual(len(details["posterior_means"]), 9)
        self.assertEqual(
            record["recommendation"]["observations_used"], 9
        )

    def test_replication_candidates_ignore_replication(self):
        # Ranking the candidates must never see a replicate:
        # the candidates computed from the finished record
        # equal those computed from the loop phase alone.
        record, _ = self.run_full()
        loop_only = hl.new_record("test")
        loop_only["evaluations"] = hl.pre_replication_entries(record)
        self.assertEqual(
            [e["point"] for e in hl.replication_candidates(record)],
            [e["point"] for e in hl.replication_candidates(loop_only)],
        )


class TestAmendment3Sampling(unittest.TestCase):
    """Amendment 3: boundary-covering sampling, same budget."""

    def test_budget_shape_unchanged(self):
        self.assertEqual(hl.N_OPENING, 3)
        self.assertEqual(hl.LOOP_BUDGET, 7)
        self.assertEqual(hl.N_REPLICATION, 2)
        self.assertEqual(hl.TOTAL_EVALUATIONS, 10)
        self.assertEqual(hl.RU_BUDGET, 4.1)
        record = hl.new_record("test")
        self.assertEqual(record["sampling_design"]["amendment"], 4)
        self.assertEqual(
            record["sampling_design"]["boundary_ei_bonus_faces"],
            "h_only",
        )
        self.assertEqual(
            record["sampling_design"]["opening_points"],
            [list(p) for p in hl.opening_points()],
        )

    def test_openings_cover_the_h_upper_boundary(self):
        points = hl.opening_points()
        on_boundary = [p for p in points if p[1] == hl.BOUNDS[1][1]]
        # Two openings on the h = 1.0 boundary, spread in J,
        # and one interior anchor off it.
        self.assertEqual(len(on_boundary), 2)
        self.assertLess(on_boundary[0][0], on_boundary[1][0])
        self.assertEqual(len(points) - len(on_boundary), 1)

    def test_boundary_candidates_sit_on_the_faces(self):
        candidates = hl.boundary_candidates()
        self.assertEqual(
            len(candidates), 4 * hl.BOUNDARY_GRID_PER_DIM
        )
        for point in candidates:
            on_face = any(
                point[dim] in (lo, hi)
                for dim, (lo, hi) in enumerate(hl.BOUNDS)
            )
            self.assertTrue(on_face)
        # The h upper edge across J and both J edges are
        # present at the finer boundary resolution.
        self.assertIn((0.2, 1.0), candidates)
        self.assertIn((3.0, 1.0), candidates)
        self.assertTrue(any(
            p[1] == 1.0 and abs(p[0] - 2.02) < 0.02
            for p in candidates
        ))

    def test_proposal_is_deterministic_with_boundary_set(self):
        points = hl.opening_points()
        energies = [bowl(p) for p in points]
        sigmas = [0.05] * len(points)
        first = hl.propose_next_point(points, energies, sigmas)
        second = hl.propose_next_point(points, energies, sigmas)
        self.assertEqual(first, second)
        for value, (lo, hi) in zip(first[0], hl.BOUNDS):
            self.assertGreaterEqual(value, lo)
            self.assertLessEqual(value, hi)


class TestAmendment4BonusRestriction(unittest.TestCase):
    """Amendment 4: the boundary bonus applies to h faces only.

    The Amendment 3 gate's only bar 1 failures were two
    bonus-pushed EI proposals on the J = 3.0 edge face,
    where the estimator's sigma runs about three times
    typical and the precision clause cannot be met. The
    replay tests below use the exact recorded histories
    that preceded those proposals (from
    results/hardware_loop_rehearsal_a3a_seed1.json and
    _seed4.json): under the restriction, neither failing
    point is proposed; the h-face corner (3.0, 1.0) wins
    both steps on its bonus-adjusted EI.
    """

    def test_bonus_mask_marks_only_h_face_candidates(self):
        candidates = hl.boundary_candidates()
        mask = hl.boundary_bonus_mask(candidates)
        self.assertEqual(len(mask), len(candidates))
        h_lo, h_hi = hl.BOUNDS[1]
        for point, flagged in zip(candidates, mask):
            self.assertEqual(
                bool(flagged), point[1] in (h_lo, h_hi)
            )
        # Both h faces in full, plus the corner instances
        # carried on the J faces; J-face non-corner
        # candidates are unmarked.
        self.assertEqual(
            int(sum(mask)), 2 * hl.BOUNDARY_GRID_PER_DIM + 4
        )
        j_hi = hl.BOUNDS[0][1]
        j_edge_only = [
            i for i, p in enumerate(candidates)
            if p[0] == j_hi and p[1] not in (h_lo, h_hi)
        ]
        self.assertTrue(j_edge_only)
        for i in j_edge_only:
            self.assertFalse(bool(mask[i]))

    def test_replay_seed1_failing_proposal_not_reselected(self):
        # The 3 openings recorded in a3a_seed1, preceding
        # the (3.0, 0.854) proposal that failed bar 1.
        points = [
            (0.8999999999999999, 0.325),
            (1.5999999999999999, 1.0),
            (2.3, 1.0),
        ]
        energies = [
            -5.0849247225982905,
            -5.29282594821219,
            -5.370517492261019,
        ]
        sigmas = [
            0.11084632212764187,
            0.11587489187277504,
            0.11213389635843739,
        ]
        point, ei = hl.propose_next_point(points, energies, sigmas)
        self.assertEqual(point, (3.0, 1.0))
        self.assertAlmostEqual(ei, 4.506931e-04, delta=1e-9)

    def test_replay_seed4_failing_proposal_not_reselected(self):
        # The 3 openings plus the first EI point recorded
        # in a3a_seed4, preceding the (3.0, 0.865) proposal
        # that failed bar 1.
        points = [
            (0.8999999999999999, 0.325),
            (1.5999999999999999, 1.0),
            (2.3, 1.0),
            (2.475, 1.0),
        ]
        energies = [
            -5.177951124751316,
            -5.0761232065384245,
            -5.309889235663102,
            -5.168222005106358,
        ]
        sigmas = [
            0.0917353931326911,
            0.09508961826772626,
            0.10214739012108719,
            0.10013302868506564,
        ]
        point, ei = hl.propose_next_point(points, energies, sigmas)
        self.assertEqual(point, (3.0, 1.0))
        self.assertAlmostEqual(ei, 4.361207e-11, delta=1e-14)


class TestRecommendationRule(unittest.TestCase):
    """Amendment 1: the posterior mean, not the luckiest raw draw.

    The hand-built record below is the winner's-curse shape of
    rehearsal 1: one isolated point drew a low raw estimate
    (-5.30) on a large sigma (0.30), while a mutually
    consistent cluster of precise points sits slightly higher
    in raw terms (-5.27 to -5.26 at sigma 0.05). The raw
    argmin crowns the fluctuation; the GP posterior mean,
    which downweights the noisy point and pools the cluster,
    must not.
    """

    @staticmethod
    def _entry(phase, idx, point, energy, sigma):
        return {
            "phase": phase,
            "step_index": idx,
            "point": [float(point[0]), float(point[1])],
            "ei": None,
            "mitigated_energy": energy,
            "sigma": sigma,
            "exact_energy": energy,
            "bar1": hl.bar1_check(energy, sigma, energy),
        }

    def _record(self):
        record = hl.new_record("test")
        record["evaluations"] = [
            self._entry("opening", 0, (0.9, 0.325), -5.30, 0.30),
            self._entry("opening", 1, (2.02, 1.0), -5.27, 0.05),
            self._entry("ei_guided", 1, (2.10, 0.95), -5.26, 0.05),
            self._entry("ei_guided", 2, (1.95, 0.97), -5.26, 0.05),
            self._entry("ei_guided", 3, (2.72, 0.82), -5.05, 0.05),
        ]
        return record

    def test_posterior_pick_beats_the_lucky_raw_argmin(self):
        record = self._record()
        entries = hl.loop_entries(record)
        raw_best = min(entries, key=lambda e: e["mitigated_energy"])
        self.assertEqual(raw_best["point"], [0.9, 0.325])

        details = hl.recommendation_details(record)
        self.assertEqual(details["rule"], "gp_posterior_mean")
        picked = details["entry"]
        self.assertNotEqual(picked["point"], raw_best["point"])
        self.assertEqual(picked["point"], [2.02, 1.0])
        self.assertEqual(hl.recommended_entry(record), picked)

        means = dict(zip(
            (tuple(e["point"]) for e in entries),
            details["posterior_means"],
        ))
        # The lucky point's posterior mean is pulled well above
        # its raw draw; the cluster's pick stays near its own.
        self.assertGreater(means[(0.9, 0.325)], -5.27)
        self.assertLess(means[(2.02, 1.0)], means[(0.9, 0.325)])
        self.assertAlmostEqual(
            details["posterior_mean"], means[(2.02, 1.0)]
        )

    def test_confirmation_is_never_a_candidate(self):
        record = self._record()
        record["evaluations"].append(
            self._entry("confirmation", 0, (0.5, 0.5), -9.99, 0.01)
        )
        details = hl.recommendation_details(record)
        self.assertEqual(details["entry"]["point"], [2.02, 1.0])
        self.assertEqual(len(details["posterior_means"]), 5)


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
