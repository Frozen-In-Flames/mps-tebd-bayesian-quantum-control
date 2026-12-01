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
its two failing proposals. Amendment 5 (the
precision-feasibility screen and the single precision-retry
reserve, loop phase trimmed to 6) is covered by screen
tests on constructed histories and retry tests on a
sigma-scripted evaluator. Amendment 6 (ladder step 1: the
J-upper corner strip of the h faces removed from the
acquisition candidate set) is covered by mask tests, by
replays on the recorded histories whose Amendment 4/5
winner was the trap corner itself, and by a full-run
exclusion test. Amendment 7 (ladder step 2: the retry
reserve grows to 2 and the cap to 11 evaluations and
4.51 RUs) is covered by scripted two-retry and
beyond-reserve tests. Amendment 8 (ladder step 3: bar 1's
precision clause gains the 0.15 absolute floor, on Aries's
explicit authorization, prospectively) is covered by
clause tests on the recorded Amendment 7 failing draw and
on both retry-trigger bases.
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
        # Amendment 5 shape: 6 loop + 2 replication + 1
        # confirmation, the retry reserve unspent.
        self.assertEqual(evaluator.calls, 9)
        entries = record["evaluations"]
        self.assertEqual(len(entries), 9)
        phases = [(e["phase"], e["step_index"]) for e in entries]
        self.assertEqual(
            phases,
            [("opening", 0), ("opening", 1), ("opening", 2),
             ("ei_guided", 1), ("ei_guided", 2), ("ei_guided", 3),
             ("replication", 0),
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
        self.assertEqual(scoring["n_evaluations"], 9)
        self.assertAlmostEqual(scoring["total_ru_usage"], 9 * 0.41)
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
        # Only the missing steps are evaluated: three EI steps,
        # the two replication steps, and the confirmation.
        self.assertEqual(resuming.calls, 6)
        self.assertEqual(len(record["evaluations"]), 9)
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
        # Amendment 5 trims the loop phase to 6 and holds 1
        # evaluation in the retry reserve; Amendment 7
        # (ladder step 2) raises the reserve to 2 and the
        # cap to 11 evaluations and 4.51 RUs.
        self.assertEqual(hl.LOOP_BUDGET, 6)
        self.assertEqual(hl.N_REPLICATION, 2)
        self.assertEqual(hl.N_RETRY_RESERVE, 2)
        self.assertEqual(hl.TOTAL_EVALUATIONS, 11)
        self.assertEqual(hl.RU_BUDGET, 4.51)
        # Eleven evaluations at the v2.1 campaign's measured
        # 0.41 RUs land exactly on the cap once the total is
        # rounded to the measured figure's own precision.
        self.assertEqual(round(11 * 0.41, 6), hl.RU_BUDGET)
        record = hl.new_record("test")
        self.assertEqual(record["loop_budget"], 6)
        self.assertEqual(record["replication_count"], 2)
        self.assertEqual(record["retry_reserve"], 2)
        self.assertEqual(record["total_evaluations"], 11)
        self.assertEqual(record["ru_budget"], 4.51)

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
        # 6 loop + 2 replication observations feed the final
        # GP; the confirmation does not.
        self.assertEqual(len(entries), 8)
        self.assertEqual(
            len(hl.pre_replication_entries(record)), 6
        )
        details = hl.recommendation_details(record)
        self.assertEqual(len(details["posterior_means"]), 8)
        self.assertEqual(
            record["recommendation"]["observations_used"], 8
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
        self.assertEqual(hl.LOOP_BUDGET, 6)
        self.assertEqual(hl.N_REPLICATION, 2)
        self.assertEqual(hl.TOTAL_EVALUATIONS, 11)
        self.assertEqual(hl.RU_BUDGET, 4.51)
        record = hl.new_record("test")
        self.assertEqual(record["sampling_design"]["amendment"], 8)
        self.assertEqual(
            record["sampling_design"]["bar1_precision_abs_floor"],
            hl.PRECISION_ABS_FLOOR,
        )
        self.assertEqual(
            record["sampling_design"]["boundary_ei_bonus_faces"],
            "h_only",
        )
        self.assertEqual(
            record["sampling_design"]["corner_exclusion"],
            {"j_min": hl.CORNER_TRAP_J_MIN, "h_at_bound": True},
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
        # Under Amendments 4 and 5 this history's winner
        # was the h-face corner (3.0, 1.0) (EI 4.506931e-04,
        # the value pinned here before). Amendment 6
        # removes that corner from the candidate set: it is
        # the unscreened argmax, recorded as in the trap,
        # and the proposal moves to the best surviving
        # candidate, the opposite corner (0.2, 1.0).
        proposal = hl.propose_next_point_detailed(
            points, energies, sigmas
        )
        self.assertEqual(proposal["point"], (0.2, 1.0))
        self.assertAlmostEqual(
            proposal["ei"], 3.989064e-04, delta=1e-9
        )
        exclusion = proposal["screen"]["corner_exclusion"]
        self.assertTrue(exclusion["unscreened_in_trap"])
        self.assertFalse(exclusion["fallback_to_amendment5"])
        self.assertTrue(proposal["screen"]["changed_selection"])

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
        # As in the seed 1 replay: the Amendment 4 winner
        # on this history was the corner (3.0, 1.0) (EI
        # 4.361207e-11); Amendment 6 excludes it, and the
        # proposal moves to (2.58, 0.1), just inside the
        # trap's J threshold on the h lower face.
        proposal = hl.propose_next_point_detailed(
            points, energies, sigmas
        )
        self.assertEqual(proposal["point"], (2.58, 0.1))
        self.assertAlmostEqual(
            proposal["ei"], 4.186851e-11, delta=1e-14
        )
        exclusion = proposal["screen"]["corner_exclusion"]
        self.assertTrue(exclusion["unscreened_in_trap"])
        self.assertFalse(exclusion["fallback_to_amendment5"])


class ScriptedSigmaEvaluator:
    """Bowl energies with the sigma scripted per call.

    Every call returns the exact bowl value as the estimate
    (so the accuracy arm of bar 1 always passes) with the
    sigma taken from sigmas_by_call (1-based call index),
    defaulting to default_sigma. A scripted sigma above
    0.05 x |bowl| at the evaluated point fails the
    precision clause alone, which is exactly the Amendment
    5 retry trigger.
    """

    def __init__(self, sigmas_by_call, default_sigma=0.05):
        self.calls = 0
        self.sigmas_by_call = sigmas_by_call
        self.default_sigma = default_sigma

    def __call__(self, point):
        self.calls += 1
        return {
            "energy": bowl(point),
            "sigma": self.sigmas_by_call.get(
                self.calls, self.default_sigma
            ),
            "job_id": f"fake-{self.calls}",
            "ru_usage": 0.41,
            "ru_usage_is_estimate": True,
        }


class TestAmendment5ScreenAndRetry(unittest.TestCase):
    """Amendment 5: precision screen and precision-retry reserve."""

    def test_screen_skips_an_infeasible_candidate(self):
        # Constructed history (mixed feasible-band and
        # shallow observations): the unscreened argmax is
        # (2.65, 0.685) with GP posterior mean -2.4383, a
        # precision limit of 0.1219 below the 0.13 floor.
        # The screen must displace it for a feasible
        # candidate.
        points = [
            (2.637, 0.635), (1.654, 0.494), (1.366, 0.792),
            (2.554, 0.439), (0.736, 0.197), (1.825, 0.949),
        ]
        energies = [-2.797, -2.772, -1.107, -0.97, -0.333, -0.437]
        sigmas = [0.12] * 6
        proposal = hl.propose_next_point_detailed(
            points, energies, sigmas
        )
        screen = proposal["screen"]
        self.assertTrue(screen["changed_selection"])
        self.assertFalse(screen["exhausted"])
        self.assertTrue(screen["feasible"])
        self.assertEqual(screen["unscreened_point"], [2.65, 0.685])
        self.assertAlmostEqual(
            screen["unscreened_posterior_mean"], -2.4383, delta=0.01
        )
        self.assertLess(
            hl.PRECISION_FRACTION
            * abs(screen["unscreened_posterior_mean"]),
            hl.PRECISION_NOISE_FLOOR,
        )
        self.assertNotEqual(
            proposal["point"], tuple(screen["unscreened_point"])
        )
        self.assertGreaterEqual(
            screen["precision_limit_from_posterior_mean"],
            hl.PRECISION_NOISE_FLOOR,
        )
        # The wrapper returns the same screened point.
        point, _ = hl.propose_next_point(points, energies, sigmas)
        self.assertEqual(point, proposal["point"])

    def test_screen_exhausted_falls_back_to_unscreened(self):
        # All-shallow history: the GP posterior mean sits
        # near -1 everywhere, so every candidate's
        # precision limit is below the floor and the screen
        # is exhausted over the surviving set. Under
        # Amendment 5 the selection was then exactly the
        # unscreened argmax; on this history that argmax is
        # (2.72, 1.0), which Amendment 6 excludes as a trap
        # point, so the selection is the best surviving
        # candidate, (2.58, 1.0), and the floor-zeroed call
        # (every candidate feasible, the same exclusion
        # applied) selects it too.
        points = [(0.9, 0.325), (1.6, 1.0), (2.3, 1.0)]
        energies = [-1.02, -0.98, -1.05]
        sigmas = [0.12] * 3
        proposal = hl.propose_next_point_detailed(
            points, energies, sigmas
        )
        screen = proposal["screen"]
        self.assertTrue(screen["exhausted"])
        self.assertFalse(screen["feasible"])
        self.assertAlmostEqual(screen["unscreened_point"][0], 2.72)
        self.assertEqual(screen["unscreened_point"][1], 1.0)
        self.assertTrue(
            screen["corner_exclusion"]["unscreened_in_trap"]
        )
        self.assertTrue(screen["changed_selection"])
        self.assertEqual(proposal["point"], (2.58, 1.0))
        saved = hl.PRECISION_NOISE_FLOOR
        try:
            hl.PRECISION_NOISE_FLOOR = 0.0
            unscreened = hl.propose_next_point_detailed(
                points, energies, sigmas
            )
        finally:
            hl.PRECISION_NOISE_FLOOR = saved
        self.assertEqual(unscreened["point"], proposal["point"])

    def test_openings_are_not_screened(self):
        # A shallow objective (exact -1.0 everywhere) makes
        # every EI candidate precision-infeasible, yet the
        # fixed openings still run exactly as designed and
        # the EI steps record the exhausted screen.
        def shallow(point):
            return -1.0

        def evaluator(point):
            return {
                "energy": -1.0,
                "sigma": 0.05,
                "ru_usage": 0.41,
                "ru_usage_is_estimate": True,
            }

        record = hl.new_record("test")
        hl.run_loop(evaluator, shallow, record, save=lambda rec: None)
        openings = record["evaluations"][:3]
        self.assertEqual(
            [tuple(e["point"]) for e in openings],
            hl.opening_points(),
        )
        ei_entries = [
            e for e in record["evaluations"]
            if e["phase"] == "ei_guided"
        ]
        self.assertEqual(len(ei_entries), 3)
        for entry in ei_entries:
            self.assertTrue(entry["screen"]["exhausted"])
        self.assertEqual(len(record["evaluations"]), 9)

    def test_precision_limit_basis_asymmetry(self):
        entry = {
            "mitigated_energy": -2.0,
            "exact_energy": -5.0,
            "sigma": 0.20,
        }
        hw_limit, hw_basis = hl.precision_limit(entry, "hardware")
        self.assertEqual(hw_basis, "mitigated_estimate")
        # Amendment 8: the hardware-basis limit, 0.05 x 2.0
        # = 0.10 on the relative clause alone, is floored
        # at PRECISION_ABS_FLOOR.
        self.assertAlmostEqual(hw_limit, hl.PRECISION_ABS_FLOOR)
        self.assertTrue(hl.precision_failure(entry, "hardware"))
        dr_limit, dr_basis = hl.precision_limit(
            entry, "dry_run_aer_matched_noise"
        )
        self.assertEqual(dr_basis, "exact_energy")
        self.assertAlmostEqual(dr_limit, 0.25)
        self.assertFalse(
            hl.precision_failure(entry, "dry_run_aer_matched_noise")
        )

    def run_scripted(self, sigmas_by_call):
        record = hl.new_record("test")
        evaluator = ScriptedSigmaEvaluator(sigmas_by_call)
        hl.run_loop(evaluator, bowl, record, save=lambda rec: None)
        return record, evaluator

    def test_first_precision_failure_is_retried_and_replaced(self):
        # Call 1 (opening 0) draws sigma 0.30 against a
        # precision limit of 0.1998 at that point: the
        # reserve re-measures it, and the retry replaces it.
        record, evaluator = self.run_scripted({1: 0.30})
        self.assertEqual(evaluator.calls, 10)
        entries = record["evaluations"]
        self.assertEqual(len(entries), 10)
        failed, retry = entries[0], entries[1]
        self.assertTrue(failed["superseded_by_retry"])
        self.assertFalse(failed["bar1"]["precision_ok"])
        self.assertTrue(retry["is_retry"])
        self.assertEqual(retry["retry_of"]["phase"], "opening")
        self.assertEqual(retry["point"], failed["point"])
        self.assertEqual(retry["precision_limit_basis"], "exact_energy")
        self.assertAlmostEqual(retry["precision_limit"], 0.1998, places=3)
        # The active entry for the step is the retry draw,
        # and the GP-facing entry sets exclude the failed one.
        self.assertIs(hl.find_entry(record, "opening", 0), retry)
        self.assertEqual(len(hl.loop_entries(record)), 8)
        self.assertNotIn(failed, hl.loop_entries(record))
        state = record["retry_reserve_state"]
        self.assertTrue(state["used"])
        self.assertEqual(state["used_count"], 1)
        self.assertEqual(state["spent_on"][0]["phase"], "opening")
        # Scoring: bar 1 reads the evaluations as finally
        # recorded (all pass), while the RU total is as
        # measured and counts the superseded job too.
        hl.score_run(record, bowl, grid=(21, 19))
        scoring = record["scoring"]
        self.assertTrue(scoring["bar1_all_passed"])
        self.assertEqual(scoring["superseded_by_retry_count"], 1)
        self.assertEqual(scoring["bar1_evaluations_of_record"], 9)
        self.assertAlmostEqual(scoring["total_ru_usage"], 10 * 0.41)
        self.assertTrue(scoring["within_ru_budget"])

    def test_second_precision_failure_stands(self):
        # Superseded by Amendment 7 in behavior: with a
        # 2-retry reserve the second failure is retried
        # too. The two-retry and beyond-reserve behavior
        # is pinned in TestAmendment7SecondRetry below.
        # What this test still pins under the raised cap:
        # two scripted failures at calls 1 and 4 are both
        # re-measured, and the run totals 11 evaluations.
        record, evaluator = self.run_scripted({1: 0.30, 4: 0.30})
        self.assertEqual(evaluator.calls, 11)
        retries = [
            e for e in record["evaluations"] if e.get("is_retry")
        ]
        self.assertEqual(len(retries), 2)
        opening2 = hl.find_entry(record, "opening", 2)
        self.assertTrue(opening2["is_retry"])
        self.assertAlmostEqual(opening2["sigma"], 0.05)
        hl.score_run(record, bowl, grid=(21, 19))
        self.assertTrue(record["scoring"]["bar1_all_passed"])
        self.assertAlmostEqual(
            record["scoring"]["total_ru_usage"], 11 * 0.41
        )
        self.assertTrue(record["scoring"]["within_ru_budget"])

    def test_retry_draw_that_fails_precision_stands(self):
        # The retry itself draws sigma 0.30: it becomes the
        # evaluation of record and is not retried again,
        # and it does not consume the second retry either
        # (Amendment 7: a step is retried at most once).
        record, evaluator = self.run_scripted({1: 0.30, 2: 0.30})
        self.assertEqual(evaluator.calls, 10)
        active = hl.find_entry(record, "opening", 0)
        self.assertTrue(active["is_retry"])
        self.assertAlmostEqual(active["sigma"], 0.30)
        self.assertFalse(active.get("superseded_by_retry", False))
        self.assertEqual(
            record["retry_reserve_state"]["used_count"], 1
        )
        hl.score_run(record, bowl, grid=(21, 19))
        self.assertFalse(record["scoring"]["bar1_all_passed"])

    def test_confirmation_is_never_retried(self):
        # Calls 1-8 are clean; call 9, the confirmation,
        # draws sigma 0.30 and fails the precision clause.
        # The reserve is still unspent and stays unspent:
        # the confirmation is the verdict, not an input.
        record, evaluator = self.run_scripted({9: 0.30})
        self.assertEqual(evaluator.calls, 9)
        self.assertEqual(len(record["evaluations"]), 9)
        confirmation = record["evaluations"][-1]
        self.assertEqual(confirmation["phase"], "confirmation")
        self.assertAlmostEqual(confirmation["sigma"], 0.30)
        self.assertFalse(confirmation["bar1"]["precision_ok"])
        self.assertFalse(
            any(e.get("is_retry") for e in record["evaluations"])
        )
        self.assertFalse(record["retry_reserve_state"]["used"])


class TestAmendment6CornerExclusion(unittest.TestCase):
    """Amendment 6 (ladder step 1): the corner trap is excluded."""

    def test_trap_mask_marks_only_the_corner_strip(self):
        candidates = [
            (3.0, 1.0), (2.6, 1.0), (2.62, 0.1), (2.66, 1.0),
            (2.59, 1.0), (3.0, 0.865), (2.3, 1.0), (0.2, 1.0),
            (3.0, 0.55),
        ]
        self.assertEqual(
            hl.corner_trap_mask(candidates).tolist(),
            [True, True, True, True,
             False, False, False, False, False],
        )
        # On the full boundary candidate set the strip is
        # the J >= 2.6 ends of the two h faces (plus their
        # corner instances on the J faces); the openings
        # are never in the trap.
        boundary = hl.boundary_candidates()
        mask = hl.corner_trap_mask(boundary)
        self.assertTrue(bool(mask.any()))
        for point, flagged in zip(boundary, mask):
            if flagged:
                self.assertGreaterEqual(
                    point[0], hl.CORNER_TRAP_J_MIN
                )
                self.assertIn(point[1], hl.BOUNDS[1])
        for point in hl.opening_points():
            self.assertFalse(
                bool(hl.corner_trap_mask([point])[0])
            )

    def test_trap_stays_excluded_when_the_screen_is_exhausted(self):
        # The Amendment 5 seed 1 openings, whose EI winner
        # is the trap corner (3.0, 1.0). With the noise
        # floor raised past every candidate's precision
        # limit, the screen is exhausted; Amendment 6 still
        # excludes the trap, so the selection is the best
        # surviving candidate, not the unscreened argmax.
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
        saved = hl.PRECISION_NOISE_FLOOR
        try:
            hl.PRECISION_NOISE_FLOOR = 10.0
            proposal = hl.propose_next_point_detailed(
                points, energies, sigmas
            )
        finally:
            hl.PRECISION_NOISE_FLOOR = saved
        screen = proposal["screen"]
        self.assertTrue(screen["exhausted"])
        self.assertTrue(
            screen["corner_exclusion"]["unscreened_in_trap"]
        )
        self.assertFalse(
            screen["corner_exclusion"]["fallback_to_amendment5"]
        )
        self.assertFalse(bool(
            hl.corner_trap_mask([proposal["point"]])[0]
        ))

    def test_full_run_never_evaluates_a_trap_point(self):
        record = hl.new_record("test")
        hl.run_loop(
            FakeEvaluator(), bowl, record, save=lambda rec: None
        )
        self.assertGreaterEqual(
            record["sampling_design"]["amendment"], 6
        )
        for entry in record["evaluations"]:
            self.assertFalse(
                bool(hl.corner_trap_mask([entry["point"]])[0]),
                f"trap point evaluated: {entry['point']}",
            )
        ei_entries = [
            e for e in record["evaluations"]
            if e["phase"] == "ei_guided"
        ]
        self.assertEqual(len(ei_entries), 3)
        for entry in ei_entries:
            self.assertIn("corner_exclusion", entry["screen"])
            self.assertGreater(
                entry["screen"]["corner_exclusion"]
                ["excluded_count"],
                0,
            )


class TestAmendment7SecondRetry(unittest.TestCase):
    """Amendment 7 (ladder step 2): two precision retries."""

    def run_scripted(self, sigmas_by_call):
        record = hl.new_record("test")
        evaluator = ScriptedSigmaEvaluator(sigmas_by_call)
        hl.run_loop(evaluator, bowl, record, save=lambda rec: None)
        return record, evaluator

    def test_two_retries_spent_on_two_steps(self):
        # Calls 1 and 4 (openings 0 and 2) draw sigma 0.30
        # and are each re-measured once; the reserve state
        # lists both expenditures.
        record, evaluator = self.run_scripted({1: 0.30, 4: 0.30})
        self.assertEqual(evaluator.calls, 11)
        self.assertEqual(len(record["evaluations"]), 11)
        state = record["retry_reserve_state"]
        self.assertEqual(state["count"], 2)
        self.assertEqual(state["used_count"], 2)
        self.assertTrue(state["used"])
        self.assertEqual(
            [(s["phase"], s["step_index"]) for s in state["spent_on"]],
            [("opening", 0), ("opening", 2)],
        )
        superseded = [
            e for e in record["evaluations"]
            if e.get("superseded_by_retry")
        ]
        self.assertEqual(len(superseded), 2)
        hl.score_run(record, bowl, grid=(21, 19))
        scoring = record["scoring"]
        self.assertTrue(scoring["bar1_all_passed"])
        self.assertEqual(scoring["superseded_by_retry_count"], 2)
        self.assertAlmostEqual(scoring["total_ru_usage"], 4.51)
        self.assertTrue(scoring["within_ru_budget"])

    def test_failure_beyond_the_reserve_stands(self):
        # Three scripted precision failures: calls 1 and 4
        # spend the two retries; the third failing draw
        # (call 7, an EI step) has no reserve left and
        # stands as the evaluation of record.
        record, evaluator = self.run_scripted(
            {1: 0.30, 4: 0.30, 7: 0.30}
        )
        self.assertEqual(evaluator.calls, 11)
        retries = [
            e for e in record["evaluations"] if e.get("is_retry")
        ]
        self.assertEqual(len(retries), 2)
        failing = [
            e for e in record["evaluations"]
            if not e["bar1"]["passed"]
            and not e.get("superseded_by_retry")
        ]
        self.assertEqual(len(failing), 1)
        self.assertAlmostEqual(failing[0]["sigma"], 0.30)
        hl.score_run(record, bowl, grid=(21, 19))
        self.assertFalse(record["scoring"]["bar1_all_passed"])


class TestAmendment8PrecisionFloor(unittest.TestCase):
    """Amendment 8 (ladder step 3): the precision floor.

    This amendment changes a pre-stated bar on Aries's
    explicit authorization (Nov 30, 2026, 23:43 CST),
    prospectively. The Amendment 1 to 7 rehearsal records
    stand under the original clause; these tests pin the
    amended clause only.
    """

    def test_recorded_amendment7_failure_passes_the_floor(self):
        # The single failure of the Amendment 7 record:
        # the (0.2, 1.0) retry draw, mitigated -1.4373,
        # sigma 0.1481, exact -1.4118. Under the original
        # clause its limit was 0.0706; under the amended
        # clause the limit is the 0.15 floor and the draw
        # passes both arms. (A clause test on the recorded
        # numbers, not a rescoring of the Amendment 7
        # record, whose verdict stands.)
        check = hl.bar1_check(-1.4373, 0.1481, -1.4118)
        self.assertAlmostEqual(
            check["precision_limit"], hl.PRECISION_ABS_FLOOR
        )
        self.assertTrue(check["precision_ok"])
        self.assertTrue(check["passed"])

    def test_floor_still_binds_a_genuinely_noisy_draw(self):
        # Sigma 0.20 at the same low-|E| point exceeds the
        # floor: the clause still fails it, and every
        # spike in the Amendment 3 to 7 records (0.21 to
        # 0.64) exceeds the floor as well.
        check = hl.bar1_check(-1.4118, 0.20, -1.4118)
        self.assertFalse(check["precision_ok"])
        self.assertFalse(check["passed"])
        for sigma in (0.2102, 0.2790, 0.2949, 0.4887, 0.6390):
            self.assertFalse(
                hl.bar1_check(-1.4118, sigma, -1.4118)["precision_ok"]
            )

    def test_relative_clause_still_governs_at_large_energies(self):
        # At |E| = 5.0 the relative limit, 0.25, is above
        # the floor and remains the binding limit.
        check = hl.bar1_check(-5.0, 0.26, -5.0)
        self.assertAlmostEqual(check["precision_limit"], 0.25)
        self.assertFalse(check["precision_ok"])
        check = hl.bar1_check(-5.0, 0.24, -5.0)
        self.assertTrue(check["precision_ok"])

    def test_accuracy_arm_is_unchanged_by_the_floor(self):
        # A precise but badly biased estimate still fails
        # on the accuracy arm alone.
        check = hl.bar1_check(-4.0, 0.05, -5.4267)
        self.assertTrue(check["precision_ok"])
        self.assertFalse(check["passed"])
        self.assertGreater(check["abs_error"], check["bar"])

    def test_retry_trigger_uses_the_floored_clause(self):
        # Both trigger bases floor alike: at |basis| = 1.0
        # the relative limit would be 0.05; the floored
        # limit is 0.15, so sigma 0.14 triggers no retry
        # and sigma 0.16 does, on either basis.
        for mode in ("hardware", "dry_run_aer_matched_noise"):
            entry = {
                "mitigated_energy": -1.0,
                "exact_energy": -1.0,
                "sigma": 0.14,
            }
            limit, _ = hl.precision_limit(entry, mode)
            self.assertAlmostEqual(limit, hl.PRECISION_ABS_FLOOR)
            self.assertFalse(hl.precision_failure(entry, mode))
            entry["sigma"] = 0.16
            self.assertTrue(hl.precision_failure(entry, mode))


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
