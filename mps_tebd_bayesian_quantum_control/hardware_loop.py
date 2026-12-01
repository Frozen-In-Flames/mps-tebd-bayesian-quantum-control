"""Hardware-in-the-loop Bayesian optimization driver (v2.2).

The v1/v2 optimization loops (optimizer.py, optimizer2d.py)
evaluate a classical objective. This module drives the same
GP/EI discipline with the objective replaced by an injected
evaluator whose every call is one error-mitigated hardware
energy estimate (the frozen v2.1 campaign pipeline), consumed
by the GP together with its measured bootstrap sigma as known
per-point observation noise.

The objective is the v2 multi-parameter objective at N = 5:
evolve the GHZ state under H(J_mult, h) for t = 1.0 and
measure the expectation of the fixed target Hamiltonian
H(J = 1.0, h = 1.0) of the evolved state. The loop only ever
sees evaluator outputs; exact energies enter afterwards,
through the bar checks and the classical scoring, never
through a proposal.

Loop shape, per the v2.2 design sheet as amended:

- opening: the three Amendment 3 opening points of the
  bounds box in normalized coordinates, (0.25, 0.25),
  (0.50, 1.00), and (0.75, 1.00), two of them exactly on
  the h upper boundary;
- then EI-guided points (GaussianProcessND with the
  evaluations' bootstrap sigmas as known observation noise,
  xi and grid as in the classical ND loop, plus the
  Amendment 3 boundary-aware candidate set, its selection
  bonus restricted to the h faces by Amendment 4, and the
  Amendment 5 precision-feasibility screen) until the
  loop budget of 6 evaluations is spent;
- replication round (Amendment 2): the distinct loop
  points are ranked by GP posterior mean under a fit on the
  loop observations only, the top 2 are re-measured with
  independent evaluations, and the replicates are folded
  into the GP as additional observations;
- recommendation: the evaluated point with the lowest GP
  posterior mean under the refit GP (Amendment 1 rule,
  applied to loop plus replication observations),
  confirmed by one repeat evaluation.

Amendment 1 (design sheet, after rehearsal 1): the original
rule, argmin of the raw mitigated estimates, is a winner's
curse estimator at sigma around 0.12: the point that drew
the luckiest fluctuation wins, and rehearsal 1's recommended
point scored 0.384 from the grid optimum against the 0.15
bar while a noiseless control of the same machinery passed
at 0.086. The recommendation is therefore the evaluated
point whose GaussianProcessND posterior mean, fitted on all
loop observations with their known noise variances, is
lowest: the noise-aware estimate that pools every
observation instead of crowning one fluctuation.

Amendment 2 (design sheet, Nov 30, 2026, after rehearsal 2
also failed bar 2 under the Amendment 1 rule): the binding
constraint is estimator noise against evaluation count, so
the budget grows and the leading contenders are replicated.
The loop budget rises from 5 to 7 evaluations and the top
2 distinct loop points by posterior mean are re-measured
once each before the recommendation. The option Aries's
decision approved carried 8 loop evaluations, but 8 loop
plus 2 replication plus 1 confirmation is 11 evaluations,
4.51 RUs at the v2.1 campaign's measured 0.41 RUs per
evaluation, over the approved cap of about 4.1 RUs; the
loop phase is trimmed by one evaluation to hold the cap.
Total: 7 loop + 2 replication + 1 confirmation = 10
evaluations, 4.10 RUs estimated. Bars 1 and 2 are
unchanged.

Amendment 3 (design sheet, Nov 30, 2026, after the
Amendment 2 rehearsal gate failed): the identification
failure is fixed (the recommended point was the best
evaluated point in all five Amendment 2 seeds); the
binding failure is coverage. The exact optimum sits at
(2.02, 1.0), on the h = 1.0 boundary, and in the three
failing seeds EI never sampled within 0.15 of it. Only
the sampling design changes, inside the same 10
evaluations and 4.1 RUs: the opening grows from the 2
interior quarter points to 3 points, two of them on the
h = 1.0 boundary spread across J, and the EI candidate
set gains the faces of the bounds box with a selection
bonus (see propose_next_point). The evaluator is
untouched: a targeted shot boost for low-|E| points was
considered for the bar 1 precision clause and not
applied, because the frozen evaluator's shot count is a
campaign constant; the 0.41 RUs per evaluation is the
measured cost at that shot count, and 10 evaluations
already total exactly the 4.1 RU cap, so a boost would
break the cap the amendment must hold (design sheet,
Amendment 3, item (c)).

Amendment 4 (design sheet, Nov 30, 2026, after the
Amendment 3 two-set rehearsal gate failed on Set A
alone): coverage is fixed (bar 2 passed 10 of 10 seeds,
Set B passed the full gate), but the two Set A bar 1
failures are both precision-clause failures at EI
proposals on the J = 3.0 edge face, (3.0, 0.854) and
(3.0, 0.865), where the mitigated estimates carry sigma
0.34 to 0.42, roughly three times the typical 0.11 to
0.13, so the frozen evaluator cannot meet the relative
precision clause there. The Amendment 3 bonus treated
every face alike and pushed the sampler onto that face.
Only the acquisition's boundary handling changes: the
bonus now applies only to candidates on the h faces,
and J-face candidates compete at raw EI (see
boundary_bonus_mask and propose_next_point). A replay of
the two failing proposals on their recorded histories,
recorded in the design sheet, shows both were selected
only because of the bonus; the conditional exclusion of
J-upper-face candidates held in reserve was therefore
not adopted. Bars, budget, evaluator, openings,
recommendation rule, and replication round are
unchanged.

Amendment 5 (design sheet, Nov 30, 2026, after the
Amendment 4 gate failed on Set A bar 1 alone, bar 2
again 10 of 10): every failure since Amendment 2 is the
precision clause, by two mechanisms: points where
0.05 |E| falls below the evaluator's absolute noise
floor, so no draw can reliably pass (the (0.2, 1.0)
corner, limit 0.0706 against typical sigma 0.11 to
0.13), and occasional sigma spikes at ordinary points
((3.0, 1.0) drew sigma 0.6390 and then, repeated in the
same seed, 0.1201). The protocol gains two rules, bars
and budget unchanged. Screening: propose_next_point
must not select a candidate whose precision limit from
its GP posterior mean, 0.05 |mu|, is below the noise
floor PRECISION_NOISE_FLOOR = 0.13 while any feasible
candidate exists; if every candidate is infeasible it
selects as before and records the screen as exhausted.
The fixed openings are not screened (their exact
precision limits, 0.2549 to 0.2667, are roughly twice
the floor; design sheet). Retry reserve: the loop
phase is trimmed from 7 to 6 evaluations and 1
evaluation is held in reserve; the first loop or
replication evaluation whose returned sigma exceeds
its precision limit is re-measured once with a fresh
draw, the re-measurement replaces it in the GP and the
record, and the failed draw stays in the record marked
superseded_by_retry. Only one retry exists, a second
precision failure stands, and the confirmation is
never retried. In rehearsal the retry trigger checks
sigma against 0.05 |E_exact|; in hardware mode, where
no exact energy exists at decision time, it checks
against 0.05 |mitigated estimate| (see
precision_failure). Total stays at most 10 evaluations
and 4.1 RUs; an unspent reserve leaves a 9-evaluation
run, with the RU total recorded as measured.

Amendment 6 (design sheet, Nov 30, 2026, ladder step 1
of Aries's ordered fallback authorization of 23:43 CST,
after the Amendment 5 gate failed on Set A bar 1 alone,
bar 1 of record 89 of 90, bar 2 10 of 10 for the third
consecutive amendment): the remaining failure mode is
confined to one named point class, the J-upper corners
of the h faces, above all (3.0, 1.0), where the
evaluator's sigma is heavy-tailed enough that two
consecutive draws can both spike past the precision
limit (Amendment 5 seed 4: 0.2474, then the retry's
0.4887, against 0.2305), and every bar 1 failure since
Amendment 3 sits at that corner or on the J = 3.0 face.
The corner's exact energy is -4.6091, far from the
optimum, and no winning recommendation in any amendment
has used J above 2.3. Only the acquisition's candidate
set changes: candidates with J at or above
CORNER_TRAP_J_MIN = 2.6 and h at a bound are removed
from selection (corner_trap_mask), ahead of and with
precedence over the Amendment 5 screen; only if the
removal emptied the candidate set would the Amendment 5
behavior apply unchanged, and that fallback is recorded
when it occurs. A trap point can therefore never be
evaluated at all. Bars, budget, evaluator, openings,
screen, retry reserve, recommendation rule, and
replication round are unchanged.

Amendment 7 (design sheet, Nov 30, 2026, ladder step 2
of Aries's ordered fallback authorization of 23:43 CST,
after the Amendment 6 gate failed on Set A bar 1 alone):
the corner exclusion closed the J-upper failure class,
but Set A seed 1 spent the single retry on the low-|E|
corner (0.2, 1.0), whose precision limit sits below the
noise floor and which no retry can rescue, leaving a
second, ordinary precision-only miss at (0.9, 0.1) with
no reserve to re-measure it. The cap therefore rises,
as the ladder's second step authorized: the retry
reserve grows from 1 to 2 retries under the identical
rule (the next precision-failing loop or replication
draw, a step retried at most once, the confirmation
never retried), and the budget becomes at most 11
evaluations and at most 4.51 RUs. The record's
retry_reserve_state now lists each expenditure. Bars 1
and 2, the evaluator, the openings, the screen, and the
corner exclusion are unchanged.

Amendment 8 (design sheet, Nov 30, 2026, ladder step 3
of Aries's ordered fallback authorization of 23:43 CST,
after the Amendment 7 gate failed on Set A bar 1 by the
single structurally infeasible (0.2, 1.0) draw): THIS
AMENDMENT CHANGES A PRE-STATED BAR, on Aries's explicit
authorization, prospectively, before any hardware run;
the failures recorded under Amendments 1 to 7 stand as
recorded under the original clause and are not
rescored. Bar 1's precision clause becomes sigma <=
max(0.05 |E_exact|, PRECISION_ABS_FLOOR) with
PRECISION_ABS_FLOOR = 0.15, just above the frozen
evaluator's demonstrated typical sigma of 0.11 to 0.13,
so the clause still binds on genuinely noisy draws and
stops demanding a sub-noise-floor precision at low-|E|
points. The accuracy arm is unchanged and binds
absolutely. The amended clause applies to the bar 1
check, the retry trigger (both bases), and the
hardware campaign alike. Everything else is unchanged.

Bars, as amended through Amendment 8: bar 1, per
evaluation,
|E_mit - E_exact(point)| <= max(3 sigma, 0.05 |E_exact|)
with sigma <= max(0.05 |E_exact|, 0.15); bar 2, the
exact energy at the recommended point within 0.15 of
the dense-grid exact optimum over the same bounds;
budget (as revised by Amendment 2 and raised by
Amendment 7), at most 11 evaluations total and at most
4.51 RUs.

The driver is evaluator-agnostic: the caller injects
evaluate(point) -> {"energy", "sigma", ...} (extras are
merged into the evaluation record) and exact_energy(point).
Records are plain dicts, JSON-friendly, and the driver is
restart-safe: steps already present in the record are reused
instead of re-evaluated, which is what lets the hardware
runner write the record incrementally after each job and
resume after an interruption without re-spending QPU time.
"""

import numpy as np

from .gp import GaussianProcessND, expected_improvement

BOUNDS = [(0.2, 3.0), (0.1, 1.0)]
J0 = 1.0
TARGET_J_MULTIPLIER = 1.0
TARGET_H_FIELD = 1.0
LOOP_BUDGET = 6
N_OPENING = 3
OPENING_FRACTIONS = ((0.25, 0.25), (0.50, 1.00), (0.75, 1.00))
BOUNDARY_EI_BONUS = 0.5
BOUNDARY_GRID_PER_DIM = 81
N_REPLICATION = 2
N_RETRY_RESERVE = 2
TOTAL_EVALUATIONS = (
    LOOP_BUDGET + N_REPLICATION + 1 + N_RETRY_RESERVE
)
PRECISION_FRACTION = 0.05
PRECISION_ABS_FLOOR = 0.15
PRECISION_NOISE_FLOOR = 0.13
CORNER_TRAP_J_MIN = 2.6
BAR2_TOLERANCE = 0.15
RU_BUDGET = 4.51
XI = 0.01
GRID_PER_DIM = 41
SCORING_GRID = (41, 37)
RECOMMENDATION_RULE = "gp_posterior_mean"


def opening_points(bounds=BOUNDS):
    """The Amendment 3 boundary-covering opening points.

    OPENING_FRACTIONS in normalized coordinates: (0.25,
    0.25), (0.50, 1.00), (0.75, 1.00). On the default bounds
    that is (0.9, 0.325), (1.6, 1.0), (2.3, 1.0): two points
    exactly on the h upper boundary, spread across J, plus
    one interior anchor, so the GP starts with evidence
    along the boundary where the Amendment 2 record showed
    the optimum lives. Deterministic by construction rather
    than drawn from a seed.
    """
    return [
        tuple(
            float(lo + frac * (hi - lo))
            for frac, (lo, hi) in zip(fractions, bounds)
        )
        for fractions in OPENING_FRACTIONS
    ]


def boundary_candidates(bounds=BOUNDS,
                        grid_per_dim=BOUNDARY_GRID_PER_DIM):
    """The faces of the bounds box as EI candidates.

    Every point has at least one coordinate exactly on a
    bound: for each dimension and each side, the face is
    sampled at grid_per_dim points along the free
    coordinates (corners appear once per adjoining face).
    On the default bounds this includes the h = 1.0 edge
    across J and both J edges across h, at finer resolution
    than the interior EI grid.
    """
    candidates = []
    for dim, (lo, hi) in enumerate(bounds):
        for side in (lo, hi):
            for value in np.linspace(
                bounds[1 - dim][0], bounds[1 - dim][1], grid_per_dim
            ):
                point = [0.0, 0.0]
                point[dim] = float(side)
                point[1 - dim] = float(value)
                candidates.append(tuple(point))
    return candidates


def boundary_bonus_mask(candidates, bounds=BOUNDS):
    """Which boundary candidates carry the EI bonus.

    Amendment 4: the bonus applies only to candidates on
    the h faces, those whose h coordinate (dimension 1)
    sits at its lower or upper bound. The Amendment 3
    rehearsal showed the optimum on the h upper face,
    where the estimator's precision holds, and its only
    bar 1 failures were bonus-pushed proposals on the
    J = 3.0 edge face, where the estimator's sigma runs
    about three times typical and the relative precision
    clause cannot be met. J-face candidates stay in the
    set at raw EI. A corner belongs to both an h face and
    a J face; its h-face instance carries the bonus.
    Candidates are constructed with the exact bound
    floats, so the comparison is exact.
    """
    points = np.asarray(candidates, dtype=float)
    h_lo, h_hi = (float(v) for v in bounds[1])
    return (points[:, 1] == h_lo) | (points[:, 1] == h_hi)


def corner_trap_mask(points, bounds=BOUNDS):
    """Which candidates Amendment 6 removes from selection.

    The trap is the J-upper corner strip of the h faces:
    J at or above CORNER_TRAP_J_MIN with h at its lower or
    upper bound. Every bar 1 failure since Amendment 3 sits
    at (3.0, 1.0) or on the J = 3.0 face, where the frozen
    evaluator's sigma is heavy-tailed (draws of 0.6390 and
    0.4887 against a precision limit of 0.2305 in the
    Amendment 4 and 5 records), while the corner's exact
    energy, -4.6091, is far from the grid optimum -5.4555
    and no winning recommendation in any amendment has
    used J above 2.3. The h comparison uses a small
    tolerance because the interior EI grid reaches the
    bounds through the GP's unscaling rather than by
    construction; the boundary candidates carry the exact
    bound floats and match either way.
    """
    pts = np.asarray(points, dtype=float)
    h_lo, h_hi = (float(v) for v in bounds[1])
    on_h_bound = (np.abs(pts[:, 1] - h_lo) <= 1e-9) | (
        np.abs(pts[:, 1] - h_hi) <= 1e-9
    )
    return (pts[:, 0] >= CORNER_TRAP_J_MIN) & on_h_bound


def evaluation_parameters(point):
    """Map a loop point to evaluator and estimator parameters.

    The evolution parameters are the point itself; the target
    Hamiltonian coefficients are the fixed target (J = 1.0,
    h = 1.0) at every point. This mapping is the single place
    where the two meet, so the parameterization cannot drift:
    the measured expectations always come from the evolution
    at the point, and the energy coefficients always belong
    to the target.
    """
    j_multiplier, h_field = (float(v) for v in point)
    return {
        "j_multiplier": j_multiplier,
        "j0": J0,
        "h_field": h_field,
        "target_j_coupling": TARGET_J_MULTIPLIER * J0,
        "target_h_field": TARGET_H_FIELD,
    }


def bar1_check(estimate, sigma, exact_energy):
    """The v2.1 convergence bar applied to one evaluation.

    |estimate - exact| <= max(3 sigma, 0.05 |exact|) and the
    precision clause sigma <= max(0.05 |exact|,
    PRECISION_ABS_FLOOR), which keeps an uncertain estimate
    from passing on the width of its own error bars. The
    absolute floor is Amendment 8 (ladder step 3, Aries's
    authorization of Nov 30, 2026): the original relative
    clause demanded, at low-|E| points, a precision below
    the frozen evaluator's demonstrated noise floor
    anywhere in the space, so it measured the point's
    energy magnitude rather than the draw's quality. The
    accuracy arm is unchanged and binds absolutely.
    """
    bar = max(3.0 * sigma, PRECISION_FRACTION * abs(exact_energy))
    abs_error = abs(estimate - exact_energy)
    precision_limit = max(
        PRECISION_FRACTION * abs(exact_energy), PRECISION_ABS_FLOOR
    )
    precision_ok = bool(sigma <= precision_limit)
    return {
        "bar": float(bar),
        "abs_error": float(abs_error),
        "precision_limit": float(precision_limit),
        "precision_ok": precision_ok,
        "passed": bool(abs_error <= bar and precision_ok),
    }


def bar2_check(recommended_exact, optimum_exact,
               tolerance=BAR2_TOLERANCE):
    """Recommendation quality: exact gap to the grid optimum."""
    gap = float(recommended_exact - optimum_exact)
    return {
        "gap": gap,
        "tolerance": float(tolerance),
        "passed": bool(gap <= tolerance),
    }


def precision_limit(entry, mode):
    """The retry trigger's precision limit for one draw.

    Returns (limit, basis). In rehearsal scoring the basis
    is the bar's own exact energy: the limit is
    PRECISION_FRACTION x |E_exact|. In hardware mode the
    loop has no exact energy when it must decide, so the
    basis is the draw's own mitigated estimate. Bar 1
    itself is always scored against the exact energy; the
    asymmetry is in the retry trigger only (design sheet,
    Amendment 5). Amendment 8 floors both bases alike at
    PRECISION_ABS_FLOOR, exactly as in bar1_check, so the
    trigger and the bar apply the same clause.
    """
    if mode == "hardware":
        basis_value = abs(float(entry["mitigated_energy"]))
        basis = "mitigated_estimate"
    else:
        basis_value = abs(float(entry["exact_energy"]))
        basis = "exact_energy"
    return (
        max(PRECISION_FRACTION * basis_value, PRECISION_ABS_FLOOR),
        basis,
    )


def precision_failure(entry, mode):
    """Whether one draw's sigma exceeds its precision limit.

    This is the precision clause of bar 1 as the loop can
    check it at decision time (see precision_limit): the
    trigger for the Amendment 5 retry reserve.
    """
    limit, _ = precision_limit(entry, mode)
    return bool(float(entry["sigma"]) > limit)


def propose_next_point_detailed(points, energies, sigmas,
                                bounds=BOUNDS, xi=XI,
                                grid_per_dim=GRID_PER_DIM):
    """Next EI-guided point, with the Amendment 5 screen record.

    The repo's GaussianProcessND, conditioned on the evaluated
    points with each evaluation's bootstrap sigma as known
    observation noise (noise_variances = sigma^2), then
    Expected Improvement maximization over two candidate
    sets: the same interior grid the classical ND loop uses
    (grid_per_dim points per dimension, bounds included),
    and the Amendment 3 boundary candidate set (the faces
    of the bounds box, boundary_candidates). A boundary
    candidate's EI is multiplied by (1 + BOUNDARY_EI_BONUS)
    for selection only, encoding the sampling prior the
    Amendment 2 record supports: this objective's optimum
    can sit on the boundary, and a pure interior EI
    discipline under-samples the faces. Amendment 4
    restricts the bonus to the candidates on the h faces
    (boundary_bonus_mask): the Amendment 3 record showed
    the optimum on the h upper face and its only bar 1
    failures on the bonus-pushed J edge face, where the
    estimator cannot meet the precision clause. J-face
    candidates compete at raw EI, so a J-edge point still
    wins when its raw EI genuinely beats every other
    score. An interior point still wins whenever its raw
    EI beats every adjusted boundary EI.

    Amendment 5 screening: a candidate is
    precision-infeasible if PRECISION_FRACTION x |GP
    posterior mean at the candidate| is below
    PRECISION_NOISE_FLOOR, the top of the evaluator's
    demonstrated typical sigma range (0.11 to 0.13 across
    the Amendment 2 to 4 rehearsal records). An infeasible
    candidate is not selected while any feasible candidate
    exists; if every candidate is infeasible, the
    unscreened argmax is selected and the screen is
    recorded as exhausted, so the screen can never stall
    the loop.

    Amendment 6 corner exclusion: candidates in the
    J-upper corner strip of the h faces (corner_trap_mask:
    J >= CORNER_TRAP_J_MIN with h at a bound) are removed
    from selection before the screen applies, and stay
    removed even when the screen is exhausted over the
    surviving set; only if the removal emptied the
    candidate set entirely does the Amendment 5 behavior
    apply unchanged, recorded as the exclusion's
    fallback_to_amendment5 flag. The screen record's
    "corner_exclusion" entry states how many candidates
    were removed and whether the unscreened argmax sat in
    the trap. Returns a dict with the chosen point, its
    raw (unadjusted) EI, and a "screen" record stating
    the chosen candidate's posterior mean and feasibility
    and, when the screen acted, the unscreened argmax it
    displaced. Deterministic in the history.
    """
    xs = np.array([tuple(float(v) for v in p) for p in points])
    ys = np.array([float(e) for e in energies], dtype=float)
    noise = np.array([float(s) for s in sigmas], dtype=float) ** 2
    gp = GaussianProcessND().fit(
        xs, ys, bounds, noise_variances=noise
    )
    f_best = float(np.min(ys))
    dims = len(bounds)
    axes = [
        np.linspace(0.0, 1.0, grid_per_dim) for _ in range(dims)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    u_grid = np.stack([m.ravel() for m in mesh], axis=1)
    interior = gp._unscale(u_grid)
    mu_interior, sigma_interior = gp.predict(interior)
    ei_interior = expected_improvement(
        mu_interior, sigma_interior, f_best, xi=xi
    )
    boundary = np.array(boundary_candidates(bounds), dtype=float)
    mu_boundary, sigma_boundary = gp.predict(boundary)
    ei_boundary = expected_improvement(
        mu_boundary, sigma_boundary, f_best, xi=xi
    )
    score_boundary = ei_boundary.copy()
    bonus = boundary_bonus_mask(boundary, bounds)
    score_boundary[bonus] *= 1.0 + BOUNDARY_EI_BONUS
    all_points = np.vstack([interior, boundary])
    all_mu = np.concatenate([mu_interior, mu_boundary])
    all_raw_ei = np.concatenate([ei_interior, ei_boundary])
    all_scores = np.concatenate([ei_interior, score_boundary])
    feasible = (
        PRECISION_FRACTION * np.abs(all_mu) >= PRECISION_NOISE_FLOOR
    )
    trap = corner_trap_mask(all_points, bounds)
    surviving = ~trap
    unscreened = int(np.argmax(all_scores))
    selectable = feasible & surviving
    trap_fallback = False
    if bool(selectable.any()):
        masked = np.where(selectable, all_scores, -np.inf)
        index = int(np.argmax(masked))
        exhausted = False
    elif bool(surviving.any()):
        # Every surviving candidate is precision-infeasible:
        # the screen is exhausted over the surviving set,
        # and the trap stays excluded (Amendment 6 takes
        # precedence over the screen's fallback).
        masked = np.where(surviving, all_scores, -np.inf)
        index = int(np.argmax(masked))
        exhausted = True
    elif bool(feasible.any()):
        # The removal emptied the candidate set: the
        # Amendment 5 behavior applies unchanged.
        masked = np.where(feasible, all_scores, -np.inf)
        index = int(np.argmax(masked))
        exhausted = False
        trap_fallback = True
    else:
        index = unscreened
        exhausted = True
        trap_fallback = True
    changed = bool(index != unscreened)
    screen = {
        "noise_floor": PRECISION_NOISE_FLOOR,
        "precision_fraction": PRECISION_FRACTION,
        "posterior_mean": float(all_mu[index]),
        "precision_limit_from_posterior_mean": float(
            PRECISION_FRACTION * abs(all_mu[index])
        ),
        "feasible": bool(feasible[index]),
        "changed_selection": changed,
        "exhausted": exhausted,
        "unscreened_point": (
            [float(v) for v in all_points[unscreened]]
            if changed or exhausted else None
        ),
        "unscreened_posterior_mean": (
            float(all_mu[unscreened]) if changed else None
        ),
        "corner_exclusion": {
            "j_min": CORNER_TRAP_J_MIN,
            "excluded_count": int(trap.sum()),
            "unscreened_in_trap": bool(trap[unscreened]),
            "fallback_to_amendment5": trap_fallback,
        },
    }
    return {
        "point": tuple(float(v) for v in all_points[index]),
        "ei": float(all_raw_ei[index]),
        "screen": screen,
    }


def propose_next_point(points, energies, sigmas, bounds=BOUNDS,
                       xi=XI, grid_per_dim=GRID_PER_DIM):
    """Next EI-guided point: (point, raw EI), as before Amendment 5.

    The Amendment 5 screen applies inside
    propose_next_point_detailed; this wrapper keeps the
    historical return shape for callers that do not record
    the screen.
    """
    proposal = propose_next_point_detailed(
        points, energies, sigmas, bounds=bounds, xi=xi,
        grid_per_dim=grid_per_dim,
    )
    return proposal["point"], proposal["ei"]


def new_record(mode):
    """An empty loop record with the design parameters stated."""
    return {
        "mode": mode,
        "bounds": [[float(lo), float(hi)] for lo, hi in BOUNDS],
        "target": {
            "j_multiplier": TARGET_J_MULTIPLIER,
            "h_field": TARGET_H_FIELD,
            "j0": J0,
        },
        "loop_budget": LOOP_BUDGET,
        "replication_count": N_REPLICATION,
        "retry_reserve": N_RETRY_RESERVE,
        "total_evaluations": TOTAL_EVALUATIONS,
        "ru_budget": RU_BUDGET,
        "sampling_design": {
            "amendment": 8,
            "opening_points": [
                [float(v) for v in p] for p in opening_points()
            ],
            "boundary_ei_bonus": BOUNDARY_EI_BONUS,
            "boundary_ei_bonus_faces": "h_only",
            "boundary_grid_per_dim": BOUNDARY_GRID_PER_DIM,
            "precision_screen": {
                "noise_floor": PRECISION_NOISE_FLOOR,
                "precision_fraction": PRECISION_FRACTION,
                "openings_screened": False,
            },
            "precision_retry_reserve": N_RETRY_RESERVE,
            "corner_exclusion": {
                "j_min": CORNER_TRAP_J_MIN,
                "h_at_bound": True,
            },
            "bar1_precision_abs_floor": PRECISION_ABS_FLOOR,
        },
        "retry_reserve_state": {
            "count": N_RETRY_RESERVE,
            "used": False,
            "used_count": 0,
            "spent_on": [],
        },
        "evaluations": [],
    }


def find_entry(record, phase, step_index):
    """The active recorded entry for one loop step, or None.

    Under Amendment 5 a step can hold two entries: a draw
    superseded by the retry reserve and the retry draw
    that replaced it. The active entry is the last
    matching entry that is not marked superseded (the
    retry draw, when one exists); older records hold one
    entry per step, where this is that entry.
    """
    matches = [
        e for e in record["evaluations"]
        if e["phase"] == phase and e["step_index"] == step_index
    ]
    for entry in reversed(matches):
        if not entry.get("superseded_by_retry"):
            return entry
    return matches[-1] if matches else None


def loop_entries(record):
    """The entries that feed the recommendation, in order.

    Loop-phase and replication entries count toward the
    recommendation (Amendment 2 folds the replicates into
    the GP as additional observations); the confirmation is
    a repeat of the recommendation, not a candidate for it,
    and never an input to it. A draw superseded by the
    Amendment 5 retry reserve does not count: the retry
    draw replaced it.
    """
    return [
        e for e in record["evaluations"]
        if e["phase"] != "confirmation"
        and not e.get("superseded_by_retry")
    ]


def pre_replication_entries(record):
    """The loop-phase entries only (opening and EI-guided).

    The replication round ranks its candidates under a GP
    fit on these entries alone, so the choice of what to
    replicate never sees a replicate. Superseded draws
    (Amendment 5) are excluded, as in loop_entries.
    """
    return [
        e for e in record["evaluations"]
        if e["phase"] in ("opening", "ei_guided")
        and not e.get("superseded_by_retry")
    ]


def replication_candidates(record, count=N_REPLICATION, bounds=None):
    """The top distinct loop points by GP posterior mean.

    Fits the GP on the pre-replication entries, ranks the
    distinct evaluated points by posterior mean (a point
    evaluated twice keeps its shared posterior mean), and
    returns the best `count` entries, one per distinct
    point, best first. Deterministic in the record.
    """
    if bounds is None:
        bounds = [tuple(b) for b in record.get("bounds", BOUNDS)]
    entries = pre_replication_entries(record)
    if not entries:
        return []
    means = posterior_means(entries, bounds)
    best_by_point = {}
    for entry, mean in zip(entries, means):
        key = tuple(entry["point"])
        if key not in best_by_point or mean < best_by_point[key][1]:
            best_by_point[key] = (entry, mean)
    ranked = sorted(best_by_point.values(), key=lambda pair: pair[1])
    return [entry for entry, _ in ranked[:count]]


def posterior_means(entries, bounds=BOUNDS):
    """GP posterior mean at each entry's point.

    One GaussianProcessND fit over all the entries' points,
    mitigated estimates, and bootstrap sigmas as known
    observation noise (noise_variances = sigma^2), the same
    conditioning propose_next_point uses for EI. Returns the
    posterior means aligned with the entries. Deterministic
    in the entries.
    """
    xs = np.array([tuple(float(v) for v in e["point"]) for e in entries])
    ys = np.array(
        [float(e["mitigated_energy"]) for e in entries], dtype=float
    )
    noise = np.array(
        [float(e["sigma"]) for e in entries], dtype=float
    ) ** 2
    gp = GaussianProcessND().fit(
        xs, ys, bounds, noise_variances=noise
    )
    mu, _ = gp.predict(xs)
    return [float(v) for v in mu]


def recommendation_details(record, bounds=None):
    """The recommendation under the Amendment 1 rule.

    Fits the GP on the loop entries (loop phase plus the
    Amendment 2 replication observations) and picks the
    entry with the lowest posterior mean. Returns a dict
    with the rule name, the chosen entry, its posterior
    mean, and the posterior means of every loop entry
    (aligned with loop_entries(record)), or None when the
    record holds no loop entries yet.
    """
    if bounds is None:
        bounds = [tuple(b) for b in record.get("bounds", BOUNDS)]
    entries = loop_entries(record)
    if not entries:
        return None
    means = posterior_means(entries, bounds)
    index = int(np.argmin(means))
    return {
        "rule": RECOMMENDATION_RULE,
        "entry": entries[index],
        "posterior_mean": means[index],
        "posterior_means": means,
    }


def recommended_entry(record):
    """The recommended entry (lowest GP posterior mean).

    Amendment 1 rule; see recommendation_details. Loop and
    replication entries count; the confirmation never does.
    """
    details = recommendation_details(record)
    if details is None:
        return None
    return details["entry"]


def _run_step(record, evaluate, exact_energy, save, phase,
              step_index, point, ei, extra=None, force_new=False):
    """Reuse or execute one loop step, then persist the record.

    With force_new the recorded entry for the step (if
    any) is not reused: a fresh evaluation is appended.
    That is the Amendment 5 retry path, where the retry
    draw joins the superseded draw it replaces.
    """
    if not force_new:
        entry = find_entry(record, phase, step_index)
        if entry is not None:
            return entry
    result = evaluate(tuple(float(v) for v in point))
    exact = float(exact_energy(tuple(float(v) for v in point)))
    entry = {
        "phase": phase,
        "step_index": int(step_index),
        "point": [float(v) for v in point],
        "ei": None if ei is None else float(ei),
        "mitigated_energy": float(result["energy"]),
        "sigma": float(result["sigma"]),
        "exact_energy": exact,
        "bar1": bar1_check(
            float(result["energy"]), float(result["sigma"]), exact
        ),
    }
    for key, value in result.items():
        if key not in ("energy", "sigma") and key not in entry:
            entry[key] = value
    if extra:
        for key, value in extra.items():
            if key not in entry:
                entry[key] = value
    record["evaluations"].append(entry)
    if save is not None:
        save(record)
    return entry


def run_loop(evaluate, exact_energy, record, save=None,
             bounds=BOUNDS, budget=LOOP_BUDGET,
             replication=N_REPLICATION):
    """Drive the loop to completion, resuming from the record.

    evaluate(point) returns the evaluator's result dict for
    one point ("energy", "sigma", plus extras); exact_energy
    (point) returns the classical exact energy used only for
    the bar-1 check. Steps already in the record are reused,
    so a restarted run re-derives the same EI proposals from
    the recorded history and only evaluates what is missing.
    After the loop phase, the Amendment 2 replication round
    re-measures the top distinct loop points by posterior
    mean and folds the replicates into the GP; the run ends
    with the confirmation evaluation of the recommended
    point and fills record["recommendation"].

    Amendment 5: EI proposals go through the
    precision-feasibility screen (the screen record is
    stored on the EI step's entry), and the first loop or
    replication evaluation whose sigma fails the precision
    clause is re-measured once from the single retry
    reserve; the retry draw replaces it everywhere the
    loop reads (history, GP fits, scoring) and the failed
    draw stays in the record marked superseded_by_retry.
    The confirmation is never retried.

    Amendment 6: EI proposals additionally go through the
    corner exclusion (corner_trap_mask): a trap point is
    never proposed, so it can never be evaluated,
    replicated, or recommended.

    Amendment 7: the retry reserve holds 2 retries under
    the Amendment 5 rule (a step is retried at most once;
    a retry draw that itself fails stands and does not
    consume the second retry), and the record's
    retry_reserve_state lists each expenditure.
    """
    if budget < N_OPENING:
        raise ValueError("budget must cover the opening points")
    mode = record.get("mode")
    history_points, history_energies, history_sigmas = [], [], []

    def absorb(entry):
        history_points.append(tuple(entry["point"]))
        history_energies.append(entry["mitigated_energy"])
        history_sigmas.append(entry["sigma"])

    def retries_spent():
        return sum(
            1 for e in record["evaluations"] if e.get("is_retry")
        )

    def run_with_retry(phase, step_index, point, ei, extra=None):
        entry = _run_step(
            record, evaluate, exact_energy, save,
            phase, step_index, point, ei, extra=extra,
        )
        if entry.get("is_retry"):
            return entry
        marked = bool(entry.get("superseded_by_retry"))
        if not marked:
            if (
                retries_spent() >= N_RETRY_RESERVE
                or not precision_failure(entry, mode)
            ):
                return entry
            entry["superseded_by_retry"] = True
            if save is not None:
                save(record)
        limit, basis = precision_limit(entry, mode)
        retry = _run_step(
            record, evaluate, exact_energy, save,
            phase, step_index, point, ei,
            extra={
                "is_retry": True,
                "retry_of": {
                    "phase": phase,
                    "step_index": int(step_index),
                },
                "precision_limit": float(limit),
                "precision_limit_basis": basis,
            },
            force_new=True,
        )
        spent_on = [
            {
                "phase": e["retry_of"]["phase"],
                "step_index": e["retry_of"]["step_index"],
                "point": [float(v) for v in e["point"]],
                "precision_limit_basis":
                    e["precision_limit_basis"],
            }
            for e in record["evaluations"] if e.get("is_retry")
        ]
        record["retry_reserve_state"] = {
            "count": N_RETRY_RESERVE,
            "used": bool(spent_on),
            "used_count": len(spent_on),
            "spent_on": spent_on,
        }
        if save is not None:
            save(record)
        return retry

    for idx, point in enumerate(opening_points(bounds)):
        absorb(run_with_retry("opening", idx, point, None))
    for step in range(1, budget - N_OPENING + 1):
        existing = find_entry(record, "ei_guided", step)
        if existing is not None:
            absorb(run_with_retry(
                "ei_guided", step, tuple(existing["point"]),
                existing.get("ei"),
            ))
            continue
        proposal = propose_next_point_detailed(
            history_points, history_energies, history_sigmas,
            bounds=bounds,
        )
        absorb(run_with_retry(
            "ei_guided", step, proposal["point"], proposal["ei"],
            extra={"screen": proposal["screen"]},
        ))
    n_replication = min(
        replication, len(replication_candidates(
            record, replication, bounds=bounds
        )),
    )
    replication_points = []
    for idx in range(n_replication):
        existing = find_entry(record, "replication", idx)
        if existing is not None:
            entry = run_with_retry(
                "replication", idx, tuple(existing["point"]), None,
            )
            replication_points.append(list(entry["point"]))
            continue
        targets = replication_candidates(
            record, n_replication, bounds=bounds
        )
        point = tuple(targets[idx]["point"])
        entry = run_with_retry(
            "replication", idx, point, None,
        )
        replication_points.append(list(entry["point"]))
    record["replication"] = {
        "rule": "top_distinct_by_gp_posterior_mean",
        "count": n_replication,
        "points": replication_points,
    }
    if save is not None:
        save(record)
    details = recommendation_details(record, bounds=bounds)
    recommended = details["entry"]
    confirmation = _run_step(
        record, evaluate, exact_energy, save,
        "confirmation", 0, tuple(recommended["point"]), None,
    )
    record["recommendation"] = {
        "rule": details["rule"],
        "point": list(recommended["point"]),
        "loop_mitigated_energy": recommended["mitigated_energy"],
        "loop_sigma": recommended["sigma"],
        "loop_posterior_mean": details["posterior_mean"],
        "observations_used": len(details["posterior_means"]),
        "confirmation_mitigated_energy":
            confirmation["mitigated_energy"],
        "confirmation_sigma": confirmation["sigma"],
        "confirmation_bar1": confirmation["bar1"],
    }
    if save is not None:
        save(record)
    return record


def score_run(record, exact_energy, bounds=BOUNDS,
              grid=SCORING_GRID):
    """Classical scoring after the loop closes.

    Computes the dense-grid exact optimum over the bounds,
    applies bar 2 to the recommended point's exact energy,
    checks every evaluation (confirmation included) against
    bar 1 from the stored values, and totals the RU usage
    from the per-evaluation records. Writes record["scoring"]
    and returns the record.

    Amendment 5 scoring: bar 1 is read off the evaluations
    as finally recorded, so a draw superseded by the retry
    reserve does not count against bar 1 (the retry draw
    is the evaluation of record); the RU total is as
    measured and counts every evaluation actually
    performed, the superseded draw included, since its
    job was really run.
    """
    axes = [
        np.linspace(lo, hi, grid[dim])
        for dim, (lo, hi) in enumerate(bounds)
    ]
    optimum_point, optimum_energy = None, np.inf
    for j_mult in axes[0]:
        for h_field in axes[1]:
            energy = float(exact_energy(
                (float(j_mult), float(h_field))
            ))
            if energy < optimum_energy:
                optimum_energy = energy
                optimum_point = [float(j_mult), float(h_field)]
    details = recommendation_details(record, bounds=bounds)
    recommended = details["entry"]
    recommended_exact = float(exact_energy(
        tuple(recommended["point"])
    ))
    total_ru = 0.0
    ru_complete = True
    for entry in record["evaluations"]:
        usage = entry.get("ru_usage")
        if usage is None:
            ru_complete = False
        else:
            total_ru += float(usage)
    # The measured per-job RU figure carries 6 decimals
    # (0.406115 in the v2.1 campaign); rounding the total to
    # 6 decimals removes only binary accumulation error
    # (ten sequential additions of 0.41 give
    # 4.1000000000000005) and cannot move a real total
    # across the budget.
    total_ru = round(total_ru, 6)
    active = [
        e for e in record["evaluations"]
        if not e.get("superseded_by_retry")
    ]
    scoring = {
        "grid_shape": [int(grid[0]), int(grid[1])],
        "grid_optimum_point": optimum_point,
        "grid_optimum_exact_energy": float(optimum_energy),
        "recommendation_rule": details["rule"],
        "recommended_point": list(recommended["point"]),
        "recommended_mitigated_energy":
            float(recommended["mitigated_energy"]),
        "recommended_posterior_mean": details["posterior_mean"],
        "recommended_exact_energy": recommended_exact,
        "bar1_all_passed": bool(all(
            e["bar1"]["passed"] for e in active
        )),
        "bar1_evaluations_of_record": len(active),
        "superseded_by_retry_count":
            len(record["evaluations"]) - len(active),
        "bar2": bar2_check(recommended_exact, float(optimum_energy)),
        "n_evaluations": len(record["evaluations"]),
        "total_ru_usage": float(total_ru),
        "ru_usage_complete": ru_complete,
        "ru_budget": RU_BUDGET,
        "within_ru_budget": bool(total_ru <= RU_BUDGET),
    }
    record["scoring"] = scoring
    return record
