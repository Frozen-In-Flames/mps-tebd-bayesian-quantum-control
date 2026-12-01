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

Loop shape, per the v2.2 design sheet:

- opening: the two quarter points of the bounds box in
  normalized coordinates, (0.25, 0.25) and (0.75, 0.75);
- then EI-guided points (GaussianProcessND with the
  evaluations' bootstrap sigmas as known observation noise,
  xi and grid as in the classical ND loop) until the loop
  budget of 5 evaluations is spent;
- recommendation: the evaluated loop point with the lowest
  GP posterior mean (Amendment 1 to the design sheet),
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
observation instead of crowning one fluctuation. The
confirmation flow, the bars, and the budget are unchanged.

Bars, stated in the design sheet before any run and applied
here unchanged: bar 1, per evaluation,
|E_mit - E_exact(point)| <= max(3 sigma, 0.05 |E_exact|)
with sigma <= 0.05 |E_exact|; bar 2, the exact energy at the
recommended point within 0.15 of the dense-grid exact
optimum over the same bounds; budget, at most 5 loop
evaluations plus 1 confirmation and at most 3 RUs total.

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

from .gp import GaussianProcessND

BOUNDS = [(0.2, 3.0), (0.1, 1.0)]
J0 = 1.0
TARGET_J_MULTIPLIER = 1.0
TARGET_H_FIELD = 1.0
LOOP_BUDGET = 5
N_OPENING = 2
BAR2_TOLERANCE = 0.15
RU_BUDGET = 3.0
XI = 0.01
GRID_PER_DIM = 41
SCORING_GRID = (41, 37)
RECOMMENDATION_RULE = "gp_posterior_mean"


def opening_points(bounds=BOUNDS):
    """The bounds' quarter points in normalized coordinates.

    Returns [(lo + 0.25 (hi - lo)), (lo + 0.75 (hi - lo))]
    componentwise: a space-filling opening pair, deterministic
    by construction rather than drawn from a seed.
    """
    points = []
    for frac in (0.25, 0.75):
        points.append(tuple(
            float(lo + frac * (hi - lo)) for lo, hi in bounds
        ))
    return points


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
    precision clause sigma <= 0.05 |exact|, which keeps an
    uncertain estimate from passing on the width of its own
    error bars.
    """
    bar = max(3.0 * sigma, 0.05 * abs(exact_energy))
    abs_error = abs(estimate - exact_energy)
    precision_ok = bool(sigma <= 0.05 * abs(exact_energy))
    return {
        "bar": float(bar),
        "abs_error": float(abs_error),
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


def propose_next_point(points, energies, sigmas, bounds=BOUNDS,
                       xi=XI, grid_per_dim=GRID_PER_DIM):
    """Next EI-guided point from the loop history.

    The repo's GaussianProcessND, conditioned on the evaluated
    points with each evaluation's bootstrap sigma as known
    observation noise (noise_variances = sigma^2), then the
    same grid Expected Improvement maximization the classical
    ND loop uses. Deterministic in the history.
    """
    xs = np.array([tuple(float(v) for v in p) for p in points])
    ys = np.array([float(e) for e in energies], dtype=float)
    noise = np.array([float(s) for s in sigmas], dtype=float) ** 2
    gp = GaussianProcessND().fit(
        xs, ys, bounds, noise_variances=noise
    )
    point, ei_at, _ = gp.max_expected_improvement(
        grid_per_dim=grid_per_dim, xi=xi
    )
    return tuple(float(v) for v in point), float(ei_at)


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
        "ru_budget": RU_BUDGET,
        "evaluations": [],
    }


def find_entry(record, phase, step_index):
    """The recorded entry for one loop step, or None."""
    for entry in record["evaluations"]:
        if (entry["phase"] == phase
                and entry["step_index"] == step_index):
            return entry
    return None


def loop_entries(record):
    """The loop-phase entries of a record, in recorded order.

    Only loop-phase entries count toward the recommendation;
    the confirmation is a repeat of the recommendation, not
    a candidate for it, and never an input to it.
    """
    return [
        e for e in record["evaluations"] if e["phase"] != "confirmation"
    ]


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

    Fits the GP on the loop entries only and picks the entry
    with the lowest posterior mean. Returns a dict with the
    rule name, the chosen entry, its posterior mean, and the
    posterior means of every loop entry (aligned with
    loop_entries(record)), or None when the record holds no
    loop entries yet.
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
    """The recommended loop entry (lowest GP posterior mean).

    Amendment 1 rule; see recommendation_details. Only
    loop-phase entries count.
    """
    details = recommendation_details(record)
    if details is None:
        return None
    return details["entry"]


def _run_step(record, evaluate, exact_energy, save, phase,
              step_index, point, ei):
    """Reuse or execute one loop step, then persist the record."""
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
    record["evaluations"].append(entry)
    if save is not None:
        save(record)
    return entry


def run_loop(evaluate, exact_energy, record, save=None,
             bounds=BOUNDS, budget=LOOP_BUDGET):
    """Drive the loop to completion, resuming from the record.

    evaluate(point) returns the evaluator's result dict for
    one point ("energy", "sigma", plus extras); exact_energy
    (point) returns the classical exact energy used only for
    the bar-1 check. Steps already in the record are reused,
    so a restarted run re-derives the same EI proposals from
    the recorded history and only evaluates what is missing.
    Ends with the confirmation evaluation of the recommended
    point and fills record["recommendation"].
    """
    if budget < N_OPENING:
        raise ValueError("budget must cover the opening points")
    history_points, history_energies, history_sigmas = [], [], []

    def absorb(entry):
        history_points.append(tuple(entry["point"]))
        history_energies.append(entry["mitigated_energy"])
        history_sigmas.append(entry["sigma"])

    for idx, point in enumerate(opening_points(bounds)):
        absorb(_run_step(
            record, evaluate, exact_energy, save,
            "opening", idx, point, None,
        ))
    for step in range(1, budget - N_OPENING + 1):
        existing = find_entry(record, "ei_guided", step)
        if existing is not None:
            absorb(existing)
            continue
        point, ei = propose_next_point(
            history_points, history_energies, history_sigmas,
            bounds=bounds,
        )
        absorb(_run_step(
            record, evaluate, exact_energy, save,
            "ei_guided", step, point, ei,
        ))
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
            e["bar1"]["passed"] for e in record["evaluations"]
        )),
        "bar2": bar2_check(recommended_exact, float(optimum_energy)),
        "total_ru_usage": float(total_ru),
        "ru_usage_complete": ru_complete,
        "ru_budget": RU_BUDGET,
        "within_ru_budget": bool(total_ru <= RU_BUDGET),
    }
    record["scoring"] = scoring
    return record
