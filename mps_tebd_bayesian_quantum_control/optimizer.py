"""Bayesian optimization loop: the article's five-phase cycle.

1. Observation: a few initial experiments at random J multipliers.
2. Learning: the (J, Energy) history trains the Gaussian Process.
3. Decision: Expected Improvement maximization proposes the next J.
4. Execution: the TEBD core runs a full evolution at that J.
5. Iteration: the result is logged, the GP is updated, repeat.

The loop optimizes one scalar parameter (the J-coupling multiplier)
to minimize the final energy of the time-evolved state. That is the
whole claim: one parameter, one stated algorithm, one measured result.
"""

import numpy as np

from .gp import GaussianProcess


def derangement(rng, n):
    """A random permutation of range(n) with no fixed points.

    A plain shuffle of a 5-point history leaves the most informative
    pairing (the lowest energy on its true J) intact with probability
    1/5. At N=20, seed 3, that is exactly what happened: the first
    shuffled iteration kept the best energy on its true J, so the
    "shuffled" GP picked J=1.9333 and reached the band in 6
    evaluations, beating both the real GP (8) and random search (13).
    The control had not destroyed the information it was meant to
    destroy. A derangement guarantees every energy moves to a
    different J, so the shuffled history carries no true pairing.
    """
    while True:
        perm = rng.permutation(n)
        if np.all(perm != np.arange(n)):
            return perm


def random_search(objective, bounds, budget, seed, init_js=None):
    """Baseline: evaluate the objective at random points in bounds.

    init_js: optional fixed opening points. When given, the search
    starts from those points (shared initialization with the GP run)
    and draws the remaining budget - len(init_js) points at random.
    Sharing the initialization isolates the acquisition function: any
    difference in evaluations-to-band then comes from guidance, not
    from one method drawing a luckier opening set.
    """
    rng = np.random.default_rng(seed)
    if init_js is None:
        points = rng.uniform(bounds[0], bounds[1], size=budget)
    else:
        rest = rng.uniform(
            bounds[0], bounds[1], size=max(0, budget - len(init_js))
        )
        points = np.concatenate([np.asarray(init_js, dtype=float), rest])
    return [float(objective(p)) for p in points], [float(p) for p in points]


def run_optimization(objective, bounds=(0.2, 2.0), budget=25, n_init=5,
                     seed=0, xi=0.01, shuffle_history=False, init_js=None):
    """Run the five-phase loop for a fixed evaluation budget.

    objective: callable taking a J multiplier, returning final energy.
    shuffle_history: negative-control mode. The GP is trained on the
    history with energies permuted, so the acquisition sees a broken
    landscape while evaluations still record true energies.
    init_js: optional fixed opening points, used instead of drawing
    the random initialization. Lets the baseline share the opening.
    Returns a list of per-evaluation records.
    """
    rng = np.random.default_rng(seed)
    history = []
    if init_js is None:
        init_js = [float(rng.uniform(bounds[0], bounds[1])) for _ in range(n_init)]
    for j in init_js:
        history.append({"j_multiplier": float(j),
                        "final_energy": float(objective(j)),
                        "phase": "random_init", "ei": None})
    while len(history) < budget:
        js = np.array([h["j_multiplier"] for h in history])
        energies = np.array([h["final_energy"] for h in history])
        if shuffle_history:
            energies = energies[derangement(rng, len(energies))]
        gp = GaussianProcess().fit(js, energies)
        j_next, ei_at_next, ei_max = gp.max_expected_improvement(bounds, xi=xi)
        history.append({"j_multiplier": float(j_next),
                        "final_energy": float(objective(j_next)),
                        "phase": "ei_guided", "ei": float(ei_at_next)})
    return history


def evaluations_to_band(history, band_energy):
    """First evaluation index (1-based) whose best-so-far is within band.

    Returns None when the band is never reached within the history.
    """
    best = np.inf
    for i, h in enumerate(history, start=1):
        best = min(best, h["final_energy"])
        if best <= band_energy:
            return i
    return None
