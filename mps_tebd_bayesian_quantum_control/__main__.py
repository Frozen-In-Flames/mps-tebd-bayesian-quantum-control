"""Command line: run the headline optimization and reproduce it.

    python -m mps_tebd_bayesian_quantum_control run \
        --config configs/headline.json --out results/headline_run.json

    python -m mps_tebd_bayesian_quantum_control reproduce \
        --config configs/headline.json --results results/headline_run.json

The run command executes the grid reference, the GP/EI loop, the
random-search baseline, and the negative controls, and writes every
number to the output JSON. The reproduce command re-runs the headline
optimization from the config and fails loudly if the headline numbers
drift beyond tolerance.
"""

import argparse
import json
import sys
import time

import numpy as np

from .gp import GaussianProcess, GaussianProcessND, expected_improvement
from .noise import noisy_objective
from .optimizer import evaluations_to_band, random_search, run_optimization
from .optimizer2d import (
    history_as_band_records,
    random_search_nd,
    run_optimization_nd,
)
from .tebd import run_experiment


def run_headline(config):
    """Execute the full headline run and return the results dict."""
    started = time.time()
    # The objective wrapper records each evaluation's full result so
    # the entropy trace reuses the GP run's own evaluations instead
    # of re-running them.
    record = {}

    def objective(j_multiplier):
        result = run_experiment(
            j_multiplier,
            j0=config["j0"],
            h_field=config["h_field"],
            n=config["n"],
            chi_max=config["chi_max"],
            total_time=config["total_time"],
            dt=config["dt"],
            target_j_multiplier=config["target_j_multiplier"],
        )
        record[float(j_multiplier)] = result
        return result["final_energy"]

    bounds = tuple(config["bounds"])

    grid_js = np.linspace(bounds[0], bounds[1], config["grid_size"]).tolist()
    grid = []
    for j in grid_js:
        result = record.get(float(j))
        if result is None:
            result = run_experiment(
                j,
                j0=config["j0"],
                h_field=config["h_field"],
                n=config["n"],
                chi_max=config["chi_max"],
                total_time=config["total_time"],
                dt=config["dt"],
                target_j_multiplier=config["target_j_multiplier"],
            )
            record[float(j)] = result
        grid.append({
            "j_multiplier": float(j),
            "final_energy": result["final_energy"],
            "entanglement_entropy": result["entanglement_entropy"],
            "norm": result["norm"],
        })
    grid_best = min(grid, key=lambda r: r["final_energy"])
    band_energy = grid_best["final_energy"] + config["band"]

    # One shared random initialization for the GP run, the random
    # baseline, and the shuffled control. Sharing the opening isolates
    # the acquisition function: differences in evaluations-to-band then
    # come from guidance, not from one method drawing a luckier
    # opening set. (An independent-baseline screen at N=10, seeds 0-9,
    # is recorded in results/seed_screen.json; it shows the first-hit
    # comparison is dominated by opening-draw luck when the baselines
    # do not share the opening.)
    rng = np.random.default_rng(config["seed"])
    init_js = [
        float(rng.uniform(bounds[0], bounds[1]))
        for _ in range(config["n_init"])
    ]

    gp_history = run_optimization(
        objective,
        bounds=bounds,
        budget=config["budget"],
        n_init=config["n_init"],
        seed=config["seed"],
        xi=config["xi"],
        init_js=init_js,
    )
    gp_best = min(h["final_energy"] for h in gp_history)
    gp_to_band = evaluations_to_band(gp_history, band_energy)

    random_energies, random_js = random_search(
        objective, bounds, config["budget"], seed=config["seed"] + 1000,
        init_js=init_js,
    )
    random_history = [
        {"j_multiplier": j, "final_energy": e, "phase": "random_baseline", "ei": None}
        for j, e in zip(random_js, random_energies)
    ]
    random_best = min(random_energies)
    random_to_band = evaluations_to_band(random_history, band_energy)

    shuffled_history = run_optimization(
        objective,
        bounds=bounds,
        budget=config["budget"],
        n_init=config["n_init"],
        seed=config["seed"],
        xi=config["xi"],
        shuffle_history=True,
        init_js=init_js,
    )
    shuffled_best = min(h["final_energy"] for h in shuffled_history)
    shuffled_to_band = evaluations_to_band(shuffled_history, band_energy)

    # Negative control: constant objective. The GP must report
    # near-zero Expected Improvement and no convergence claim.
    constant_value = grid_best["final_energy"]
    gp_const = GaussianProcess().fit(
        np.array([h["j_multiplier"] for h in gp_history]),
        np.full(len(gp_history), constant_value),
    )
    _, _, ei_max_const = gp_const.max_expected_improvement(bounds, xi=config["xi"])

    # Negative control: random J multipliers must not minimize energy.
    # The best of 5 draws is recorded, but the binding check is the
    # mean: a single lucky draw can land near the optimum (at seed 3
    # the best of 5 sat 0.0003 outside the band), while the mean of
    # random draws sits far above it. The suite test asserts on the
    # mean for the same reason.
    rng = np.random.default_rng(config["seed"] + 2000)
    random_j_energies = [
        float(objective(float(j)))
        for j in rng.uniform(bounds[0], bounds[1], size=5)
    ]
    random_j_best = min(random_j_energies)
    random_j_mean = float(np.mean(random_j_energies))

    # Entropy trace of the GP/EI run, reusing its own evaluations.
    entropy_trace = []
    for i, h in enumerate(gp_history, start=1):
        result = record[float(h["j_multiplier"])]
        entropy_trace.append({
            "evaluation": i,
            "j_multiplier": h["j_multiplier"],
            "entanglement_entropy": result["entanglement_entropy"],
        })

    return {
        "config": config,
        "shared_init_js": init_js,
        "grid": grid,
        "grid_optimum": grid_best,
        "band_energy": band_energy,
        "gp_history": gp_history,
        "gp_best_energy": gp_best,
        "gp_evaluations_to_band": gp_to_band,
        "random_history": random_history,
        "random_best_energy": random_best,
        "random_evaluations_to_band": random_to_band,
        "shuffled_history": shuffled_history,
        "shuffled_best_energy": shuffled_best,
        "shuffled_evaluations_to_band": shuffled_to_band,
        "constant_objective_max_ei": float(ei_max_const),
        "random_j_best_energy": random_j_best,
        "random_j_mean_energy": random_j_mean,
        "entropy_trace": entropy_trace,
        "wall_seconds": round(time.time() - started, 1),
    }


def _objective_2d(config, cache):
    def objective(point):
        key = (round(float(point[0]), 10), round(float(point[1]), 10))
        if key not in cache:
            cache[key] = run_experiment(
                float(point[0]),
                j0=config["j0"],
                h_field=float(point[1]),
                n=config["n"],
                chi_max=config["chi_max"],
                total_time=config["total_time"],
                dt=config["dt"],
                target_j_multiplier=config["target_j_multiplier"],
                target_h_field=config["target_h_field"],
            )["final_energy"]
        return cache[key]

    return objective


def run_headline_2d(config):
    """Execute the multi-parameter headline screen and headline run.

    Follows the seed rule stated in the v2 name sheet before any
    run: seeds in order; headline is the lowest seed whose opening
    contains no band point and where GP/EI reaches the band in
    strictly fewer evaluations than random search; controls run
    on the headline seed. The grid and band are seed-independent
    and computed once.
    """
    started = time.time()
    bounds = [tuple(b) for b in config["bounds"]]
    cache = {}
    objective = _objective_2d(config, cache)

    grid = []
    for jm in np.linspace(bounds[0][0], bounds[0][1], config["grid_j"]):
        for hv in np.linspace(bounds[1][0], bounds[1][1], config["grid_h"]):
            point = (float(jm), float(hv))
            grid.append({
                "point": point,
                "final_energy": objective(point),
            })
    grid_best = min(grid, key=lambda r: r["final_energy"])
    band_energy = grid_best["final_energy"] + config["band"]

    def run_pair(seed):
        rng = np.random.default_rng(seed)
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        init_points = [
            tuple(float(v) for v in p)
            for p in rng.uniform(lo, hi, size=(config["n_init"], len(bounds)))
        ]
        opening_best = min(objective(p) for p in init_points)
        gp_history = run_optimization_nd(
            objective, bounds, budget=config["budget"],
            n_init=config["n_init"], seed=seed, xi=config["xi"],
            init_points=init_points,
        )
        rand_energies, rand_points = random_search_nd(
            objective, bounds, config["budget"], seed=seed + 1000,
            init_points=init_points,
        )
        rand_history = [
            {"point": p, "final_energy": e, "phase": "random_baseline",
             "ei": None}
            for p, e in zip(rand_points, rand_energies)
        ]
        return {
            "seed": seed,
            "init_points": init_points,
            "opening_has_band_point": bool(opening_best <= band_energy),
            "gp_history": gp_history,
            "gp_best_energy": min(h["final_energy"] for h in gp_history),
            "gp_evaluations_to_band": evaluations_to_band(
                history_as_band_records(gp_history), band_energy
            ),
            "random_history": rand_history,
            "random_best_energy": min(rand_energies),
            "random_evaluations_to_band": evaluations_to_band(
                history_as_band_records(rand_history), band_energy
            ),
        }

    def passes(pair):
        # "Never within budget" counts as more evaluations than
        # any reached count (clarified rule, v2 name sheet).
        if pair["opening_has_band_point"]:
            return False
        if pair["gp_evaluations_to_band"] is None:
            return False
        if pair["random_evaluations_to_band"] is None:
            return True
        return (
            pair["gp_evaluations_to_band"]
            < pair["random_evaluations_to_band"]
        )

    # All stated screen seeds run, pass or fail, and are recorded.
    # If none passes, all stated extension seeds run as well.
    screen = []
    for seed in config["screen_seeds"]:
        pair = run_pair(seed)
        pair["passes_rule"] = passes(pair)
        screen.append(pair)
    headline_pair = next((p for p in screen if p["passes_rule"]), None)
    if headline_pair is None:
        # The name sheet states the extension seeds are run (all
        # of them) when no screen seed passes; the headline is
        # then the lowest passing seed among everything run.
        for seed in config.get("extend_seeds", []):
            pair = run_pair(seed)
            pair["passes_rule"] = passes(pair)
            screen.append(pair)
        headline_pair = next(
            (p for p in screen if p["passes_rule"]), None
        )
    rule_satisfied = headline_pair is not None
    if headline_pair is None:
        headline_pair = screen[0]

    # Controls on the headline seed.
    seed = headline_pair["seed"]
    shuffled_history = run_optimization_nd(
        objective, bounds, budget=config["budget"],
        n_init=config["n_init"], seed=seed, xi=config["xi"],
        shuffle_history=True, init_points=headline_pair["init_points"],
    )
    gp_const = GaussianProcessND().fit(
        np.array([h["point"] for h in headline_pair["gp_history"]]),
        np.full(len(headline_pair["gp_history"]), grid_best["final_energy"]),
        bounds,
    )
    _, _, ei_max_const = gp_const.max_expected_improvement(xi=config["xi"])
    rng = np.random.default_rng(seed + 2000)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    random_param_points = [
        tuple(float(v) for v in p)
        for p in rng.uniform(lo, hi, size=(5, len(bounds)))
    ]
    random_param_energies = [objective(p) for p in random_param_points]

    return {
        "config": config,
        "grid": grid,
        "grid_optimum": grid_best,
        "band_energy": band_energy,
        "screen": screen,
        "headline_seed": seed,
        "rule_satisfied": rule_satisfied,
        "gp_history": headline_pair["gp_history"],
        "gp_best_energy": headline_pair["gp_best_energy"],
        "gp_evaluations_to_band": headline_pair["gp_evaluations_to_band"],
        "random_history": headline_pair["random_history"],
        "random_best_energy": headline_pair["random_best_energy"],
        "random_evaluations_to_band":
            headline_pair["random_evaluations_to_band"],
        "shuffled_history": shuffled_history,
        "shuffled_best_energy": min(
            h["final_energy"] for h in shuffled_history
        ),
        "shuffled_evaluations_to_band": evaluations_to_band(
            history_as_band_records(shuffled_history), band_energy
        ),
        "constant_objective_max_ei": float(ei_max_const),
        "random_param_points": random_param_points,
        "random_param_energies": random_param_energies,
        "random_param_best_energy": min(random_param_energies),
        "random_param_mean_energy": float(np.mean(random_param_energies)),
        "wall_seconds": round(time.time() - started, 1),
    }


def run_noisy(config):
    """Execute the noisy 1-parameter optimization (v2 noise run).

    Same discipline as the v1 headline: shared opening, random
    baseline, shuffled control, constant-objective control, and
    random-J control, all on the deterministic noisy objective
    (trajectory-averaged final energy).
    """
    started = time.time()
    objective = noisy_objective(config, config["trajectory_seed_base"])
    bounds = tuple(config["bounds"])

    grid = []
    for j in np.linspace(bounds[0], bounds[1], config["grid_size"]):
        grid.append({
            "j_multiplier": float(j),
            "final_energy": float(objective(float(j))),
        })
    grid_best = min(grid, key=lambda r: r["final_energy"])
    band_energy = grid_best["final_energy"] + config["band"]

    rng = np.random.default_rng(config["seed"])
    init_js = [
        float(rng.uniform(bounds[0], bounds[1]))
        for _ in range(config["n_init"])
    ]
    gp_history = run_optimization(
        objective, bounds=bounds, budget=config["budget"],
        n_init=config["n_init"], seed=config["seed"], xi=config["xi"],
        init_js=init_js,
    )
    random_energies, random_js = random_search(
        objective, bounds, config["budget"], seed=config["seed"] + 1000,
        init_js=init_js,
    )
    random_history = [
        {"j_multiplier": j, "final_energy": e, "phase": "random_baseline",
         "ei": None}
        for j, e in zip(random_js, random_energies)
    ]
    shuffled_history = run_optimization(
        objective, bounds=bounds, budget=config["budget"],
        n_init=config["n_init"], seed=config["seed"], xi=config["xi"],
        shuffle_history=True, init_js=init_js,
    )
    gp_const = GaussianProcess().fit(
        np.array([h["j_multiplier"] for h in gp_history]),
        np.full(len(gp_history), grid_best["final_energy"]),
    )
    _, _, ei_max_const = gp_const.max_expected_improvement(
        bounds, xi=config["xi"]
    )
    rng = np.random.default_rng(config["seed"] + 2000)
    random_j_energies = [
        float(objective(float(j)))
        for j in rng.uniform(bounds[0], bounds[1], size=5)
    ]
    return {
        "config": config,
        "shared_init_js": init_js,
        "grid": grid,
        "grid_optimum": grid_best,
        "band_energy": band_energy,
        "gp_history": gp_history,
        "gp_best_energy": min(h["final_energy"] for h in gp_history),
        "gp_evaluations_to_band": evaluations_to_band(
            gp_history, band_energy
        ),
        "random_history": random_history,
        "random_best_energy": min(random_energies),
        "random_evaluations_to_band": evaluations_to_band(
            random_history, band_energy
        ),
        "shuffled_history": shuffled_history,
        "shuffled_best_energy": min(
            h["final_energy"] for h in shuffled_history
        ),
        "shuffled_evaluations_to_band": evaluations_to_band(
            shuffled_history, band_energy
        ),
        "constant_objective_max_ei": float(ei_max_const),
        "random_j_best_energy": min(random_j_energies),
        "random_j_mean_energy": float(np.mean(random_j_energies)),
        "wall_seconds": round(time.time() - started, 1),
    }


def cmd_run(args):
    with open(args.config) as f:
        config = json.load(f)
    results = run_headline(config)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"grid optimum: J={results['grid_optimum']['j_multiplier']:.3f} "
          f"E={results['grid_optimum']['final_energy']:.4f}")
    print(f"GP/EI best: E={results['gp_best_energy']:.4f} "
          f"in {results['gp_evaluations_to_band']} evaluations to band")
    print(f"random best: E={results['random_best_energy']:.4f} "
          f"in {results['random_evaluations_to_band']} evaluations to band")
    print(f"shuffled-GP best: E={results['shuffled_best_energy']:.4f} "
          f"in {results['shuffled_evaluations_to_band']} evaluations to band")
    print(f"constant-objective max EI: {results['constant_objective_max_ei']:.2e}")
    print(f"random-J best: E={results['random_j_best_energy']:.4f} "
          f"(mean E={results['random_j_mean_energy']:.4f})")
    print(f"wrote {args.out} in {results['wall_seconds']}s")


def cmd_run2d(args):
    with open(args.config) as f:
        config = json.load(f)
    results = run_headline_2d(config)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"grid optimum: point={results['grid_optimum']['point']} "
          f"E={results['grid_optimum']['final_energy']:.4f}")
    for pair in results["screen"]:
        print(f"seed {pair['seed']}: GP to band "
              f"{pair['gp_evaluations_to_band']}, random to band "
              f"{pair['random_evaluations_to_band']}, opening has band "
              f"point: {pair['opening_has_band_point']}, passes rule: "
              f"{pair['passes_rule']}")
    print(f"headline seed: {results['headline_seed']} "
          f"(rule satisfied: {results['rule_satisfied']})")
    print(f"shuffled-GP best: E={results['shuffled_best_energy']:.4f} "
          f"in {results['shuffled_evaluations_to_band']} evaluations to band")
    print(f"constant-objective max EI: "
          f"{results['constant_objective_max_ei']:.2e}")
    print(f"random-params best: E={results['random_param_best_energy']:.4f} "
          f"(mean E={results['random_param_mean_energy']:.4f})")
    print(f"wrote {args.out} in {results['wall_seconds']}s")


def cmd_run_noise(args):
    with open(args.config) as f:
        config = json.load(f)
    results = run_noisy(config)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"noisy grid optimum: J={results['grid_optimum']['j_multiplier']:.3f} "
          f"E={results['grid_optimum']['final_energy']:.4f} "
          f"(band {results['band_energy']:.4f})")
    print(f"GP/EI best: E={results['gp_best_energy']:.4f} "
          f"in {results['gp_evaluations_to_band']} evaluations to band")
    print(f"random best: E={results['random_best_energy']:.4f} "
          f"in {results['random_evaluations_to_band']} evaluations to band")
    print(f"shuffled-GP best: E={results['shuffled_best_energy']:.4f} "
          f"in {results['shuffled_evaluations_to_band']} evaluations to band")
    print(f"constant-objective max EI: {results['constant_objective_max_ei']:.2e}")
    print(f"random-J best: E={results['random_j_best_energy']:.4f} "
          f"(mean E={results['random_j_mean_energy']:.4f})")
    print(f"wrote {args.out} in {results['wall_seconds']}s")


def cmd_reproduce(args):
    with open(args.config) as f:
        config = json.load(f)
    with open(args.results) as f:
        recorded = json.load(f)
    if recorded["config"] != config:
        print("FAIL: config does not match the recorded run config")
        return 1
    fresh = run_headline(config)
    tol_energy = 0.02
    tol_j = 0.05
    checks = [
        ("grid optimum energy",
         abs(fresh["grid_optimum"]["final_energy"]
             - recorded["grid_optimum"]["final_energy"]) <= tol_energy),
        ("grid optimum J",
         abs(fresh["grid_optimum"]["j_multiplier"]
             - recorded["grid_optimum"]["j_multiplier"]) <= tol_j),
        ("GP/EI best energy",
         abs(fresh["gp_best_energy"] - recorded["gp_best_energy"]) <= tol_energy),
        ("GP/EI evaluations to band",
         fresh["gp_evaluations_to_band"] == recorded["gp_evaluations_to_band"]),
        ("random best energy",
         abs(fresh["random_best_energy"]
             - recorded["random_best_energy"]) <= tol_energy),
    ]
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    if failed:
        print(f"FAIL: reproduction drifted on: {', '.join(failed)}")
        return 1
    print("PASS: reproduction matches the recorded run within tolerance")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mps-tebd-bayesian-quantum-control")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run the headline optimization")
    run_p.add_argument("--config", required=True)
    run_p.add_argument("--out", required=True)
    run_p.set_defaults(func=cmd_run)
    run2d_p = sub.add_parser(
        "run2d", help="run the multi-parameter headline screen and run"
    )
    run2d_p.add_argument("--config", required=True)
    run2d_p.add_argument("--out", required=True)
    run2d_p.set_defaults(func=cmd_run2d)
    noise_p = sub.add_parser(
        "run-noise", help="run the noisy-objective optimization"
    )
    noise_p.add_argument("--config", required=True)
    noise_p.add_argument("--out", required=True)
    noise_p.set_defaults(func=cmd_run_noise)
    rep_p = sub.add_parser("reproduce", help="re-run and compare to recorded results")
    rep_p.add_argument("--config", required=True)
    rep_p.add_argument("--results", required=True)
    rep_p.set_defaults(func=cmd_reproduce)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
