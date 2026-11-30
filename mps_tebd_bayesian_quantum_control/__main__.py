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

from .gp import GaussianProcess, expected_improvement
from .optimizer import evaluations_to_band, random_search, run_optimization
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
    rep_p = sub.add_parser("reproduce", help="re-run and compare to recorded results")
    rep_p.add_argument("--config", required=True)
    rep_p.add_argument("--results", required=True)
    rep_p.set_defaults(func=cmd_reproduce)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
