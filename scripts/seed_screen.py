"""Seed screen: independent-baseline first-hit comparison at N=10.

Runs the GP/EI loop and an independent random search for seeds 0-9
and records evaluations-to-band for each. This screen motivated the
shared initialization in the headline run: with independent openings,
the first-hit comparison is dominated by opening-draw luck (the GP
reaches the band in 6-8 evaluations whenever the opening contains no
band point, while random search lands anywhere from 1 to never),
so the headline baseline shares the GP run's opening instead.

Run from the repo root: python scripts/seed_screen.py
Writes results/seed_screen.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.optimizer import (  # noqa: E402
    evaluations_to_band,
    random_search,
    run_optimization,
)
from mps_tebd_bayesian_quantum_control.tebd import run_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BOUNDS = (0.2, 3.0)
BAND = 0.02


def main():
    def objective(j):
        return run_experiment(
            j, n=10, chi_max=16, total_time=1.0, dt=0.05
        )["final_energy"]

    grid_js = np.linspace(BOUNDS[0], BOUNDS[1], 15)
    grid_e = [objective(float(j)) for j in grid_js]
    grid_best = min(grid_e)
    band_energy = grid_best + BAND
    rows = []
    for seed in range(10):
        gp_history = run_optimization(
            objective, bounds=BOUNDS, budget=15, n_init=5, seed=seed
        )
        random_energies, random_js = random_search(
            objective, BOUNDS, 15, seed=seed + 1000
        )
        random_history = [
            {"j_multiplier": j, "final_energy": e}
            for j, e in zip(random_js, random_energies)
        ]
        rows.append({
            "seed": seed,
            "init_js": [h["j_multiplier"] for h in gp_history[:5]],
            "gp_evaluations_to_band": evaluations_to_band(
                gp_history, band_energy
            ),
            "random_evaluations_to_band": evaluations_to_band(
                random_history, band_energy
            ),
            "gp_best_energy": min(h["final_energy"] for h in gp_history),
            "random_best_energy": min(random_energies),
        })
        print(rows[-1], flush=True)
    out = {
        "n": 10,
        "chi_max": 16,
        "total_time": 1.0,
        "dt": 0.05,
        "bounds": list(BOUNDS),
        "budget": 15,
        "band": BAND,
        "grid_best_energy": grid_best,
        "band_energy": band_energy,
        "rows": rows,
    }
    path = ROOT / "results" / "seed_screen.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
