"""Recorded noise verification: trajectories vs the exact reference.

Runs the verification config stated in the v2 name sheet
(N = 6, bond dimension 8, evolution time 0.5, dt = 0.05,
J multiplier 1.7, h = 1.0, p_dephase = 0.02, p_depolarize = 0.01)
with 8192 trajectories and checks the pre-stated bars:

- |trajectory-mean energy - exact channel energy| <= 0.05
- standard error of the mean <= 0.025
- |averaged-state entropy - exact entropy| <= 0.05

Writes results/noise_verification.json. Takes about 8 minutes.
Run from the repo root: python scripts/run_noise_verification.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.exact import run_exact_noisy  # noqa: E402
from mps_tebd_bayesian_quantum_control.noise import run_noisy_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    "j_multiplier": 1.7,
    "h_field": 1.0,
    "n": 6,
    "chi_max": 8,
    "total_time": 0.5,
    "dt": 0.05,
    "p_dephase": 0.02,
    "p_depolarize": 0.01,
    "n_trajectories": 8192,
    "seed": 1234,
}
BARS = {"energy_abs_diff": 0.05, "energy_sem": 0.025, "entropy_abs_diff": 0.05}


def main():
    started = time.time()
    traj = run_noisy_experiment(
        CONFIG["j_multiplier"], h_field=CONFIG["h_field"], n=CONFIG["n"],
        chi_max=CONFIG["chi_max"], total_time=CONFIG["total_time"],
        dt=CONFIG["dt"], p_dephase=CONFIG["p_dephase"],
        p_depolarize=CONFIG["p_depolarize"],
        n_trajectories=CONFIG["n_trajectories"], seed=CONFIG["seed"],
        averaged_state_entropy=True,
    )
    exact = run_exact_noisy(
        CONFIG["j_multiplier"], h_field=CONFIG["h_field"], n=CONFIG["n"],
        total_time=CONFIG["total_time"], dt=CONFIG["dt"],
        p_dephase=CONFIG["p_dephase"],
        p_depolarize=CONFIG["p_depolarize"],
    )
    energy_diff = abs(traj["final_energy"] - exact["final_energy"])
    entropy_diff = abs(traj["entanglement_entropy"]
                       - exact["entanglement_entropy"])
    checks = {
        "energy_within_bar": energy_diff <= BARS["energy_abs_diff"],
        "sem_within_bar": traj["final_energy_sem"] <= BARS["energy_sem"],
        "entropy_within_bar": entropy_diff <= BARS["entropy_abs_diff"],
    }
    out = {
        "config": CONFIG,
        "bars": BARS,
        "trajectory_mean_energy": traj["final_energy"],
        "trajectory_energy_sem": traj["final_energy_sem"],
        "trajectory_energy_std": traj["final_energy_std"],
        "exact_energy": exact["final_energy"],
        "energy_abs_diff": energy_diff,
        "trajectory_averaged_state_entropy": traj["entanglement_entropy"],
        "exact_entropy": exact["entanglement_entropy"],
        "entropy_abs_diff": entropy_diff,
        "checks": checks,
        "passed": all(checks.values()),
        "wall_seconds": round(time.time() - started, 1),
    }
    path = ROOT / "results" / "noise_verification.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {path}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
