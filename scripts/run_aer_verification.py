"""Recorded Aer verification: Qiskit Aer vs TEBD vs exact.

Runs the two parameter points stated in the v2 name sheet
(N = 8, bond dimension 32, evolution time 1.0, dt = 0.05) and
checks the pre-stated bars:

- |Aer energy - TEBD energy| <= 0.005 at each point
- |Aer energy - exact diagonalization energy| <= 0.01 at each
  point (that gap is the Trotter error, shared by TEBD)

Needs the qiskit extra. Writes results/aer_verification.json.
Run from the repo root with a Qiskit-capable interpreter:
python scripts/run_aer_verification.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.exact import run_exact  # noqa: E402
from mps_tebd_bayesian_quantum_control.qiskit_backend import (  # noqa: E402
    run_aer_experiment,
)
from mps_tebd_bayesian_quantum_control.tebd import run_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

POINTS = [
    {"j_multiplier": 1.9, "h_field": 1.0},
    {"j_multiplier": 1.3, "h_field": 0.7},
]
COMMON = {"n": 8, "chi_max": 32, "total_time": 1.0, "dt": 0.05}
BARS = {"aer_vs_tebd": 0.005, "aer_vs_exact": 0.01}


def main():
    started = time.time()
    records = []
    for point in POINTS:
        aer = run_aer_experiment(
            point["j_multiplier"], h_field=point["h_field"], n=COMMON["n"],
            total_time=COMMON["total_time"], dt=COMMON["dt"],
        )
        tebd = run_experiment(
            point["j_multiplier"], h_field=point["h_field"], n=COMMON["n"],
            chi_max=COMMON["chi_max"], total_time=COMMON["total_time"],
            dt=COMMON["dt"],
        )
        exact = run_exact(
            point["j_multiplier"], h_field=point["h_field"], n=COMMON["n"],
            total_time=COMMON["total_time"],
        )
        records.append({
            "point": point,
            "aer_energy": aer["final_energy"],
            "tebd_energy": tebd["final_energy"],
            "exact_energy": exact["final_energy"],
            "aer_vs_tebd_abs_diff": abs(
                aer["final_energy"] - tebd["final_energy"]
            ),
            "aer_vs_exact_abs_diff": abs(
                aer["final_energy"] - exact["final_energy"]
            ),
            "aer_entropy": aer["entanglement_entropy"],
            "tebd_entropy": tebd["entanglement_entropy"],
        })
    checks = {
        "aer_vs_tebd_within_bar": all(
            r["aer_vs_tebd_abs_diff"] <= BARS["aer_vs_tebd"] for r in records
        ),
        "aer_vs_exact_within_bar": all(
            r["aer_vs_exact_abs_diff"] <= BARS["aer_vs_exact"] for r in records
        ),
    }
    out = {
        "common": COMMON,
        "bars": BARS,
        "points": records,
        "checks": checks,
        "passed": all(checks.values()),
        "wall_seconds": round(time.time() - started, 1),
    }
    path = ROOT / "results" / "aer_verification.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {path}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
