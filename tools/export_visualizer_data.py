"""Export the data the C++ visualizer teaches from.

Two products, both computed from the repo's own machinery and
records, never by hand:

- visualizer/data/landscape.csv: the exact objective landscape,
  the expectation of the fixed target Hamiltonian H(1.0, 1.0)
  after the native TEBD evolution under H(J, h) at N = 5,
  t = 1.0, dt = 0.1, evaluated by the identical exact
  evaluator the hardware loop was scored against
  (scripts/run_hardware_loop.py: make_exact_energy, the
  statevector of the native evolution circuit against the
  target operator). Grid: J in [0.2, 3.0] at 0.05 steps
  (57 points), h in [0.1, 1.0] at 0.025 steps (37 points).

- visualizer/data/campaign1.csv and campaign2.csv: the two
  recorded ibm_kingston hardware campaigns, one row per
  evaluation in record order, extracted from
  results/hardware_loop_campaign.json and
  results/hardware_loop_campaign_replication.json, plus
  visualizer/data/campaigns_meta.json with each campaign's
  recommendation and scoring as recorded.

Consistency gate: before writing anything, every recorded
evaluation's stored exact_energy is recomputed with the
exact evaluator and must agree to 1e-9; a disagreement
aborts the export, so the landscape the visualizer draws
can never drift from the numbers the campaigns were
scored against.

Deterministic, no network. Requires the qiskit extra (the
exact evaluator builds the native circuit with Qiskit):

    python tools/export_visualizer_data.py
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_hardware_loop import make_exact_energy  # noqa: E402

N = 5
J_VALUES = [0.2 + 0.05 * i for i in range(57)]
H_VALUES = [0.1 + 0.025 * i for i in range(37)]
CAMPAIGNS = [
    ("campaign1", "Campaign 1 (ibm_kingston, Dec 1, 2026)",
     "results/hardware_loop_campaign.json"),
    ("campaign2", "Campaign 2, replication (ibm_kingston, Dec 1, 2026)",
     "results/hardware_loop_campaign_replication.json"),
]
OUT_DIR = ROOT / "visualizer" / "data"


def main():
    exact_energy = make_exact_energy(N)

    records = {}
    worst = 0.0
    for key, _label, rel in CAMPAIGNS:
        record = json.loads((ROOT / rel).read_text())
        records[key] = record
        for entry in record["evaluations"]:
            recomputed = exact_energy(tuple(entry["point"]))
            diff = abs(recomputed - float(entry["exact_energy"]))
            worst = max(worst, diff)
    if worst > 1e-9:
        raise SystemExit(
            f"exact evaluator disagrees with the records by {worst:.3e}; "
            "export aborted"
        )
    print(f"consistency gate: max |recomputed - recorded| exact energy "
          f"= {worst:.3e} over "
          f"{sum(len(r['evaluations']) for r in records.values())} "
          "evaluations")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    landscape_path = OUT_DIR / "landscape.csv"
    best = (None, float("inf"))
    with landscape_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["J", "h", "exact_energy"])
        for j_mult in J_VALUES:
            for h_field in H_VALUES:
                energy = exact_energy((j_mult, h_field))
                if energy < best[1]:
                    best = ((j_mult, h_field), energy)
                writer.writerow(
                    [f"{j_mult:.6f}", f"{h_field:.6f}", f"{energy:.12f}"]
                )
    print(f"landscape: {len(J_VALUES) * len(H_VALUES)} points, "
          f"grid argmin {best[1]:.6f} at J={best[0][0]:.2f}, "
          f"h={best[0][1]:.3f} -> {landscape_path}")

    meta = {"campaigns": []}
    for key, label, _rel in CAMPAIGNS:
        record = records[key]
        path = OUT_DIR / f"{key}.csv"
        with path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "order", "phase", "step_index", "J", "h",
                "mitigated_energy", "sigma", "exact_energy", "ei",
                "superseded_by_retry",
            ])
            for order, entry in enumerate(record["evaluations"]):
                writer.writerow([
                    order,
                    entry["phase"],
                    entry["step_index"],
                    f"{entry['point'][0]:.12f}",
                    f"{entry['point'][1]:.12f}",
                    f"{entry['mitigated_energy']:.12f}",
                    f"{entry['sigma']:.12f}",
                    f"{entry["exact_energy"]:.12f}",
                    "" if entry.get("ei") is None
                    else f"{entry['ei']:.12f}",
                    1 if entry.get("superseded_by_retry") else 0,
                ])
        scoring = record["scoring"]
        recommendation = record["recommendation"]
        meta["campaigns"].append({
            "key": key,
            "label": label,
            "file": f"{key}.csv",
            "backend": record.get("backend_selection", {}),
            "recommendation_point": recommendation["point"],
            "recommended_exact_energy":
                scoring["recommended_exact_energy"],
            "recommendation_posterior_mean":
                recommendation["loop_posterior_mean"],
            "confirmation_mitigated_energy":
                recommendation["confirmation_mitigated_energy"],
            "confirmation_sigma": recommendation["confirmation_sigma"],
            "grid_optimum_point": scoring["grid_optimum_point"],
            "grid_optimum_exact_energy":
                scoring["grid_optimum_exact_energy"],
            "bar1_passed_count": sum(
                1 for e in record["evaluations"]
                if not e.get("superseded_by_retry")
                and e["bar1"]["passed"]
            ),
            "bar1_evaluations_of_record":
                scoring["bar1_evaluations_of_record"],
            "bar2_gap": scoring["bar2"]["gap"],
            "bar2_tolerance": scoring["bar2"]["tolerance"],
            "bar2_passed": scoring["bar2"]["passed"],
            "total_ru_usage": scoring["total_ru_usage"],
        })
        print(f"{key}: {len(record['evaluations'])} evaluations "
              f"-> {path}")
    meta_path = OUT_DIR / "campaigns_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"meta -> {meta_path}")


if __name__ == "__main__":
    main()
