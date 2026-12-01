"""Validate the v2.1 hardware-convergence pipeline in simulation.

    python scripts/validate_hardware_convergence.py \
        [--out results/hardware_convergence_validation.json]

Runs the full error-mitigation pipeline (native circuits,
local folding at scales 1..5, per-term extrapolation to scale
0, per-term readout calibration from shallow GHZ and all-plus
circuits whose exact expectations are 1) on Aer with a
synthetic noise model matched to the v2.0.1 hardware
measurement: 0.8 percent depolarizing per two-qubit gate,
1 percent readout error.

Method selection is empirical and clean, per the design
sheet's Nov 30 amendment: four named estimator variants are
compared per candidate protocol on a selection dataset, the
winner is frozen, and the gate is evaluated on an independent
gate dataset (different simulator seed), so the gate is never
graded on the data that chose the method. The gate is the
design sheet's bar:

    |E_mitigated - E_exact| <= max(3 sigma, 0.05 x |E_exact|)
    AND sigma <= 0.05 x |E_exact|,

with sigma the bootstrap standard error of the mitigated
energy. The precision clause keeps a very uncertain estimate
from passing on the width of its own error bars. Candidates
are tried deepest first (by transpiled two-qubit gate count);
the first whose frozen variant passes the gate is the chosen
hardware protocol. No hardware submission happens unless a
protocol passes here.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.qiskit_backend import (  # noqa: E402
    build_evolution_circuit,
    build_measurement_circuits_native,
    estimate_energy_from_counts,
    expectation_terms_from_counts,
    target_hamiltonian_op,
)
from mps_tebd_bayesian_quantum_control.zne import (  # noqa: E402
    SCALE_FACTORS,
    fold_two_qubit_gates,
    mitigated_energy,
)

CANDIDATES = [(1.0, 0.05), (1.0, 0.1), (0.6, 0.1)]
SHOTS = 32768
SELECTION_SEED = 20261130
GATE_SEED = 20261201

VARIANTS = {
    "exponential_135": {"fit": "exponential", "use_scales": (1, 3, 5)},
    "exponential_123": {"fit": "exponential", "use_scales": (1, 2, 3)},
    "quadratic_12345": {
        "fit": "exponential_quadratic",
        "use_scales": (1, 2, 3, 4, 5),
    },
    "richardson_135": {"fit": "richardson", "use_scales": (1, 3, 5)},
}


def exact_energy(circ, n, j_coupling, h_field):
    from qiskit.quantum_info import Statevector

    sv = Statevector.from_instruction(circ)
    op = target_hamiltonian_op(n, j_coupling, h_field)
    return float(np.real(sv.expectation_value(op)))


def transpiled_two_qubit_count(circ):
    """Two-qubit gate count and depth on a marrakesh-class backend."""
    from qiskit import transpile

    backend = None
    try:
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

        backend = FakeMarrakesh()
    except Exception:
        backend = None
    if backend is not None:
        t = transpile(circ, backend, optimization_level=3)
    else:
        t = transpile(
            circ,
            basis_gates=["cz", "rz", "sx", "x"],
            coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
            optimization_level=3,
        )
    two_q = sum(
        count
        for name, count in t.count_ops().items()
        if name in ("cz", "cx", "ecr")
    )
    return {"two_qubit_gates": int(two_q), "depth": int(t.depth())}


def noisy_counts(circ, noise_model, shots, seed):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    t = transpile(
        circ,
        basis_gates=["cz", "rz", "sx", "x"],
        coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
        optimization_level=0,
        seed_transpiler=seed,
    )
    backend = AerSimulator(noise_model=noise_model)
    result = backend.run(
        t, shots=shots, seed_simulator=seed
    ).result()
    return result.get_counts()


def make_noise_model():
    from qiskit_aer.noise import NoiseModel, ReadoutError
    from qiskit_aer.noise.errors import depolarizing_error

    model = NoiseModel()
    model.add_all_qubit_quantum_error(
        depolarizing_error(0.008, 2), ["cz"]
    )
    model.add_all_qubit_readout_error(
        ReadoutError([[0.99, 0.01], [0.01, 0.99]])
    )
    return model


def measure_calibration(n, noise_model, shots, seed):
    """Per-term calibration factors from shallow known circuits.

    GHZ preparation measured in Z gives every ZZ bond an exact
    expectation of 1; the all-plus state measured in X gives
    every site an exact expectation of 1. Whatever the noise
    leaves of those values is the per-term factor (readout,
    plus the shallow prep's own gate noise) that the pipeline
    divides out before extrapolating.
    """
    import qiskit

    ghz = qiskit.QuantumCircuit(n)
    ghz.h(n - 1)
    for q in range(n - 2, -1, -1):
        ghz.cx(q + 1, q)
    ghz.measure_all()
    plus = qiskit.QuantumCircuit(n)
    plus.h(range(n))
    plus.h(range(n))
    plus.measure_all()
    return expectation_terms_from_counts(
        noisy_counts(ghz, noise_model, shots, seed),
        noisy_counts(plus, noise_model, shots, seed),
        n,
    )


def collect_counts(circ_z, circ_x, noise_model, seed):
    counts_by_scale = {}
    for scale in SCALE_FACTORS:
        counts_by_scale[scale] = (
            noisy_counts(
                fold_two_qubit_gates(circ_z, scale),
                noise_model, SHOTS, seed,
            ),
            noisy_counts(
                fold_two_qubit_gates(circ_x, scale),
                noise_model, SHOTS, seed,
            ),
        )
    return counts_by_scale


def bootstrap_sigma(counts_by_scale, n, j_coupling, h_field,
                    calibration, variant, seed, reps=200):
    rng = np.random.default_rng(seed)

    def resample(counts):
        keys = list(counts)
        probs = np.array([counts[k] for k in keys], dtype=float)
        probs /= probs.sum()
        draws = rng.multinomial(int(sum(counts.values())), probs)
        return {k: int(d) for k, d in zip(keys, draws) if d > 0}

    energies = []
    for _ in range(reps):
        sample = {
            s: (resample(pair[0]), resample(pair[1]))
            for s, pair in counts_by_scale.items()
        }
        energies.append(
            mitigated_energy(
                sample, n, j_coupling, h_field,
                calibration=calibration, **variant,
            )["energy"]
        )
    return float(np.std(energies))


def evaluate_candidate(total_time, dt, config, noise_model):
    from mps_tebd_bayesian_quantum_control.exact import run_exact

    n = int(config["n"])
    j_mult = config["j_multiplier"]
    h_field = config["h_field"]
    j0 = config.get("j0", 1.0)
    j_target = config["target_j_multiplier"] * j0
    h_target = config["target_h_field"]

    circ_z, circ_x = build_measurement_circuits_native(
        j_mult, j0=j0, h_field=h_field, n=n,
        total_time=total_time, dt=dt,
    )
    evol_z = circ_z.copy()
    evol_z.remove_final_measurements()
    e_exact = exact_energy(evol_z, n, j_target, h_target)
    unitary = build_evolution_circuit(
        j_mult, j0=j0, h_field=h_field, n=n,
        total_time=total_time, dt=dt,
    )
    e_unitary = exact_energy(unitary, n, j_target, h_target)
    ed = run_exact(
        j_mult, j0=j0, h_field=h_field, n=n,
        total_time=total_time,
    )
    record = {
        "total_time": total_time,
        "dt": dt,
        "exact_energy_native": e_exact,
        "exact_energy_unitary_circuit": e_unitary,
        "exact_energy_ed": float(ed["final_energy"]),
        "native_vs_unitary_abs": abs(e_exact - e_unitary),
        "native_vs_ed_abs": abs(e_exact - float(ed["final_energy"])),
        "transpiled_scale1": transpiled_two_qubit_count(circ_z),
        "shots_per_circuit": SHOTS,
    }

    # Selection dataset: every variant is scored against the
    # exact energy; the winner is frozen for the gate.
    sel_counts = collect_counts(circ_z, circ_x, noise_model,
                                SELECTION_SEED)
    sel_cal = measure_calibration(n, noise_model, SHOTS,
                                  SELECTION_SEED)
    selection = {}
    for name, variant in VARIANTS.items():
        mit = mitigated_energy(
            sel_counts, n, j_target, h_target,
            calibration=sel_cal, **variant,
        )
        selection[name] = {
            "mitigated_energy": mit["energy"],
            "abs_error": abs(mit["energy"] - e_exact),
            "fallbacks": mit["fallbacks"],
        }
    chosen_variant = min(
        selection, key=lambda k: selection[k]["abs_error"]
    )
    record["selection"] = selection
    record["chosen_variant"] = chosen_variant
    record["raw_energy_selection"] = estimate_energy_from_counts(
        *sel_counts[1], n, j_target, h_target
    )

    # Gate dataset: independent seed, frozen variant only.
    gate_counts = collect_counts(circ_z, circ_x, noise_model,
                                 GATE_SEED)
    gate_cal = measure_calibration(n, noise_model, SHOTS, GATE_SEED)
    variant = VARIANTS[chosen_variant]
    mit = mitigated_energy(
        gate_counts, n, j_target, h_target,
        calibration=gate_cal, **variant,
    )
    sigma = bootstrap_sigma(
        gate_counts, n, j_target, h_target, gate_cal, variant,
        GATE_SEED,
    )
    bar = max(3.0 * sigma, 0.05 * abs(e_exact))
    record["gate"] = {
        "mitigated_energy": mit["energy"],
        "raw_energy": estimate_energy_from_counts(
            *gate_counts[1], n, j_target, h_target
        ),
        "mitigated_sigma_bootstrap": sigma,
        "mean_decay_per_unit": mit["mean_decay_per_unit"],
        "fallbacks": mit["fallbacks"],
        "bar": bar,
        "abs_error_mitigated": abs(mit["energy"] - e_exact),
        "precision_ok": bool(sigma <= 0.05 * abs(e_exact)),
        "passed": bool(
            abs(mit["energy"] - e_exact) <= bar
            and sigma <= 0.05 * abs(e_exact)
        ),
        "calibration": gate_cal,
    }
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/hardware_job.json"
    )
    parser.add_argument(
        "--out", default="results/hardware_convergence_validation.json"
    )
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)

    noise_model = make_noise_model()
    records = []
    for total_time, dt in CANDIDATES:
        rec = evaluate_candidate(total_time, dt, config, noise_model)
        records.append(rec)
        g = rec["gate"]
        print(
            f"t={total_time} dt={dt}:"
            f" 2q={rec['transpiled_scale1']['two_qubit_gates']}"
            f" exact={rec['exact_energy_native']:.4f}"
            f" variant={rec['chosen_variant']}"
            f" gate raw={g['raw_energy']:.4f}"
            f" mitigated={g['mitigated_energy']:.4f}"
            f" (sigma {g['mitigated_sigma_bootstrap']:.4f})"
            f" bar={g['bar']:.4f} passed={g['passed']}"
        )
    records.sort(
        key=lambda r: -r["transpiled_scale1"]["two_qubit_gates"]
    )
    chosen = next((r for r in records if r["gate"]["passed"]), None)
    out = {
        "config": config,
        "noise_model": {
            "two_qubit_depolarizing": 0.008,
            "readout_error": 0.01,
            "matched_to": "v2.0.1 hardware run dc71jkds2omc738iqfl0",
        },
        "bar_rule": "|E_mit - E_exact| <= max(3 sigma, 0.05 |E_exact|) and sigma <= 0.05 |E_exact|",
        "variants": list(VARIANTS),
        "selection_seed": SELECTION_SEED,
        "gate_seed": GATE_SEED,
        "candidates_deepest_first": records,
        "chosen_protocol": (
            {
                "total_time": chosen["total_time"],
                "dt": chosen["dt"],
                "variant": chosen["chosen_variant"],
            }
            if chosen
            else None
        ),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"chosen protocol: {out['chosen_protocol']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
