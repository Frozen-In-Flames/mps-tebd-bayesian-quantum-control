"""Run the v2.1 hardware convergence campaign (one command).

    IBM_QUANTUM_TOKEN=<token> python \
        scripts/run_convergence_campaign.py \
        [--config configs/hardware_job.json] \
        [--out results/hardware_convergence_run.json]
    python scripts/run_convergence_campaign.py --dry-run

Submits the error-mitigated measurement campaign designed in
the v2.1 design sheet to IBM Quantum hardware and evaluates
the pre-stated convergence bar on the returned counts:

    |E_mitigated - E_exact| <= max(3 sigma, 0.05 x |E_exact|)
    AND sigma <= 0.05 x |E_exact|,

with sigma the bootstrap standard error of the mitigated
energy. The bar is reported pass or fail as measured; it does
not move after the run.

Campaign design (frozen before submission, from the
simulation gate in scripts/validate_hardware_convergence.py,
where all three candidate protocols passed after the
nearest-neighbor GHZ preparation fix):

- Protocol: native circuits at total_time 1.0, dt 0.1. The
  deepest candidate (dt 0.05) also passed the gate, but its
  shot requirement for the precision clause prices the
  campaign above the design sheet's budget; this protocol
  passed with margin (simulated error 0.065 against a 0.271
  bar) at roughly a quarter of the QPU cost.
- Estimator variant exponential_123: per-term exponential
  extrapolation over folded scales {1, 2, 3} with per-term
  readout calibration, selected on independent selection
  data in the validation and frozen there.
- Circuits (10, one job, 8192 shots each): the Z-basis and
  X-basis native measurement circuits folded at scales 1, 2,
  3; the two calibration circuits (GHZ chain measured in Z,
  all-plus measured in X, exact expectation 1 per term); and
  the GHZ circuit folded at scales 2 and 3 as the folding
  witness. The witness audits that folding survived the
  runtime transpiler on the real device: if the scale-3 GHZ
  retention is not below the scale-1 retention, folding did
  not amplify noise and the mitigated result is invalid on
  its face, which the record states.
- Sampler options: Pauli twirling of two-qubit gates and
  dynamical decoupling enabled, per the design sheet, so the
  device noise is as close to the stochastic model the
  extrapolation assumes as the runtime allows.
- Circuits are transpiled locally against the chosen backend
  at optimization level 0 with an explicit initial layout on
  a connected physical qubit chain, and the transpiled
  two-qubit counts are recorded per circuit. Level 0 is
  load-bearing: the first dry run of this script used level
  1 and the transpiler's optimization loop cancelled every
  folded pair (all scales transpiled to the identical gate
  count and the witness showed no decay), which the witness
  audit caught before any QPU time was spent.

--dry-run runs the identical pipeline against Aer with the
noise model matched to the v2.0.1 hardware measurement, so
the wiring is verified end to end without a token or QPU
time. The token comes from the IBM_QUANTUM_TOKEN environment
variable and is never stored in the repo, the config, or the
output.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.qiskit_backend import (  # noqa: E402
    TOKEN_ENV_VAR,
    build_measurement_circuits_native,
    counts_from_pub_result,
    expectation_terms_from_counts,
    target_hamiltonian_op,
)
from mps_tebd_bayesian_quantum_control.zne import (  # noqa: E402
    fold_two_qubit_gates,
    mitigated_energy,
)

ROOT = Path(__file__).resolve().parent.parent

TOTAL_TIME = 1.0
DT = 0.1
SCALES = (1, 2, 3)
SHOTS = 8192
VARIANT = {"fit": "exponential", "use_scales": SCALES}
BOOTSTRAP_SEED = 20261202


def calibration_circuits(n):
    """GHZ chain (Z) and all-plus (X) circuits, exact value 1."""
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
    return ghz, plus


def build_campaign(n, j_multiplier, j0, h_field):
    """The campaign circuits in submission order, with labels."""
    circ_z, circ_x = build_measurement_circuits_native(
        j_multiplier, j0=j0, h_field=h_field, n=n,
        total_time=TOTAL_TIME, dt=DT,
    )
    ghz, plus = calibration_circuits(n)
    ghz_evol = ghz.copy()
    ghz_evol.remove_final_measurements()
    circuits = []
    for scale in SCALES:
        circuits.append((
            f"evolution_z_scale{scale}",
            fold_two_qubit_gates(circ_z, scale),
        ))
        circuits.append((
            f"evolution_x_scale{scale}",
            fold_two_qubit_gates(circ_x, scale),
        ))
    circuits.append(("calibration_ghz_z", ghz))
    circuits.append(("calibration_plus_x", plus))
    for scale in (2, 3):
        folded = fold_two_qubit_gates(ghz_evol, scale)
        folded.measure_all()
        circuits.append((f"witness_ghz_scale{scale}", folded))
    return circuits


def exact_native_energy(n, j_multiplier, j0, h_field,
                        j_target, h_target):
    from qiskit.quantum_info import Statevector

    from mps_tebd_bayesian_quantum_control.qiskit_backend import (
        build_evolution_circuit_native,
    )

    circ = build_evolution_circuit_native(
        j_multiplier, j0=j0, h_field=h_field, n=n,
        total_time=TOTAL_TIME, dt=DT,
    )
    sv = Statevector.from_instruction(circ)
    op = target_hamiltonian_op(n, j_target, h_target)
    return float(np.real(sv.expectation_value(op)))


def bootstrap_sigma(counts_by_scale, n, j_coupling, h_field,
                    calibration, reps=200):
    rng = np.random.default_rng(BOOTSTRAP_SEED)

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
                calibration=calibration, **VARIANT,
            )["energy"]
        )
    return float(np.std(energies))


def evaluate(counts_by_label, n, j_multiplier, j0, h_field,
             j_target, h_target):
    """Bar evaluation and witness audit from campaign counts."""
    counts_by_scale = {
        s: (
            counts_by_label[f"evolution_z_scale{s}"],
            counts_by_label[f"evolution_x_scale{s}"],
        )
        for s in SCALES
    }
    calibration = expectation_terms_from_counts(
        counts_by_label["calibration_ghz_z"],
        counts_by_label["calibration_plus_x"],
        n,
    )
    mit = mitigated_energy(
        counts_by_scale, n, j_target, h_target,
        calibration=calibration, **VARIANT,
    )
    sigma = bootstrap_sigma(
        counts_by_scale, n, j_target, h_target, calibration
    )
    e_exact = exact_native_energy(
        n, j_multiplier, j0, h_field, j_target, h_target
    )
    bar = max(3.0 * sigma, 0.05 * abs(e_exact))
    witness = {}
    for s in (1, 2, 3):
        if s == 1:
            w_counts = counts_by_label["calibration_ghz_z"]
        else:
            w_counts = counts_by_label[f"witness_ghz_scale{s}"]
        terms = expectation_terms_from_counts(w_counts, w_counts, n)
        witness[f"scale{s}"] = float(np.mean(terms["zz"]))
    return {
        "exact_energy_native": e_exact,
        "mitigated": mit,
        "mitigated_sigma_bootstrap": sigma,
        "calibration": calibration,
        "bar": bar,
        "abs_error_mitigated": abs(mit["energy"] - e_exact),
        "precision_ok": bool(sigma <= 0.05 * abs(e_exact)),
        "passed": bool(
            abs(mit["energy"] - e_exact) <= bar
            and sigma <= 0.05 * abs(e_exact)
        ),
        "witness_ghz_mean_zz_retention": witness,
        "witness_decay_ok": bool(
            witness["scale3"] < witness["scale1"]
        ),
    }


def two_qubit_counts(circuits):
    out = {}
    for label, circ in circuits:
        out[label] = int(sum(
            count
            for name, count in circ.count_ops().items()
            if name in ("cz", "cx", "ecr")
        ))
    return out


def run_dry(config):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError
    from qiskit_aer.noise.errors import depolarizing_error

    n = int(config["n"])
    circuits = build_campaign(
        n, config["j_multiplier"], config.get("j0", 1.0),
        config["h_field"],
    )
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.008, 2), ["cz"]
    )
    noise_model.add_all_qubit_readout_error(
        ReadoutError([[0.99, 0.01], [0.01, 0.99]])
    )
    backend = AerSimulator(noise_model=noise_model)
    counts_by_label = {}
    transpiled = []
    for label, circ in circuits:
        t = transpile(
            circ,
            basis_gates=["cz", "rz", "sx", "x"],
            coupling_map=[[i, i + 1] for i in range(n - 1)]
            + [[i + 1, i] for i in range(n - 1)],
            optimization_level=0,
            seed_transpiler=BOOTSTRAP_SEED,
        )
        transpiled.append((label, t))
        result = backend.run(
            t, shots=SHOTS, seed_simulator=BOOTSTRAP_SEED
        ).result()
        counts_by_label[label] = result.get_counts()
    record = {
        "mode": "dry_run_aer_matched_noise",
        "transpiled_two_qubit_counts": two_qubit_counts(transpiled),
    }
    record.update(evaluate(
        counts_by_label, n,
        config["j_multiplier"], config.get("j0", 1.0),
        config["h_field"],
        config["target_j_multiplier"] * config.get("j0", 1.0),
        config["target_h_field"],
    ))
    return record


def qubit_chain(coupling_pairs, n):
    """A path of n distinct connected qubits from a coupling map.

    Returns the path as a list of physical qubit indices, or
    raises if the coupling map has no such path. Used as the
    transpiler's initial layout so every nearest-neighbor
    gate lands on physically adjacent qubits and no SWAP
    routing is needed at optimization level 0.
    """
    adjacency = {}
    for a, b in coupling_pairs:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    def extend(path):
        if len(path) == n:
            return path
        for nxt in adjacency[path[-1]]:
            if nxt not in path:
                found = extend(path + [nxt])
                if found is not None:
                    return found
        return None

    for start in sorted(adjacency):
        found = extend([start])
        if found is not None:
            return found
    raise ValueError(f"no connected chain of {n} qubits")


def run_hardware(config, token):
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    n = int(config["n"])
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform", token=token
    )
    backend_name = config.get("backend", "least_busy")
    if backend_name == "least_busy":
        backend = service.least_busy(
            operational=True, simulator=False, min_num_qubits=n
        )
    else:
        backend = service.backend(backend_name)
    circuits = build_campaign(
        n, config["j_multiplier"], config.get("j0", 1.0),
        config["h_field"],
    )
    chain = qubit_chain(
        [tuple(edge) for edge in backend.coupling_map], n
    )
    transpiled = [
        (
            label,
            transpile(
                circ, backend, optimization_level=0,
                initial_layout=chain,
            ),
        )
        for label, circ in circuits
    ]
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = SHOTS
    sampler.options.twirling.enable_gates = True
    sampler.options.dynamical_decoupling.enable = True
    job = sampler.run([t for _, t in transpiled])
    print(f"submitted job {job.job_id()}; waiting for the result...")
    result = job.result()
    counts_by_label = {
        label: counts_from_pub_result(result[i])
        for i, (label, _) in enumerate(transpiled)
    }
    record = {
        "mode": "hardware",
        "job_id": job.job_id(),
        "backend": str(job.backend()),
        "qubit_chain": chain,
        "transpiled_two_qubit_counts": two_qubit_counts(transpiled),
    }
    try:
        record["job_metrics"] = job.metrics()
    except Exception:
        pass
    record.update(evaluate(
        counts_by_label, n,
        config["j_multiplier"], config.get("j0", 1.0),
        config["h_field"],
        config["target_j_multiplier"] * config.get("j0", 1.0),
        config["target_h_field"],
    ))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "hardware_job.json")
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)

    if args.dry_run:
        record = run_dry(config)
        default_out = "results/hardware_convergence_dryrun.json"
    else:
        token = os.environ.get(TOKEN_ENV_VAR)
        if not token:
            print(
                f"refusing to submit: {TOKEN_ENV_VAR} is not set. "
                "Provide the IBM Quantum token through the "
                "environment; it is never stored in the repo or "
                "a config file."
            )
            return 2
        record = run_hardware(config, token)
        default_out = "results/hardware_convergence_run.json"
    record["config"] = config
    record["protocol"] = {
        "total_time": TOTAL_TIME, "dt": DT, "scales": SCALES,
        "shots_per_circuit": SHOTS, "variant": "exponential_123",
    }
    out_path = args.out or str(ROOT / default_out)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    summary = {
        k: record[k]
        for k in (
            "mode", "exact_energy_native", "bar",
            "abs_error_mitigated", "precision_ok", "passed",
            "witness_decay_ok",
        )
    }
    summary["mitigated_energy"] = record["mitigated"]["energy"]
    summary["sigma"] = record["mitigated_sigma_bootstrap"]
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
