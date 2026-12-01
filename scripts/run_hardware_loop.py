"""Run the v2.2 hardware-in-the-loop optimization (one command).

    IBM_QUANTUM_TOKEN=<token> python \
        scripts/run_hardware_loop.py \
        [--config configs/hardware_job.json] \
        [--out results/hardware_loop_run.json]
    python scripts/run_hardware_loop.py --dry-run \
        [--seed <base seed>] \
        [--out results/hardware_loop_rehearsal.json]

Drives the Bayesian optimization loop of the v2.2 design
sheet closed-loop on IBM Quantum hardware: every function
evaluation is one job through the frozen v2.1 campaign
pipeline (native circuits at t = 1.0, dt = 0.1, folded
scales {1, 2, 3}, per-term readout calibration, exponential
extrapolation, 8192 shots per circuit, twirling and
dynamical decoupling, transpilation at optimization level 0
on an explicit qubit chain), and the GP/EI machinery of
hardware_loop.py consumes the mitigated estimates with their
bootstrap sigmas as known observation noise.

The objective is the v2 multi-parameter objective at N = 5:
evolve under H(J_mult, h) and measure the fixed target
Hamiltonian H(J = 1.0, h = 1.0), over J_mult in [0.2, 3.0]
and h in [0.1, 1.0]. The loop never sees exact energies;
they are computed classically only for the bar checks and
the final scoring.

Bars (design sheet, stated in advance, reported pass or
fail as measured): bar 1, every evaluation within
max(3 sigma, 0.05 |E_exact|) of the exact energy at its own
point with sigma <= max(0.05 |E_exact|, 0.15) (the precision
clause as amended by Amendment 8, ladder step 3 of Aries's
Nov 30, 2026 authorization, applied prospectively; the
Amendment 1 to 7 rehearsal failures stand as recorded
under the original clause); bar 2, the recommended
point's exact energy within 0.15 of the dense-grid exact
optimum; budget (Amendment 2, loop phase trimmed by
Amendment 5, cap raised by Amendment 7), 6 loop evaluations plus a 2-point
replication round plus 1 confirmation plus a 2-evaluation
precision-retry reserve, at most 11 evaluations and at
most 4.51 RUs total. Sampling design (Amendment 3, bonus
restricted by Amendment 4, screening and retry added by
Amendment 5, corner trap excluded by Amendment 6, second retry added by Amendment 7): the 6 loop evaluations open with 3 fixed
points, two of them on the h = 1.0 boundary, and the EI
candidate set includes the faces of the bounds box with
a selection bonus that applies only to the h faces
(J-face candidates compete at raw EI); candidates with
J >= 2.6 and h at a bound are removed from selection
(the Amendment 6 corner exclusion, ladder step 1 of
Aries's Nov 30, 2026 fallback authorization); EI proposals are
screened for precision feasibility (a candidate whose
0.05 x |GP posterior mean| falls below the 0.13 noise
floor is not selected while a feasible candidate
exists), and the first two loop or replication evaluations
whose sigma exceeds their precision limit are each re-measured
once from the reserve, the failed draws staying in the
record marked superseded_by_retry. In hardware mode the
retry trigger checks sigma against 0.05 x |mitigated
estimate| (no exact energy exists at decision time); in
rehearsal it checks against 0.05 x |E_exact|. Bars,
evaluator, and the replication round are unchanged.

The record is written after every evaluation. A restarted
run resumes from the record: recorded steps are reused and
only the missing evaluations are submitted, so an
interruption never re-spends QPU time on a finished step.

--dry-run executes the identical loop against Aer with the
noise model matched to the v2.0.1 hardware measurement (the
v2.1 campaign's dry-run model), writing the rehearsal
record; its per-evaluation RU figure is the v2.1 campaign's
measured 0.41 RUs per job, marked as an estimate. --seed
sets the dry-run base seed (default LOOP_SEED): each
evaluation's simulator seed derives from the base seed, the
point, and how many times the point has already been
evaluated, so a replication or confirmation of a point is a
fresh noise draw, and different base seeds give independent
rehearsals (the Amendment 2 gate runs five of them). The
token comes from the IBM_QUANTUM_TOKEN environment
variable and is never stored in the repo, the config, or
the output.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_convergence_campaign as campaign  # noqa: E402
from mps_tebd_bayesian_quantum_control import hardware_loop as hl  # noqa: E402
from mps_tebd_bayesian_quantum_control.qiskit_backend import (  # noqa: E402
    TOKEN_ENV_VAR,
    counts_from_pub_result,
)

ROOT = Path(__file__).resolve().parent.parent
N = 5
LOOP_SEED = 20261203
DRY_RUN_RU_PER_JOB = 0.41


def make_exact_energy(n):
    """Classical exact energy of the native circuit at a point.

    The statevector of the identical native evolution circuit
    against the fixed target Hamiltonian: the v2.1 campaign's
    exact reference, used only for bar checks and scoring.
    """
    def exact_energy(point):
        params = hl.evaluation_parameters(point)
        return campaign.exact_native_energy(
            n,
            params["j_multiplier"], params["j0"], params["h_field"],
            params["target_j_coupling"], params["target_h_field"],
        )
    return exact_energy


def _evaluation_extras(ev, transpiled):
    return {
        "raw_energy_scale1": ev["mitigated"]["raw_energy_scale1"],
        "fallbacks": ev["mitigated"]["fallbacks"],
        "mean_decay_per_unit": ev["mitigated"]["mean_decay_per_unit"],
        "witness_ghz_mean_zz_retention":
            ev["witness_ghz_mean_zz_retention"],
        "witness_decay_ok": ev["witness_decay_ok"],
        "transpiled_two_qubit_counts":
            campaign.two_qubit_counts(transpiled),
    }


def _point_seed(point, occurrence, base_seed=LOOP_SEED):
    j_ms = int(round(point[0] * 1000))
    h_ms = int(round(point[1] * 1000))
    return base_seed + occurrence * 1000003 + j_ms * 1009 + h_ms


def make_dry_evaluator(record, n, base_seed=LOOP_SEED):
    """The campaign pipeline against the matched Aer noise model."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError
    from qiskit_aer.noise.errors import depolarizing_error

    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.008, 2), ["cz"]
    )
    noise_model.add_all_qubit_readout_error(
        ReadoutError([[0.99, 0.01], [0.01, 0.99]])
    )
    backend = AerSimulator(noise_model=noise_model)
    coupling = (
        [[i, i + 1] for i in range(n - 1)]
        + [[i + 1, i] for i in range(n - 1)]
    )

    def evaluate_point(point):
        params = hl.evaluation_parameters(point)
        occurrence = sum(
            1 for e in record["evaluations"]
            if e["point"] == [float(v) for v in point]
        )
        seed = _point_seed(point, occurrence, base_seed)
        circuits = campaign.build_campaign(
            n, params["j_multiplier"], params["j0"],
            params["h_field"],
        )
        counts_by_label = {}
        transpiled = []
        for label, circ in circuits:
            t = transpile(
                circ,
                basis_gates=["cz", "rz", "sx", "x"],
                coupling_map=coupling,
                optimization_level=0,
                seed_transpiler=seed,
            )
            transpiled.append((label, t))
            result = backend.run(
                t, shots=campaign.SHOTS, seed_simulator=seed
            ).result()
            counts_by_label[label] = result.get_counts()
        ev = campaign.evaluate(
            counts_by_label, n,
            params["j_multiplier"], params["j0"], params["h_field"],
            params["target_j_coupling"], params["target_h_field"],
        )
        out = {
            "energy": ev["mitigated"]["energy"],
            "sigma": ev["mitigated_sigma_bootstrap"],
            "ru_usage": DRY_RUN_RU_PER_JOB,
            "ru_usage_is_estimate": True,
            "simulator_seed": seed,
        }
        out.update(_evaluation_extras(ev, transpiled))
        return out

    return evaluate_point


def make_hardware_evaluator(record, n, backend):
    """The campaign pipeline as one SamplerV2 job per evaluation."""
    from qiskit import transpile
    from qiskit_ibm_runtime import SamplerV2

    chain = campaign.qubit_chain(
        [tuple(edge) for edge in backend.coupling_map], n
    )

    def evaluate_point(point):
        params = hl.evaluation_parameters(point)
        circuits = campaign.build_campaign(
            n, params["j_multiplier"], params["j0"],
            params["h_field"],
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
        sampler.options.default_shots = campaign.SHOTS
        sampler.options.twirling.enable_gates = True
        sampler.options.dynamical_decoupling.enable = True
        job = sampler.run([t for _, t in transpiled])
        print(
            f"submitted job {job.job_id()} for point "
            f"({point[0]:.4f}, {point[1]:.4f}); waiting..."
        )
        result = job.result()
        counts_by_label = {
            label: counts_from_pub_result(result[i])
            for i, (label, _) in enumerate(transpiled)
        }
        ev = campaign.evaluate(
            counts_by_label, n,
            params["j_multiplier"], params["j0"], params["h_field"],
            params["target_j_coupling"], params["target_h_field"],
        )
        out = {
            "energy": ev["mitigated"]["energy"],
            "sigma": ev["mitigated_sigma_bootstrap"],
            "job_id": job.job_id(),
            "backend": str(job.backend()),
            "qubit_chain": chain,
            "ru_usage": None,
            "ru_usage_is_estimate": False,
        }
        try:
            metrics = job.metrics()
            out["job_metrics"] = metrics
            usage = metrics.get("usage", {})
            if isinstance(usage, dict) and "value" in usage:
                out["ru_usage"] = float(usage["value"])
        except Exception:
            pass
        out.update(_evaluation_extras(ev, transpiled))
        return out

    return evaluate_point


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "hardware_job.json")
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.load(f)
    n = int(config.get("n", N))

    mode = "dry_run_aer_matched_noise" if args.dry_run else "hardware"
    default_out = (
        "results/hardware_loop_rehearsal.json" if args.dry_run
        else "results/hardware_loop_run.json"
    )
    out_path = args.out or str(ROOT / default_out)

    record = None
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)
        if existing.get("mode") != mode:
            print(
                f"refusing to resume: {out_path} holds a "
                f"{existing.get('mode')!r} record, this run is "
                f"{mode!r}."
            )
            return 2
        record = existing
        print(
            f"resuming {out_path}: "
            f"{len(record['evaluations'])} evaluations recorded"
        )
    if record is None:
        record = hl.new_record(mode)
    base_seed = LOOP_SEED
    if args.dry_run:
        stored_seed = record.get("dry_run_base_seed")
        if args.seed is not None:
            if stored_seed is not None and stored_seed != args.seed:
                print(
                    f"refusing to resume: {out_path} holds a "
                    f"dry-run record with base seed "
                    f"{stored_seed}, this run asked for "
                    f"{args.seed}."
                )
                return 2
            base_seed = args.seed
        elif stored_seed is not None:
            base_seed = stored_seed
        record["dry_run_base_seed"] = base_seed
    record["protocol"] = {
        "total_time": campaign.TOTAL_TIME,
        "dt": campaign.DT,
        "scales": list(campaign.SCALES),
        "shots_per_circuit": campaign.SHOTS,
        "variant": "exponential_123",
        "n": n,
    }

    def save(rec):
        with open(out_path, "w") as f:
            json.dump(rec, f, indent=2)

    if args.dry_run:
        evaluate = make_dry_evaluator(record, n, base_seed=base_seed)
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
        from qiskit_ibm_runtime import QiskitRuntimeService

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
        record["backend_selection"] = str(backend)
        evaluate = make_hardware_evaluator(record, n, backend)

    hl.run_loop(evaluate, make_exact_energy(n), record, save=save)
    hl.score_run(record, make_exact_energy(n))
    save(record)

    print(f"\nloop record: {out_path}")
    for e in record["evaluations"]:
        marker = (
            " [superseded by retry]"
            if e.get("superseded_by_retry")
            else " [retry]" if e.get("is_retry") else ""
        )
        print(
            f"  {e['phase']:12s} point "
            f"({e['point'][0]:.4f}, {e['point'][1]:.4f}) "
            f"mitigated {e['mitigated_energy']:.4f} "
            f"+/- {e['sigma']:.4f} "
            f"exact {e['exact_energy']:.4f} "
            f"bar1 {'PASS' if e['bar1']['passed'] else 'FAIL'}"
            f"{marker}"
        )
    scoring = record["scoring"]
    print(
        f"  grid optimum {scoring['grid_optimum_exact_energy']:.4f} "
        f"at {scoring['grid_optimum_point']}; "
        f"recommended exact "
        f"{scoring['recommended_exact_energy']:.4f}; "
        f"bar2 {'PASS' if scoring['bar2']['passed'] else 'FAIL'} "
        f"(gap {scoring['bar2']['gap']:.4f} of "
        f"{scoring['bar2']['tolerance']})"
    )
    print(
        f"  total RU {scoring['total_ru_usage']:.2f} of "
        f"{scoring['ru_budget']} budget; "
        f"bar1 all passed: {scoring['bar1_all_passed']}"
    )
    gate = (
        scoring["bar1_all_passed"] and scoring["bar2"]["passed"]
        and scoring["within_ru_budget"]
    )
    print(f"  gate: {'PASSED' if gate else 'FAILED'} as measured")
    return 0


if __name__ == "__main__":
    sys.exit(main())
