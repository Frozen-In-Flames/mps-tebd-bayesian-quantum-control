"""Optional Qiskit backend: Aer verification and a hardware path (v2).

The core package is NumPy-only. Everything in this module needs
the optional extras:

    pip install "mps-tebd-bayesian-quantum-control[qiskit]"   # Aer
    pip install "mps-tebd-bayesian-quantum-control[ibm]"      # hardware

Qiskit is imported lazily; importing this module without the
extras raises a clear error naming the extra to install.

What the backend does:

- Builds the same evolution as tebd.evolve as a circuit: GHZ
  preparation, then per Trotter step the end-site half gates,
  even bonds at half step, odd bonds at full step, even bonds at
  half step, end-site half gates. Each two-site gate is the exact
  4x4 bond unitary from tebd.bond_gate applied as a UnitaryGate,
  and each end gate is tebd.single_site_x_gate, so the circuit
  applies the same unitaries in the same order as the TEBD. MPS
  site i is mapped to Qiskit qubit n-1-i, so the Kronecker
  ordering matches exact.py (site 0 most significant).
- Runs the circuit on the local Aer simulator (statevector) and
  reports the final energy against the fixed target Hamiltonian,
  built as a SparsePauliOp under the same qubit mapping.
- Provides the IBM Quantum hardware path in code: two
  measurement circuits (Z basis for the ZZ terms, X basis for
  the X terms) and a counts-based energy estimator, backend
  selection by config with least-busy selection, and the token
  read from the IBM_QUANTUM_TOKEN environment variable. The
  token is never stored in the repo, a config file, or a log.

No hardware job has been submitted from this build. The hardware
path is submission-ready: it runs when an IBM Quantum token is
provided. See configs/hardware_job.json and
scripts/run_hardware_job.py.
"""

import os

import numpy as np

from .tebd import bond_gate, single_site_x_gate

TOKEN_ENV_VAR = "IBM_QUANTUM_TOKEN"


def _require(module_name, extra):
    try:
        return __import__(module_name)
    except ImportError as exc:
        raise ImportError(
            f"this backend needs the optional '{extra}' extra: "
            f"pip install 'mps-tebd-bayesian-quantum-control[{extra}]'"
        ) from exc


def _qubit(site, n):
    """Qiskit qubit index for an MPS site (site 0 most significant)."""
    return n - 1 - site


def build_evolution_circuit(j_multiplier, j0=1.0, h_field=1.0, n=8,
                            total_time=1.0, dt=0.05):
    """GHZ preparation plus Trotterized TFIM evolution, as in tebd.evolve.

    Returns a QuantumCircuit without measurements or statevector
    saves; callers add what they need.
    """
    qiskit = _require("qiskit", "qiskit")
    from qiskit.circuit.library import UnitaryGate

    j_coupling = j_multiplier * j0
    circ = qiskit.QuantumCircuit(n)
    # GHZ preparation: Hadamard on site 0's qubit, CNOT chain.
    first = _qubit(0, n)
    circ.h(first)
    for site in range(1, n):
        circ.cx(first, _qubit(site, n))
    steps = int(round(total_time / dt))
    if steps < 1:
        raise ValueError("total_time must be at least dt")
    even_bonds = list(range(0, n - 1, 2))
    odd_bonds = list(range(1, n - 1, 2))
    gate_even_half = UnitaryGate(bond_gate(j_coupling, h_field, dt / 2.0))
    gate_odd_full = UnitaryGate(bond_gate(j_coupling, h_field, dt))
    end_gate = UnitaryGate(single_site_x_gate(h_field, dt / 2.0))

    def bond(circuit, site, gate):
        circuit.append(gate, [_qubit(site, n), _qubit(site + 1, n)])

    for _ in range(steps):
        circ.append(end_gate, [_qubit(0, n)])
        circ.append(end_gate, [_qubit(n - 1, n)])
        for i in even_bonds:
            bond(circ, i, gate_even_half)
        for i in odd_bonds:
            bond(circ, i, gate_odd_full)
        for i in even_bonds:
            bond(circ, i, gate_even_half)
        circ.append(end_gate, [_qubit(0, n)])
        circ.append(end_gate, [_qubit(n - 1, n)])
    return circ


def target_hamiltonian_op(n, j_coupling, h_field):
    """The fixed target Hamiltonian as a SparsePauliOp.

    Label convention: a SparsePauliOp label's rightmost character
    is qubit 0. With site i on qubit n-1-i, site i's character sits
    at label position i from the left.
    """
    _require("qiskit", "qiskit")
    from qiskit.quantum_info import SparsePauliOp

    terms = []
    for site in range(n - 1):
        label = ["I"] * n
        label[site] = "Z"
        label[site + 1] = "Z"
        terms.append(("".join(label), -j_coupling))
    for site in range(n):
        label = ["I"] * n
        label[site] = "X"
        terms.append(("".join(label), -h_field))
    return SparsePauliOp.from_list(terms)


def run_aer_experiment(j_multiplier, j0=1.0, h_field=1.0, n=8,
                       total_time=1.0, dt=0.05, target_j_multiplier=1.0,
                       target_h_field=None):
    """Aer statevector run of the evolution circuit.

    Final energy is the expectation of the fixed target
    Hamiltonian, matching run_experiment's convention. Also
    reports the entanglement entropy across the central
    bipartition of sites (the same cut as the MPS diagnostic).
    """
    qiskit = _require("qiskit", "qiskit")
    _require("qiskit_aer", "qiskit")
    from qiskit import transpile
    from qiskit.quantum_info import Statevector, entropy, partial_trace
    from qiskit_aer import AerSimulator

    if target_h_field is None:
        target_h_field = h_field
    circ = build_evolution_circuit(
        j_multiplier, j0=j0, h_field=h_field, n=n,
        total_time=total_time, dt=dt,
    )
    circ = circ.copy()
    circ.save_statevector()
    backend = AerSimulator(method="statevector")
    result = backend.run(transpile(circ, backend)).result()
    sv = Statevector(result.get_statevector(circ))
    op = target_hamiltonian_op(
        n, target_j_multiplier * j0, target_h_field
    )
    energy = float(np.real(sv.expectation_value(op)))
    # Central bipartition of sites {0..cut-1} vs the rest: trace
    # out the qubits of sites cut..n-1.
    cut = n // 2
    trace_out = [_qubit(site, n) for site in range(cut, n)]
    rho_red = partial_trace(sv, trace_out)
    ent = float(entropy(rho_red, base=np.e))
    return {
        "j_multiplier": float(j_multiplier),
        "h_field": float(h_field),
        "n": n,
        "backend": "aer_statevector",
        "final_energy": energy,
        "entanglement_entropy": ent,
        "norm": float(np.linalg.norm(sv.data)),
    }


def build_measurement_circuits(j_multiplier, j0=1.0, h_field=1.0, n=5,
                               total_time=1.0, dt=0.05):
    """The two hardware measurement circuits (Z basis and X basis).

    Both start from the evolution circuit. The Z-basis circuit
    measures every qubit in the computational basis (ZZ terms);
    the X-basis circuit applies a Hadamard to every qubit first
    (X terms). Counts bitstrings read with site i's outcome at
    string position i from the left, under the site-to-qubit
    mapping used everywhere in this module.
    """
    qiskit = _require("qiskit", "qiskit")
    base = build_evolution_circuit(
        j_multiplier, j0=j0, h_field=h_field, n=n,
        total_time=total_time, dt=dt,
    )
    circ_z = base.copy()
    circ_z.measure_all()
    circ_x = base.copy()
    circ_x.h(range(n))
    circ_x.measure_all()
    return circ_z, circ_x


def estimate_energy_from_counts(counts_z, counts_x, n, j_coupling,
                                h_field):
    """Target-Hamiltonian energy from Z-basis and X-basis counts.

    E = -J sum_bonds <Z_i Z_{i+1}> - h sum_sites <X_i>, with each
    outcome bit contributing an eigenvalue of (-1)^bit.
    """
    def mean_eigenvalue_products(counts, groups):
        total = sum(counts.values())
        acc = 0.0
        for bitstring, count in counts.items():
            bits = [int(ch) for ch in bitstring.strip()]
            if len(bits) != n:
                raise ValueError("counts bitstring length does not match n")
            for group in groups:
                prod = 1.0
                for site in group:
                    prod *= -1.0 if bits[site] else 1.0
                acc += count * prod
        return acc / total

    bonds = [(i, i + 1) for i in range(n - 1)]
    zz = mean_eigenvalue_products(counts_z, bonds)
    x_sum = mean_eigenvalue_products(counts_x, [(i,) for i in range(n)])
    return float(-j_coupling * zz - h_field * x_sum)


def counts_from_pub_result(pub_result):
    """Counts from one SamplerV2 pub result, whatever the register name.

    The result's data bin carries one BitArray field per classical
    register, named after the register. measure_all() names it
    "meas" under current Qiskit. The first hardware run
    (Nov 30, 2026) exposed a runner that assumed the name "c" and
    crashed after the job had completed. Look the field up by
    capability instead of by name so the runner survives register
    naming.
    """
    data = pub_result.data
    for field in dir(data):
        if field.startswith("_"):
            continue
        value = getattr(data, field)
        if hasattr(value, "get_counts"):
            return value.get_counts()
    raise ValueError("no counts field found in pub result data")


def submit_hardware_job(config, token=None):
    """Submit the measurement circuits to IBM Quantum hardware.

    config keys: n, j_multiplier, j0, h_field, total_time, dt,
    target_j_multiplier, target_h_field, shots, and backend
    ("least_busy" or a backend name). The token comes from the
    IBM_QUANTUM_TOKEN environment variable unless passed in; it
    is never stored or logged. Returns the job id.

    This function is the submission path only; the v2.0.0 build
    does not call it. It runs when a token is provided.
    """
    _require("qiskit", "qiskit")
    _require("qiskit_ibm_runtime", "ibm")
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    if token is None:
        token = os.environ.get(TOKEN_ENV_VAR)
    if not token:
        raise RuntimeError(
            f"no IBM Quantum token: set the {TOKEN_ENV_VAR} "
            "environment variable (the token is never stored in "
            "the repo or a config file)"
        )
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
    circ_z, circ_x = build_measurement_circuits(
        config["j_multiplier"], j0=config.get("j0", 1.0),
        h_field=config.get("h_field", 1.0), n=n,
        total_time=config["total_time"], dt=config["dt"],
    )
    shots = int(config.get("shots", 1024))
    sampler = SamplerV2(mode=backend)
    job = sampler.run([
        (transpile(circ_z, backend), None, shots),
        (transpile(circ_x, backend), None, shots),
    ])
    return job.job_id()
