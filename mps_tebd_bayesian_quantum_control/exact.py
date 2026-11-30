"""Exact-diagonalization reference for small chains (N up to 10).

Builds the full transverse-field Ising Hamiltonian as a dense matrix,
evolves the GHZ state vector exactly, and reports final energy and
entanglement entropy. Used only to verify the MPS/TEBD core; the
production path never builds a dense Hamiltonian.
"""

import numpy as np

from .tebd import I2, X, Z


def _kron_many(mats):
    out = np.array([[1.0]], dtype=complex)
    for m in mats:
        out = np.kron(out, m)
    return out


def full_hamiltonian(n, j_coupling, h_field):
    """Dense TFIM Hamiltonian for an open chain of n spins."""
    dim = 2 ** n
    h = np.zeros((dim, dim), dtype=complex)
    for i in range(n - 1):
        mats = [I2] * n
        mats[i] = Z
        mats[i + 1] = Z
        h += -j_coupling * _kron_many(mats)
    for i in range(n):
        mats = [I2] * n
        mats[i] = X
        h += -h_field * _kron_many(mats)
    return h


def ghz_state_vector(n):
    """GHZ state vector (|00..0> + |11..1>) / sqrt(2)."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2.0)
    psi[-1] = 1.0 / np.sqrt(2.0)
    return psi


def evolve_exact(psi0, hamiltonian, total_time):
    """Exact time evolution psi(t) = exp(-i H t) psi0."""
    evals, evecs = np.linalg.eigh(hamiltonian)
    coeffs = evecs.conj().T @ psi0
    return evecs @ (np.exp(-1j * evals * total_time) * coeffs)


def exact_entropy(psi, cut):
    """Entanglement entropy across the cut, from the state vector."""
    n = int(round(np.log2(psi.size)))
    mat = psi.reshape(2 ** cut, 2 ** (n - cut))
    s = np.linalg.svd(mat, compute_uv=False)
    p = s ** 2
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def run_exact(j_multiplier, j0=1.0, h_field=1.0, n=8, total_time=1.0,
              target_j_multiplier=1.0):
    """Exact final energy and entropy for a GHZ state evolved under TFIM.

    Evolves under H(J = j_multiplier * J0) and measures the energy
    against the fixed target Hamiltonian H(J = target_j_multiplier *
    J0), matching run_experiment in tebd.py.
    """
    j_coupling = j_multiplier * j0
    h = full_hamiltonian(n, j_coupling, h_field)
    psi = evolve_exact(ghz_state_vector(n), h, total_time)
    h_target = full_hamiltonian(n, target_j_multiplier * j0, h_field)
    energy = float(np.real(psi.conj() @ (h_target @ psi)))
    return {
        "j_multiplier": float(j_multiplier),
        "n": n,
        "final_energy": energy,
        "entanglement_entropy": exact_entropy(psi, n // 2),
        "norm": float(np.linalg.norm(psi)),
    }
