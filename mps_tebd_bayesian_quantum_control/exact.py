"""Exact-diagonalization reference for small chains (N up to 10).

Builds the full transverse-field Ising Hamiltonian as a dense matrix,
evolves the GHZ state vector exactly, and reports final energy and
entanglement entropy. Used only to verify the MPS/TEBD core; the
production path never builds a dense Hamiltonian.
"""

import numpy as np

from .tebd import I2, X, Y, Z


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


def _site_operator(n, site, op):
    """Full-space matrix for a single-site operator."""
    mats = [I2] * n
    mats[site] = op
    return _kron_many(mats)


def apply_pauli_channel(rho, n, site, pauli_ops, p_total):
    """Apply a single-site Pauli channel to a density matrix.

    rho -> (1 - p_total) rho + sum_k (p_total / K) P_k rho P_k,
    where pauli_ops holds the K non-identity Paulis of the channel.
    Dephasing is K = 1 with P = Z; depolarizing is K = 3 with
    P in {X, Y, Z}. This is the exact superoperator whose stochastic
    unraveling noise.py implements.
    """
    out = (1.0 - p_total) * rho
    weight = p_total / len(pauli_ops)
    for op in pauli_ops:
        full = _site_operator(n, site, op)
        out = out + weight * (full @ rho @ full)
    return out


def reduced_density_matrix_from_rho(rho, n, cut):
    """Reduced density matrix of the first `cut` sites."""
    tensor = rho.reshape([2] * (2 * n))
    # Group the axes as (kept rows, traced rows, kept cols, traced
    # cols) so the reshape below lines up, then trace rows against
    # cols of the traced block pairwise.
    perm = (
        list(range(cut))
        + list(range(cut, n))
        + list(range(n, n + cut))
        + list(range(n + cut, 2 * n))
    )
    t = np.transpose(tensor, perm)
    d_keep = 2 ** cut
    d_rest = 2 ** (n - cut)
    t = t.reshape(d_keep, d_rest, d_keep, d_rest)
    return np.einsum("abcb->ac", t)


def rho_entropy(rho_reduced):
    """Von Neumann entropy of a reduced density matrix (nats)."""
    evals = np.linalg.eigvalsh(0.5 * (rho_reduced + rho_reduced.conj().T))
    evals = np.maximum(np.real(evals), 0.0)
    total = np.sum(evals)
    if total <= 0:
        return 0.0
    p = evals / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def run_exact_noisy(j_multiplier, j0=1.0, h_field=1.0, n=6, total_time=0.5,
                    dt=0.05, p_dephase=0.02, p_depolarize=0.01,
                    target_j_multiplier=1.0, target_h_field=None):
    """Exact density-matrix evolution with Pauli noise channels.

    The Liouvillian reference for noise.py: the GHZ density matrix
    is evolved by exact unitary steps exp(-i H dt), and after each
    step every site undergoes the dephasing channel (rate
    p_dephase) and the depolarizing channel (rate p_depolarize),
    applied as exact superoperators. The trajectory average in
    noise.py converges to this evolution; the only systematic
    differences are TEBD Trotter error and MPS truncation.

    Final energy is measured against the fixed target Hamiltonian,
    matching run_experiment's convention.
    """
    if target_h_field is None:
        target_h_field = h_field
    j_coupling = j_multiplier * j0
    h = full_hamiltonian(n, j_coupling, h_field)
    evals, evecs = np.linalg.eigh(h)
    psi0 = ghz_state_vector(n)
    rho = np.outer(psi0, psi0.conj())
    steps = int(round(total_time / dt))
    for _ in range(steps):
        u = (evecs * np.exp(-1j * evals * dt)) @ evecs.conj().T
        rho = u @ rho @ u.conj().T
        if p_dephase > 0.0:
            for site in range(n):
                rho = apply_pauli_channel(rho, n, site, [Z], p_dephase)
        if p_depolarize > 0.0:
            for site in range(n):
                rho = apply_pauli_channel(
                    rho, n, site, [X, Y, Z], p_depolarize
                )
    h_target = full_hamiltonian(n, target_j_multiplier * j0, target_h_field)
    energy = float(np.real(np.trace(rho @ h_target)))
    rho_red = reduced_density_matrix_from_rho(rho, n, n // 2)
    return {
        "j_multiplier": float(j_multiplier),
        "n": n,
        "p_dephase": p_dephase,
        "p_depolarize": p_depolarize,
        "final_energy": energy,
        "entanglement_entropy": rho_entropy(rho_red),
        "trace": float(np.real(np.trace(rho))),
    }
