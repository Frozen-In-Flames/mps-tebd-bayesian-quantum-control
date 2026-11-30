"""Transverse-field Ising model: TEBD evolution and energy measurement.

Reference Hamiltonian (open chain, N sites):

    H = -J * sum_i Z_i Z_{i+1} - h * sum_i X_i

with J = j_multiplier * J0. The transverse field is split evenly
across the two bonds touching each interior site, and the two end
sites get a half-strength single-site X term so the sum is exact.

Time evolution uses second-order Trotter (Strang) splitting:
half-step on even bonds, full step on odd bonds, half-step on even
bonds, with the end-site X gates applied as half steps at each end
of the full step.
"""

import numpy as np

from .mps import MPS

I2 = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


def expm_hermitian(mat, t):
    """exp(-i t mat) for a Hermitian matrix, via eigendecomposition."""
    evals, evecs = np.linalg.eigh(mat)
    return (evecs * np.exp(-1j * t * evals)) @ evecs.conj().T


def bond_hamiltonian(j_coupling, h_field):
    """Two-site term: -J Z Z - (h/2) (X I + I X)."""
    return (
        -j_coupling * np.kron(Z, Z)
        - (h_field / 2.0) * (np.kron(X, I2) + np.kron(I2, X))
    )


def bond_gate(j_coupling, h_field, dt):
    """TEBD two-site gate exp(-i dt H_bond), returned as a 4x4 matrix."""
    return expm_hermitian(bond_hamiltonian(j_coupling, h_field), dt)


def single_site_x_gate(h_field, dt):
    """exp(-i dt (-h/2) X) for one end site."""
    return expm_hermitian(-(h_field / 2.0) * X, dt)


def _apply_bond_sweep(mps, gate, bonds):
    for i in bonds:
        mps.apply_two_site_gate(i, gate)


def evolve(mps, j_coupling, h_field, total_time, dt, canonicalize_every=10,
           step_callback=None):
    """Evolve an MPS in place under the TFIM for total_time.

    Returns the MPS. Canonicalizes by QR every canonicalize_every
    steps to keep the chain numerically orthogonal.

    step_callback: optional callable invoked as
    step_callback(mps, step_index) after each full Trotter step
    (0-based). The noise module uses it to apply stochastic jumps
    between steps. With the default None, behavior is exactly the
    v1 noiseless evolution.
    """
    n = mps.n
    steps = int(round(total_time / dt))
    if steps < 1:
        raise ValueError("total_time must be at least dt")
    even_bonds = list(range(0, n - 1, 2))
    odd_bonds = list(range(1, n - 1, 2))
    gate_even_half = bond_gate(j_coupling, h_field, dt / 2.0)
    gate_odd_full = bond_gate(j_coupling, h_field, dt)
    end_gate_half = single_site_x_gate(h_field, dt / 2.0)
    for step in range(steps):
        mps.apply_single_site_gate(0, end_gate_half)
        mps.apply_single_site_gate(n - 1, end_gate_half)
        _apply_bond_sweep(mps, gate_even_half, even_bonds)
        _apply_bond_sweep(mps, gate_odd_full, odd_bonds)
        _apply_bond_sweep(mps, gate_even_half, even_bonds)
        mps.apply_single_site_gate(0, end_gate_half)
        mps.apply_single_site_gate(n - 1, end_gate_half)
        if canonicalize_every and (step + 1) % canonicalize_every == 0:
            mps.left_canonicalize()
        if step_callback is not None:
            step_callback(mps, step)
    return mps


def total_energy(mps, j_coupling, h_field):
    """Energy <H> of an MPS, using cached left/right environments.

    Sums the two-site bond terms plus the half-strength X terms on
    the two end sites. The environment build is O(N) and each term
    is a local contraction, so the whole evaluation is O(N).
    """
    left_envs = mps.left_environments()
    right_envs = mps.right_environments()
    energy = 0.0
    for i in range(mps.n - 1):
        term = bond_hamiltonian(j_coupling, h_field)
        energy += mps.expect_two_site(i, term, left_envs, right_envs).real
    end_op = -(h_field / 2.0) * X
    energy += mps.expect_single_site(0, end_op, left_envs, right_envs).real
    energy += mps.expect_single_site(
        mps.n - 1, end_op, left_envs, right_envs
    ).real
    return float(energy)


def run_experiment(j_multiplier, j0=1.0, h_field=1.0, n=20, chi_max=32,
                   total_time=1.0, dt=0.05, target_j_multiplier=1.0,
                   target_h_field=None):
    """One TEBD experiment: evolve a GHZ state and report diagnostics.

    The state evolves under H(J = j_multiplier * J0) and the reported
    final energy is measured against the FIXED target Hamiltonian
    H(J = target_j_multiplier * J0). The target must be fixed: the
    energy of a state evolved under its own Hamiltonian is conserved,
    so measuring against the evolution Hamiltonian would make the
    objective exactly linear in the multiplier and the optimization
    degenerate. Measuring against the fixed target is the standard
    quantum-control setup and gives a genuinely varying landscape.

    target_h_field: the transverse field of the FIXED target
    Hamiltonian the final energy is measured against. The default
    None means the evolution h_field, which is the v1 behavior.
    The multi-parameter optimizer passes an explicit fixed value:
    if the measurement h followed a tuned h, then along the line
    j_multiplier == target_j_multiplier the measured energy would
    be the conserved energy of the evolution Hamiltonian (exactly
    -(n-1) * j0 for a GHZ start, at any h), a flat degenerate
    ridge instead of a landscape.

    Returns a dict with the J multiplier, final energy, entanglement
    entropy across the central bipartition, final MPS norm, and the
    run parameters.
    """
    j_coupling = j_multiplier * j0
    target_j = target_j_multiplier * j0
    if target_h_field is None:
        target_h_field = h_field
    mps = MPS.ghz(n, chi_max)
    evolve(mps, j_coupling, h_field, total_time, dt)
    energy = total_energy(mps, target_j, target_h_field)
    entropy = mps.entanglement_entropy()
    return {
        "j_multiplier": float(j_multiplier),
        "j_coupling": float(j_coupling),
        "target_j_multiplier": float(target_j_multiplier),
        "target_h_field": float(target_h_field),
        "h_field": float(h_field),
        "n": n,
        "chi_max": chi_max,
        "total_time": total_time,
        "dt": dt,
        "final_energy": energy,
        "entanglement_entropy": entropy,
        "norm": mps.norm(),
    }
