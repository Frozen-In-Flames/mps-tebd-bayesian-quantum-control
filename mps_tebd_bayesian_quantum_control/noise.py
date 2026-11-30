"""Open-system noise: quantum trajectories on the MPS (v2).

The v1 simulator is noiseless. This module adds Markovian Pauli
noise by stochastic unraveling (quantum trajectories): after each
full Trotter step of the noiseless TEBD evolution, every site
independently undergoes

- dephasing: a Z jump with probability p_dephase per site per step
  (Kraus operators sqrt(1-p) I and sqrt(p) Z);
- depolarizing: a uniformly random Pauli from {X, Y, Z} with total
  probability p_depolarize per site per step (Kraus operators
  sqrt(1-p) I and sqrt(p/3) P for each Pauli P).

Averaging pure-state trajectories over the jump draws reproduces
the exact channel evolution: the density-matrix (Liouvillian)
reference in exact.run_exact_noisy applies the same two channels
as superoperators. Both channels are Pauli channels, so they
commute and their composition order does not matter.

Reported observables are trajectory averages with standard errors.
The entropy diagnostic averaged here is the entropy of the
trajectory-averaged reduced density matrix: per-trajectory
entanglement entropies average to a different number, because
entropy is nonlinear, and the averaged-state entropy is the one
the density-matrix reference defines.
"""

import numpy as np

from .exact import rho_entropy
from .mps import MPS
from .tebd import X, Y, Z, evolve, total_energy

PAULIS = (X, Y, Z)


def make_jump_callback(rng, n, p_dephase, p_depolarize):
    """Build a step_callback that applies stochastic Pauli jumps.

    Draws are per site per step: dephasing first, then depolarizing
    (the channels commute, so the order is a convention, and the
    exact reference composes them in the same order).
    """
    def callback(mps, step_index):
        for site in range(n):
            if p_dephase > 0.0 and rng.random() < p_dephase:
                mps.apply_single_site_gate(site, Z)
            if p_depolarize > 0.0 and rng.random() < p_depolarize:
                mps.apply_single_site_gate(site, PAULIS[rng.integers(0, 3)])
    return callback


def mps_to_statevector(mps):
    """Full state vector of an MPS by contraction (small N only).

    Index ordering matches exact.py: site 0 is the most
    significant bit. Guarded to N <= 12; used for the averaged
    reduced density matrix in verification, never in production
    runs.
    """
    if mps.n > 12:
        raise ValueError("state vector contraction is only for N <= 12")
    vec = mps.tensors[0].reshape(2, mps.tensors[0].shape[2])
    for t in mps.tensors[1:]:
        vec = np.tensordot(vec, t, axes=([vec.ndim - 1], [0]))
    return vec.reshape(-1)


def reduced_density_matrix_from_statevector(psi, n, cut):
    """Reduced density matrix of the first `cut` sites."""
    mat = psi.reshape(2 ** cut, 2 ** (n - cut))
    return mat @ mat.conj().T


def run_trajectory(j_multiplier, rng, j0=1.0, h_field=1.0, n=12,
                   chi_max=24, total_time=1.0, dt=0.05,
                   p_dephase=0.01, p_depolarize=0.005,
                   target_j_multiplier=1.0, target_h_field=None,
                   collect_state=False):
    """One noisy trajectory: GHZ start, TEBD steps, jumps between steps.

    Returns final energy (against the fixed target Hamiltonian),
    the per-trajectory entanglement entropy, and optionally the
    final state vector (small N, for averaged-state diagnostics).
    """
    if target_h_field is None:
        target_h_field = h_field
    j_coupling = j_multiplier * j0
    target_j = target_j_multiplier * j0
    mps = MPS.ghz(n, chi_max)
    callback = make_jump_callback(rng, n, p_dephase, p_depolarize)
    evolve(mps, j_coupling, h_field, total_time, dt,
           step_callback=callback)
    result = {
        "final_energy": total_energy(mps, target_j, target_h_field),
        "entanglement_entropy": mps.entanglement_entropy(),
        "norm": mps.norm(),
    }
    if collect_state:
        result["statevector"] = mps_to_statevector(mps)
    return result


def run_noisy_experiment(j_multiplier, j0=1.0, h_field=1.0, n=12,
                         chi_max=24, total_time=1.0, dt=0.05,
                         p_dephase=0.01, p_depolarize=0.005,
                         n_trajectories=12, seed=0,
                         target_j_multiplier=1.0, target_h_field=None,
                         averaged_state_entropy=False):
    """Trajectory-averaged noisy experiment at one parameter point.

    The seed fixes every jump draw, so the result is a
    deterministic function of the parameters: the optimizer, the
    baseline, and the controls all evaluate the same function.

    Returns trajectory-mean final energy with its standard error,
    the mean per-trajectory entanglement entropy, and (when
    averaged_state_entropy is set, small N only) the entropy of
    the trajectory-averaged reduced density matrix.
    """
    energies = []
    entropies = []
    rho_red_sum = None
    for t in range(n_trajectories):
        rng = np.random.default_rng((seed, t))
        traj = run_trajectory(
            j_multiplier, rng, j0=j0, h_field=h_field, n=n,
            chi_max=chi_max, total_time=total_time, dt=dt,
            p_dephase=p_dephase, p_depolarize=p_depolarize,
            target_j_multiplier=target_j_multiplier,
            target_h_field=target_h_field,
            collect_state=averaged_state_entropy,
        )
        energies.append(traj["final_energy"])
        entropies.append(traj["entanglement_entropy"])
        if averaged_state_entropy:
            rho_red = reduced_density_matrix_from_statevector(
                traj["statevector"], n, n // 2
            )
            rho_red_sum = rho_red if rho_red_sum is None else rho_red_sum + rho_red
    energies = np.array(energies)
    mean_energy = float(np.mean(energies))
    sem = float(np.std(energies, ddof=1) / np.sqrt(len(energies))) \
        if len(energies) > 1 else 0.0
    result = {
        "j_multiplier": float(j_multiplier),
        "h_field": float(h_field),
        "n": n,
        "p_dephase": p_dephase,
        "p_depolarize": p_depolarize,
        "n_trajectories": n_trajectories,
        "final_energy": mean_energy,
        "final_energy_sem": sem,
        "final_energy_std": float(np.std(energies, ddof=1))
        if len(energies) > 1 else 0.0,
        "entanglement_entropy_mean": float(np.mean(entropies)),
    }
    if averaged_state_entropy:
        result["entanglement_entropy"] = rho_entropy(
            rho_red_sum / n_trajectories
        )
    return result


def noisy_objective(config, seed):
    """Build the deterministic noisy objective for the optimizer.

    config keys mirror configs/noisy.json. The trajectory seed for
    an evaluation is derived from the parameter value, so repeated
    evaluation of the same point gives the same number.
    """
    def objective(j_multiplier):
        point_seed = seed + int(round(float(j_multiplier) * 10000))
        return run_noisy_experiment(
            float(j_multiplier),
            j0=config["j0"],
            h_field=config["h_field"],
            n=config["n"],
            chi_max=config["chi_max"],
            total_time=config["total_time"],
            dt=config["dt"],
            p_dephase=config["p_dephase"],
            p_depolarize=config["p_depolarize"],
            n_trajectories=config["n_trajectories"],
            seed=point_seed,
            target_j_multiplier=config["target_j_multiplier"],
        )["final_energy"]

    return objective
