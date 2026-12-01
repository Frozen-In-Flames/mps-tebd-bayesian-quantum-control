"""Zero-noise extrapolation for the hardware measurement path.

The v2.0.1 hardware run measured about 13 percent of the ideal
correlation signal: at roughly 0.8 percent effective error per
two-qubit gate, a 265-gate circuit's expectations decay toward
zero multiplicatively. Zero-noise extrapolation (ZNE) turns
that decay into the measurement: run the same circuit at
several amplified noise levels, fit the decay of each measured
expectation, and extrapolate back to zero noise.

Noise is amplified by local gate folding: each two-qubit gate
G is replaced by G (G-inverse G)^k, which is the same unitary
with 2k+1 times the two-qubit gate count, so the noise scale
factor is an odd integer 1, 3, 5, ... The decay model is
exponential in the scale factor, v(scale) = v0 exp(-k scale),
which is the right shape when a stochastic per-gate error
process dominates (Pauli twirling on the hardware path exists
to make that assumption honest). Zero noise is scale 0, so
the extrapolated value is the fit's intercept at scale 0, not
at scale 1: the scale-1 value is already decayed. Each Pauli
expectation (every ZZ bond, every X site) is extrapolated
separately, then combined through the same energy formula as
the raw estimator.

One error source does not scale with folding: readout error
multiplies every expectation by a scale-independent factor,
which no extrapolation can separate from the signal. The
pipeline therefore divides each term by a calibration factor
measured on a shallow circuit whose exact expectations are
known (GHZ preparation for the ZZ bonds, the all-plus state
for the X sites) before extrapolating. The calibration
circuits double as the campaign's witness circuits.

Extrapolation is guarded: if a term's values cross zero,
vanish, or the fitted decay is negative, that term falls back
to its scale-1 value and the fallback is reported, never
hidden. A campaign-level audit also exists: if folding did
not actually amplify noise (for example because a transpiler
cancelled the folded pairs), the fitted decay constants come
out near zero across terms and the mitigated number is
invalid on its face; the hardware record reports the decay
constants so that check is always visible.
"""

import numpy as np

from .qiskit_backend import expectation_terms_from_counts

SCALE_FACTORS = (1, 2, 3, 4, 5)


def fold_two_qubit_gates(circuit, scale_factor):
    """Return the circuit with each two-qubit gate locally folded.

    scale_factor is a positive integer giving the average
    two-qubit gate count multiplier. For odd scale factors
    every two-qubit gate G is replaced by G (G-inverse
    G)^((scale_factor - 1) / 2), the identical unitary with
    scale_factor times as many two-qubit gates. For even
    scale factors the gates alternate between multipliers
    scale_factor - 1 and scale_factor + 1 (partial folding),
    so the average multiplier is the requested scale.
    Measurements, barriers, and single-qubit gates pass
    through unchanged. Barriers are inserted between fold
    repetitions so downstream transpilation is less likely to
    cancel the folded pairs.
    """
    if scale_factor < 1:
        raise ValueError("scale_factor must be a positive integer")
    try:
        import qiskit  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "folding needs the optional 'qiskit' extra: "
            "pip install 'mps-tebd-bayesian-quantum-control[qiskit]'"
        ) from exc

    folded = circuit.copy_empty_like()
    gate_index = 0
    for instruction in circuit.data:
        op = instruction.operation
        if op.num_qubits == 2 and op.name not in ("measure", "barrier"):
            if scale_factor % 2 == 1:
                repeats = (scale_factor - 1) // 2
            else:
                repeats = (scale_factor // 2) - 1 + (gate_index % 2)
            gate_index += 1
            folded.append(op, instruction.qubits, instruction.clbits)
            for _ in range(repeats):
                folded.barrier(instruction.qubits)
                folded.append(
                    op.inverse(), instruction.qubits, instruction.clbits
                )
                folded.append(op, instruction.qubits, instruction.clbits)
        else:
            folded.append(op, instruction.qubits, instruction.clbits)
    return folded


def extrapolate_zero_noise(scales, values, mode="auto"):
    """Extrapolate one expectation to zero noise.

    Modes: "exponential" fits log|v| linearly against the
    scale factor; "exponential_quadratic" allows the log-decay
    to bend (used by "auto" when four or more points exist);
    "richardson" fits a quadratic in the values themselves
    against the scale factor and evaluates it at 0. All modes
    return the intercept at scale 0. Returns a dict with the
    estimate, the fitted decay per unit scale, and the method
    actually used: a fit name, or "fallback_scale1" when the
    values cannot support the model (a zero, a sign change,
    or a negative fitted decay), in which case the estimate
    is the scale-1 value.
    """
    scales = [float(s) for s in scales]
    values = [float(v) for v in values]
    if len(scales) != len(values) or len(scales) < 2:
        raise ValueError("need at least two (scale, value) points")
    fallback = {
        "estimate": values[0],
        "decay_per_unit": 0.0,
        "method": "fallback_scale1",
    }
    if any(v == 0.0 for v in values):
        return fallback
    signs = {1.0 if v > 0 else -1.0 for v in values}
    if len(signs) != 1:
        return fallback
    sign = signs.pop()
    x = np.array(scales)
    values_arr = np.array(values)
    if mode == "richardson":
        deg = min(2, len(scales) - 1)
        coeffs = np.polyfit(x, values_arr, deg)
        estimate = float(np.polyval(coeffs, 0.0))
        if abs(estimate) > 2.0 * float(np.max(np.abs(values_arr))):
            return fallback
        return {
            "estimate": estimate,
            "decay_per_unit": 0.0,
            "method": "richardson",
        }
    y = np.log(np.abs(values_arr))
    slope, intercept = np.polyfit(x, y, 1)
    if slope >= 0.0:
        return fallback
    linear = {
        "estimate": float(sign * np.exp(intercept)),
        "decay_per_unit": float(-slope),
        "method": "exponential",
    }
    if mode == "exponential" or len(scales) < 4:
        return linear
    # With four or more scale points, allow the log-decay to
    # bend: measured decay curves bend slightly as the
    # operator's support spreads through the circuit, and a
    # straight line then underestimates the intercept. The
    # quadratic is trusted only inside guards; outside them
    # the linear fit stands.
    quad, lin, q_intercept = np.polyfit(x, y, 2)
    q_estimate = float(sign * np.exp(q_intercept))
    if quad > 0.05 or abs(q_estimate) > 2.0 * abs(linear["estimate"]):
        return linear
    return {
        "estimate": q_estimate,
        "decay_per_unit": float(-(lin + 2.0 * quad)),
        "method": "exponential_quadratic",
    }


def mitigated_energy(counts_by_scale, n, j_coupling, h_field,
                     calibration=None, fit="auto", use_scales=None):
    """ZNE-mitigated target-Hamiltonian energy from scaled counts.

    counts_by_scale maps each noise scale factor to its
    (counts_z, counts_x) pair, measured with the native
    measurement circuits folded to that scale. Each ZZ bond
    and X site expectation is extrapolated separately, then
    combined as E = -J sum <ZZ> - h sum <X>. The record also
    carries the raw scale-1 energy, the per-term fits, and the
    mean fitted decay, so a campaign where folding failed to
    amplify noise (decay near zero everywhere) is visible in
    the record itself.

    calibration, when given, maps "zz" and "x" to per-term
    factors measured on the shallow calibration circuits
    (exact expectation 1 per term); each term's values at
    every scale are divided by its factor before fitting,
    which removes the scale-independent readout multiplier
    that extrapolation cannot reach.

    fit selects the extrapolation mode passed to
    extrapolate_zero_noise ("auto", "exponential",
    "exponential_quadratic", "richardson"); use_scales, when
    given, restricts the fit to those scale factors.
    """
    scales = sorted(counts_by_scale)
    if use_scales is not None:
        scales = [s for s in scales if s in use_scales]
    terms_by_scale = {
        s: expectation_terms_from_counts(*counts_by_scale[s], n)
        for s in scales
    }
    if calibration is not None:
        for s in scales:
            for kind in ("zz", "x"):
                terms_by_scale[s][kind] = [
                    v / calibration[kind][idx]
                    for idx, v in enumerate(terms_by_scale[s][kind])
                ]
    fits = {"zz": [], "x": []}
    totals = {"zz": 0.0, "x": 0.0}
    for kind in ("zz", "x"):
        count = len(terms_by_scale[scales[0]][kind])
        for idx in range(count):
            fit_result = extrapolate_zero_noise(
                scales,
                [terms_by_scale[s][kind][idx] for s in scales],
                mode=fit,
            )
            fits[kind].append(fit_result)
            totals[kind] += fit_result["estimate"]
    energy = float(-j_coupling * totals["zz"] - h_field * totals["x"])
    raw_terms = expectation_terms_from_counts(
        *counts_by_scale[min(counts_by_scale)], n
    )
    raw_energy = float(
        -j_coupling * sum(raw_terms["zz"]) - h_field * sum(raw_terms["x"])
    )
    decays = [
        f["decay_per_unit"]
        for kind in ("zz", "x")
        for f in fits[kind]
        if f["method"] != "fallback_scale1" and f["decay_per_unit"] > 0
    ]
    return {
        "energy": energy,
        "raw_energy_scale1": raw_energy,
        "calibration_applied": calibration is not None,
        "fit": fit,
        "scales": scales,
        "fits": fits,
        "mean_decay_per_unit": float(np.mean(decays)) if decays else 0.0,
        "fallbacks": sum(
            1
            for kind in ("zz", "x")
            for f in fits[kind]
            if f["method"] == "fallback_scale1"
        ),
    }
