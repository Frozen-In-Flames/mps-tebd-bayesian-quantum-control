"""Tests for the zero-noise extrapolation module (v2.1).

The extrapolation and mitigated-energy tests are pure NumPy
and run in the core suite. The folding and native-circuit
tests need the Qiskit extra and skip without it, following
the pattern of test_qiskit_backend.py.
"""

import importlib.util
import unittest

import numpy as np

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None and \
    importlib.util.find_spec("qiskit_aer") is not None


class TestExtrapolateZeroNoise(unittest.TestCase):
    def test_recovers_positive_value(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        scales = [1, 3, 5]
        values = [0.8 * np.exp(-0.5 * s) for s in scales]
        fit = extrapolate_zero_noise(scales, values)
        self.assertEqual(fit["method"], "exponential")
        self.assertAlmostEqual(fit["estimate"], 0.8, places=9)
        self.assertAlmostEqual(fit["decay_per_unit"], 0.5, places=9)

    def test_recovers_negative_value(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        scales = [1, 3, 5]
        values = [-1.2 * np.exp(-0.3 * s) for s in scales]
        fit = extrapolate_zero_noise(scales, values)
        self.assertEqual(fit["method"], "exponential")
        self.assertAlmostEqual(fit["estimate"], -1.2, places=9)

    def test_sign_change_falls_back(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        fit = extrapolate_zero_noise([1, 3, 5], [0.5, -0.2, 0.1])
        self.assertEqual(fit["method"], "fallback_scale1")
        self.assertEqual(fit["estimate"], 0.5)

    def test_growth_falls_back(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        fit = extrapolate_zero_noise([1, 3, 5], [0.2, 0.5, 0.9])
        self.assertEqual(fit["method"], "fallback_scale1")
        self.assertEqual(fit["estimate"], 0.2)

    def test_richardson_on_exponential_data(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        scales = [1, 3, 5]
        values = [0.8 * np.exp(-0.4 * s) for s in scales]
        fit = extrapolate_zero_noise(scales, values, mode="richardson")
        self.assertEqual(fit["method"], "richardson")
        # Richardson is not exact for exponential data; the
        # hand-computed estimate is 0.745, near but under 0.8.
        self.assertAlmostEqual(fit["estimate"], 0.8, delta=0.08)

    def test_quadratic_recovers_curved_decay(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            extrapolate_zero_noise,
        )

        # Decay that bends in log space, as measured on the
        # real pipeline: a straight-line fit underestimates
        # this intercept, the quadratic recovers it.
        scales = [1, 2, 3, 4, 5]
        values = [
            0.8 * np.exp(-0.3 * s - 0.05 * s * s) for s in scales
        ]
        fit = extrapolate_zero_noise(scales, values)
        self.assertEqual(fit["method"], "exponential_quadratic")
        self.assertAlmostEqual(fit["estimate"], 0.8, places=6)


class TestMitigatedEnergy(unittest.TestCase):
    def _counts(self, zz_mean, x_mean, total=100000):
        """Synthetic n=2 counts with the given term means."""
        a = int(round(total * (1 + zz_mean) / 4))
        b = int(round(total * (1 - zz_mean) / 4))
        counts_z = {"00": a, "11": a, "01": b, "10": b}
        p00 = (1 + x_mean) ** 2 / 4
        p01 = (1 - x_mean ** 2) / 4
        p11 = (1 - x_mean) ** 2 / 4
        counts_x = {
            "00": int(round(total * p00)),
            "01": int(round(total * p01)),
            "10": int(round(total * p01)),
            "11": int(round(total * p11)),
        }
        return counts_z, counts_x

    def test_recovers_energy_from_decayed_counts(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            mitigated_energy,
        )

        counts_by_scale = {}
        for s in (1, 3, 5):
            zz = 0.9 * np.exp(-0.4 * s)
            x = -0.5 * np.exp(-0.25 * s)
            counts_by_scale[s] = self._counts(zz, x)
        result = mitigated_energy(counts_by_scale, 2, 1.0, 1.0)
        # E = -J * 0.9 - h * (-0.5 + -0.5) = 0.1.
        self.assertAlmostEqual(result["energy"], 0.1, delta=2e-3)
        self.assertEqual(result["fallbacks"], 0)
        self.assertGreater(result["mean_decay_per_unit"], 0.0)
        # The raw scale-1 energy is visibly decayed toward zero.
        self.assertLess(abs(result["raw_energy_scale1"]), 0.85)

    def test_calibration_divides_out_readout_factor(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            mitigated_energy,
        )

        # Every term carries a scale-independent 0.9 multiplier
        # (the readout signature). Calibration measured it as
        # 0.9 per term, so dividing restores the true energy.
        counts_by_scale = {}
        for s in (1, 3, 5):
            zz = 0.9 * 0.9 * np.exp(-0.4 * s)
            x = 0.9 * -0.5 * np.exp(-0.25 * s)
            counts_by_scale[s] = self._counts(zz, x)
        calibration = {"zz": [0.9], "x": [0.9, 0.9]}
        result = mitigated_energy(
            counts_by_scale, 2, 1.0, 1.0, calibration=calibration
        )
        self.assertAlmostEqual(result["energy"], 0.1, delta=2e-3)
        self.assertTrue(result["calibration_applied"])

    def test_richardson_variant_of_mitigated_energy(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            mitigated_energy,
        )

        counts_by_scale = {}
        for s in (1, 3, 5):
            zz = 0.9 * np.exp(-0.4 * s)
            x = -0.5 * np.exp(-0.25 * s)
            counts_by_scale[s] = self._counts(zz, x)
        result = mitigated_energy(
            counts_by_scale, 2, 1.0, 1.0,
            fit="richardson", use_scales=(1, 3, 5),
        )
        # Hand-computed Richardson energy is 0.139 (see the
        # per-term weights 15/8, -5/4, 3/8); the exponential
        # truth is 0.1. The variant is approximate by design.
        self.assertAlmostEqual(result["energy"], 0.1, delta=0.06)
        self.assertEqual(result["fit"], "richardson")
        self.assertEqual(result["scales"], [1, 3, 5])


@unittest.skipUnless(HAS_QISKIT, "qiskit extra not installed")
class TestFolding(unittest.TestCase):
    def _circuit(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            build_measurement_circuits_native,
        )

        circ_z, _ = build_measurement_circuits_native(
            1.9, j0=1.0, h_field=1.0, n=3, total_time=0.2, dt=0.1
        )
        return circ_z

    def test_fold_scales_two_qubit_count(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            fold_two_qubit_gates,
        )

        circ = self._circuit()

        def two_qubit_count(c):
            return sum(
                1
                for inst in c.data
                if inst.operation.num_qubits == 2
                and inst.operation.name not in ("measure", "barrier")
            )

        base = two_qubit_count(circ)
        folded = fold_two_qubit_gates(circ, 3)
        self.assertEqual(two_qubit_count(folded), 3 * base)
        same = fold_two_qubit_gates(circ, 1)
        self.assertEqual(two_qubit_count(same), base)

    def test_fold_preserves_unitary(self):
        from qiskit.quantum_info import Operator

        from mps_tebd_bayesian_quantum_control.zne import (
            fold_two_qubit_gates,
        )

        circ = self._circuit()
        circ.remove_final_measurements()
        folded = fold_two_qubit_gates(circ, 3)
        self.assertTrue(
            Operator(folded).equiv(Operator(circ), atol=1e-9)
        )

    def test_partial_fold_averages_to_even_scale(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            fold_two_qubit_gates,
        )

        circ = self._circuit()

        def two_qubit_count(c):
            return sum(
                1
                for inst in c.data
                if inst.operation.num_qubits == 2
                and inst.operation.name not in ("measure", "barrier")
            )

        base = two_qubit_count(circ)
        folded = fold_two_qubit_gates(circ, 2)
        # Alternating multipliers 1 and 3 average to 2; with an
        # even gate count the total is exact, and with an odd
        # count it is within one gate of exact.
        self.assertLessEqual(abs(two_qubit_count(folded) - 2 * base), 2)

    def test_zero_scale_rejected(self):
        from mps_tebd_bayesian_quantum_control.zne import (
            fold_two_qubit_gates,
        )

        with self.assertRaises(ValueError):
            fold_two_qubit_gates(self._circuit(), 0)


@unittest.skipUnless(HAS_QISKIT, "qiskit extra not installed")
class TestNativeCircuits(unittest.TestCase):
    """The native Trotterization tracks the shipped circuit.

    The two circuits split non-commuting terms differently, so
    their exact energies differ at Trotter level; the measured
    differences when this test was written were 0.0011 at
    dt = 0.05 and 0.0034 at dt = 0.1 (N = 5, t = 1.0). The bar
    is 0.01, far under the 5 percent hardware convergence bar
    the native circuits exist for.
    """

    def _exact_energy(self, circ_fn, dt):
        import numpy as np
        from qiskit.quantum_info import Statevector

        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            target_hamiltonian_op,
        )

        circ = circ_fn(
            1.9, j0=1.0, h_field=1.0, n=5, total_time=1.0, dt=dt
        )
        sv = Statevector.from_instruction(circ)
        op = target_hamiltonian_op(5, 1.0, 1.0)
        return float(np.real(sv.expectation_value(op)))

    def test_native_tracks_unitary(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            build_evolution_circuit,
            build_evolution_circuit_native,
        )

        for dt in (0.05, 0.1):
            e_unitary = self._exact_energy(build_evolution_circuit, dt)
            e_native = self._exact_energy(
                build_evolution_circuit_native, dt
            )
            self.assertLess(abs(e_native - e_unitary), 0.01)

    def test_native_two_qubit_gates_are_nearest_neighbor(self):
        # The GHZ preparation is a CNOT chain, not a star, so
        # no two-qubit gate in the native circuit spans
        # non-adjacent qubits and no SWAP routing is needed
        # on a line coupling map. The star preparation this
        # replaced routed long-range CNOTs through SWAP
        # chains, which scrambled the folded gate structure
        # the extrapolation relies on.
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            build_evolution_circuit_native,
        )

        circ = build_evolution_circuit_native(
            1.9, j0=1.0, h_field=1.0, n=5, total_time=1.0, dt=0.1
        )
        for inst in circ.data:
            if inst.operation.num_qubits == 2:
                q0, q1 = (q._index for q in inst.qubits)
                self.assertEqual(abs(q0 - q1), 1)


if __name__ == "__main__":
    unittest.main()
