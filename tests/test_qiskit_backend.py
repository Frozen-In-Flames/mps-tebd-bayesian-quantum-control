"""Tests for the optional Qiskit backend (v2).

Skipped entirely when the qiskit extra is not installed; the core
package and its suite do not depend on Qiskit. The Aer agreement
bars are the ones stated in the v2 name sheet before the run:
|Aer - TEBD| <= 0.005 and |Aer - exact| <= 0.01 at each point.
"""

import importlib.util
import os
import unittest

import numpy as np

HAS_QISKIT = importlib.util.find_spec("qiskit") is not None and \
    importlib.util.find_spec("qiskit_aer") is not None


@unittest.skipUnless(HAS_QISKIT, "qiskit extra not installed")
class TestQiskitBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            run_aer_experiment,
        )
        from mps_tebd_bayesian_quantum_control.tebd import run_experiment

        cls.records = []
        for point in [(1.9, 1.0), (1.3, 0.7)]:
            aer = run_aer_experiment(
                point[0], h_field=point[1], n=8, total_time=1.0, dt=0.05
            )
            tebd = run_experiment(
                point[0], h_field=point[1], n=8, chi_max=32,
                total_time=1.0, dt=0.05,
            )
            cls.records.append((point, aer, tebd))

    def test_aer_agrees_with_tebd_within_bar(self):
        for point, aer, tebd in self.records:
            self.assertLessEqual(
                abs(aer["final_energy"] - tebd["final_energy"]), 0.005,
                f"point {point}: Aer {aer['final_energy']} vs TEBD "
                f"{tebd['final_energy']}",
            )

    def test_aer_agrees_with_exact_within_bar(self):
        from mps_tebd_bayesian_quantum_control.exact import run_exact

        for point, aer, _ in self.records:
            exact = run_exact(
                point[0], h_field=point[1], n=8, total_time=1.0
            )
            self.assertLessEqual(
                abs(aer["final_energy"] - exact["final_energy"]), 0.01,
                f"point {point}: Aer {aer['final_energy']} vs exact "
                f"{exact['final_energy']}",
            )

    def test_measurement_circuits_and_estimator(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            build_measurement_circuits,
            estimate_energy_from_counts,
        )

        circ_z, circ_x = build_measurement_circuits(
            1.9, h_field=1.0, n=5, total_time=0.2, dt=0.05
        )
        self.assertEqual(circ_z.num_qubits, 5)
        self.assertEqual(circ_x.num_qubits, 5)
        # Constructed counts: GHZ-like Z outcomes (all bonds +1)
        # and uniform X outcomes (every X mean exactly 0).
        counts_z = {"00000": 500, "11111": 500}
        counts_x = {}
        for value in range(32):
            counts_x[format(value, "05b")] = 10
        energy = estimate_energy_from_counts(counts_z, counts_x, 5, 1.0, 1.0)
        # E = -J * (4 bonds * 1) - h * 0 = -4.
        self.assertAlmostEqual(energy, -4.0, places=9)

    def test_hardware_submission_refuses_without_token(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            TOKEN_ENV_VAR,
            submit_hardware_job,
        )

        saved = os.environ.pop(TOKEN_ENV_VAR, None)
        try:
            with self.assertRaises(RuntimeError):
                submit_hardware_job(
                    {"n": 5, "j_multiplier": 1.9, "total_time": 1.0,
                     "dt": 0.05},
                    token=None,
                )
        finally:
            if saved is not None:
                os.environ[TOKEN_ENV_VAR] = saved


class TestCountsFromPubResult(unittest.TestCase):
    """Register-name regression tests for the first hardware run.

    The Nov 30, 2026 run (job dc71jkds2omc738iqfl0) completed on
    ibm_marrakesh, then the runner crashed reading the result: it
    assumed a counts register named "c" while SamplerV2 returns
    the register measure_all() created, named "meas". These stubs
    need no Qiskit install, so the class runs in the core suite.
    """

    def _pub(self, **fields):
        class BitArray:
            def __init__(self, counts):
                self._counts = counts

            def get_counts(self):
                return self._counts

        class Data:
            pass

        class Pub:
            pass

        data = Data()
        for name, counts in fields.items():
            setattr(data, name, BitArray(counts))
        pub = Pub()
        pub.data = data
        return pub

    def test_reads_meas_register(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            counts_from_pub_result,
        )

        pub = self._pub(meas={"00000": 512, "11111": 512})
        self.assertEqual(
            counts_from_pub_result(pub), {"00000": 512, "11111": 512}
        )

    def test_reads_c_register(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            counts_from_pub_result,
        )

        pub = self._pub(c={"01010": 1024})
        self.assertEqual(counts_from_pub_result(pub), {"01010": 1024})

    def test_raises_without_counts_field(self):
        from mps_tebd_bayesian_quantum_control.qiskit_backend import (
            counts_from_pub_result,
        )

        pub = self._pub()
        with self.assertRaises(ValueError):
            counts_from_pub_result(pub)


if __name__ == "__main__":
    unittest.main()
