# Release notes: v2.0.1

v2.0.1 records the first hardware execution of the Qiskit path
that v2.0.0 shipped as submission-ready, and fixes the defect
that execution exposed. v2.0.0 claimed no hardware run; on
Nov 30, 2026 the run happened inside the IBM Cloud trial
window, and this release makes the record match reality.

## What is new, and why

**Hardware run record and proof (results/hardware_run.json,
docs/images/).** Why: the v2.0.0 claim sheet listed hardware
execution as UNPROVEN and stated the claim becomes proven only
when a recorded hardware run exists. Job dc71jkds2omc738iqfl0
ran on ibm_marrakesh on Nov 30, 2026 (N = 5, evolution at J
multiplier 1.9, h = 1.0, 1024 shots per basis circuit,
least-busy backend selection) and completed: 3 s of QPU time,
0.04 RUs. The energy estimated from the hardware counts is
-0.6914 (bootstrap standard error 0.089), against a noiseless
-5.4217 by exact statevector for the identical circuit and
-5.3008 from Aer sampling of the same circuits at the same
shot count, which validates the measurement chain end to end.
The gap is device noise, stated plainly: the circuit
transpiles to depth 665 with 265 two-qubit gates on
ibm_marrakesh and retains about 13 percent of the ideal
correlation signal, consistent with roughly 0.8 percent
effective error per two-qubit gate. Dashboard screenshots of
the job detail, the workloads list, and the results histogram
ship in docs/images/ so the record does not rest on the JSON
alone. The README and the demo page now state the hardware
claim as PROVEN with the noise framing attached; no hardware
accuracy beyond execution is claimed.

**Runner register fix (counts_from_pub_result in
qiskit_backend.py).** Why: the first real run exposed a defect
in scripts/run_hardware_job.py. It read the result counts from
a classical register named "c", while SamplerV2 returns the
register that measure_all() created, named "meas", so the
script crashed after the job had already completed and the
result had to be recovered by job ID. Counts are now located
by capability, the first result data field that exposes
get_counts, instead of by name, so the runner survives
register naming. Three regression tests cover the "meas"
shape, the legacy "c" shape, and the no-counts error path;
they need no Qiskit install, so the core suite guards the fix.

**Version bump to 2.0.1** in pyproject.toml and the package
__init__, so the installed version matches the release.

## Verification

Core suite: 40 tests pass (the 4 Qiskit backend tests skip
without the optional extra). With the Qiskit extra installed
(qiskit 2.6.2, qiskit-ibm-runtime 0.52.1, qiskit-aer 0.18.4),
the full suite passes with no skips, including the Aer
agreement tests and the three new register regression tests.
The demo page was regenerated from scripts/make_demo.py and
carries the same hardware run section as the README.
