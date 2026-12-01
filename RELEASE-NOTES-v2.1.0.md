# v2.1.0: Hardware convergence, measured

## What is new

- A native-gate form of the evolution circuit
  (build_evolution_circuit_native and
  build_measurement_circuits_native in qiskit_backend.py): a
  second-order Strang split over the ZZ and X groups of the
  Hamiltonian (RX half layers around an RZZ layer), with the
  GHZ state prepared by a nearest-neighbor CNOT chain.
- A zero-noise extrapolation module (zne.py): local gate
  folding at integer scale factors (partial folding for even
  scales), per-term exponential, log-quadratic, and
  Richardson extrapolation to scale 0, and per-term readout
  calibration division.
- A simulation gate
  (scripts/validate_hardware_convergence.py) that grades
  candidate protocols against a pre-stated bar on Aer with a
  noise model matched to the first hardware run, selecting
  the estimator variant on one dataset and grading it on an
  independent one.
- A hardware campaign runner
  (scripts/run_convergence_campaign.py) with a --dry-run mode
  that exercises the identical pipeline against the matched
  noise model before any QPU time is spent.
- The campaign result: job dc7354uq4uuc73acfsv0 on
  ibm_kingston, mitigated hardware energy -5.3963 (bootstrap
  standard error 0.0757) against the exact -5.4267 of the
  identical circuit, an absolute error of 0.0304 against a
  pre-stated bar of 0.2713. Passed as measured. Records in
  results/hardware_convergence_run.json and
  results/hardware_convergence_validation.json, with IBM
  Quantum dashboard screenshots in docs/images/.

## Why

v2.0.1 proved the hardware path executes: the first run's
energy (-0.6914) sat far from the noiseless value (-5.4217)
because device noise at 265 two-qubit gates retains only
about 13 percent of the signal. Execution alone does not
answer the useful question, which is whether a mitigated
hardware estimate can be trusted against the exact answer
for the same circuit. v2.1.0 asks that question with the bar
stated in advance, the estimator frozen by simulation on
independent data, and a witness circuit in the job itself
auditing that the noise amplification the extrapolation
depends on actually happened on the device.

Three findings from the build are part of the record,
because each one changed the method:

- The star GHZ preparation used by the shipped circuit
  routes long-range CNOTs through SWAP chains on the
  device coupling map, and folding multiplies the routed
  structure, biasing the extrapolation low by roughly 13
  percent. The chain preparation (identical state, identical
  exact energies) removes the routing, and with it the bias.
- Readout error multiplies every expectation by a factor
  that folding cannot amplify, so extrapolation alone can
  never remove it; the calibration circuits divide it out.
- A transpiler optimization pass cancels folded gate pairs:
  the campaign runner's first dry run, at optimization
  level 1, produced identical circuits at every scale, and
  the GHZ witness caught it. The runner transpiles at level
  0 on an explicit connected qubit chain, where the
  two-qubit counts scale exactly (84 / 168 / 252).

## Verification

- Full test suites pass in both environments (core NumPy
  only, and the Qiskit venv): 55 tests, including folding
  gate counts, folded-unitary equivalence, extrapolation
  recovery, calibration recovery, and a nearest-neighbor
  structural test on the native circuits.
- The simulation gate passed all three candidate protocols
  after the preparation fix; the campaign protocol
  (t = 1.0, dt = 0.1, exponential variant over scales
  {1, 2, 3}) was chosen for its margin within the campaign's
  QPU budget and frozen before submission.
- The hardware job's own metrics: 25 s of QPU charge time,
  0.41 resource units, status complete; dashboard
  screenshots committed under docs/images/.
