# MPS/TEBD Bayesian Quantum Control

![The five-qubit chain above the energy landscape: the Bayesian search descends the valley and two hardware campaigns bracket the optimum](docs/images/aql-v22-visualization.webp)

*The v2.2 result in one picture: the five-qubit chain, the energy landscape it searches, and the two flags of the two hardware campaigns, which recommended points on either side of the true optimum.*

A classical simulation of a quantum system that runs its own
experiments: an MPS/TEBD simulator of a 1D transverse-field Ising
spin chain, closed in a Gaussian Process / Expected Improvement
loop that tunes the chain's control parameters to minimize the
final energy of the time-evolved state. The contribution is the
closed loop itself, a physics core below and a learning
controller above: observe the final energy, learn a surrogate of
the control landscape, decide the next parameters by expected
improvement, execute the evolution, and iterate, with no human
choice inside the loop. v2.0.0 extends the loop on the three
axes the first release named as missing: the controller tunes a
parameter vector (the J-coupling multiplier and the transverse
field) instead of one scalar, the physics core runs open-system
noise (dephasing and depolarizing channels) by quantum
trajectories, and the same evolution is built as a Qiskit
circuit with a local Aer verification and an IBM Quantum
hardware submission path.

Derived from "Autonomous Quantum Lab (AQL): Self-Optimizing
Quantum Control" by Aries Hilton (The Astral Gateway,
November 2025), which describes the architecture as one
decoupled two-layer system: a tensor-network physics core, and
a five-phase autonomous optimization cycle (Observe, Learn,
Decide, Execute, Iterate) that learns from measurement data
while a safety layer watches system health. The shipped names
describe what is technically implemented; this build is an
independent implementation of the architecture the article
describes, reconstructed in full where the article's
presentation is abbreviated.

Live demo (figures from the recorded runs, no illustrative
numbers): https://frozen-in-flames.github.io/mps-tebd-bayesian-quantum-control/

## What it is

**The simulator.** A 1D chain of N spin-1/2 sites with the
transverse-field Ising Hamiltonian H = -J sum Z_i Z_{i+1}
- h sum X_i. The initial state is a GHZ state. Time evolution is
second-order Trotter TEBD on a matrix product state: two-site
bond gates built from the exact 4x4 bond unitary (ZZ coupling
and the transverse field on the two sites, one exact
exponential, no inner Trotter split), applied in an
even/odd/even sweep with half-strength end-site field gates so
every site's field term integrates to the full step. Bond
dimension is capped (chi) with SVD truncation.

**The optimizer.** A Gaussian Process (squared-exponential
kernel, hyperparameters fit by marginal likelihood) models the
final energy as a function of the control parameters. Each
iteration picks the next point by Expected Improvement. Two
things keep the reported comparison honest: the final energy is
measured against a fixed target Hamiltonian
H(J = J0, h = 1.0), never against the evolved Hamiltonian, and
the random-search baseline shares the GP run's opening points,
so the comparison is decided by the guided evaluations only.
The v1 loop tunes the J-coupling multiplier alone; the v2 loop
tunes (J multiplier, h) jointly with an anisotropic
(per-dimension lengthscale) GP and measures h against the fixed
target field as well. That second part matters: if the
measurement field followed the tuned field, every point on the
h axis would be a conserved quantity of its own evolution and
the landscape would be flat by construction. Evolution time is
a protocol setting in the config, not a tuned parameter: it is
not a Hamiltonian coupling, and the final energy oscillates in
it, which would reward phase matching at one instant instead of
control quality.

**The noise model (v2).** Open-system evolution by quantum
trajectories: after each Trotter step, every site independently
takes a dephasing jump (Pauli Z) with probability p_dephase and
a depolarizing jump (a uniformly chosen Pauli X, Y, or Z) with
total probability p_depolarize. Averaged over trajectories,
this is exactly the Pauli channel evolution of the density
matrix, which is how it is verified: at N = 6 the trajectory
average is checked against an exact density-matrix (Liouvillian)
reference that applies the same Trotter unitaries and the same
channels as superoperators. The optimizer also runs on the
noisy objective (trajectory-averaged final energy).

**The Qiskit backend (v2, optional).** The same evolution as a
circuit: GHZ preparation, then the exact 4x4 bond unitaries of
the TEBD sweep as UnitaryGates, MPS site i on Qiskit qubit
n-1-i so the ordering matches the classical code. It runs on
the local Aer statevector simulator and is verified against
both the TEBD and exact diagonalization. The hardware path is
also in code: Z-basis and X-basis measurement circuits, a
counts-based energy estimator, least-busy backend selection,
and submission through the IBM Quantum runtime, with the token
read from the IBM_QUANTUM_TOKEN environment variable. The path
was submission-ready in the v2.0.0 release and has since run on
real hardware; see the hardware run section below (and
configs/hardware_job.json and scripts/run_hardware_job.py).
Qiskit is an optional extra; the core package is NumPy-only.

## Hardware run (Nov 30, 2026)

The hardware path ran end to end on a real IBM Quantum device,
after the v2.0.0 release, inside the account's trial window.

- Job `dc71jkds2omc738iqfl0` on **ibm_marrakesh**, submitted
  through scripts/run_hardware_job.py with
  configs/hardware_job.json (N = 5, evolution at J multiplier
  1.9, h = 1.0, t = 1.0, dt = 0.05; 1024 shots per basis
  circuit; least-busy backend selection). Status: DONE, 3 s of
  QPU time, 0.04 RUs. The run record is
  results/hardware_run.json.
- Measured energy of the target Hamiltonian (J = 1.0, h = 1.0)
  from the hardware counts: **-0.6914** (bootstrap standard
  error 0.089). The noiseless value for the identical circuit
  is -5.4217 by exact statevector, and a noiseless Aer sampling
  of the same circuits at the same 1024 shots gives -5.3008,
  which validates the measurement chain (circuits, counts, bit
  ordering, estimator) end to end.
- The gap between the hardware number and the noiseless value
  is device noise, stated plainly: on ibm_marrakesh the
  circuit transpiles to depth 665 with 265 two-qubit gates,
  and the measured energy retains about 13 percent of the
  ideal correlation signal, consistent with roughly 0.8
  percent effective error per two-qubit gate. The run proves
  execution on hardware and an energy estimated from real
  counts. It does not claim the hardware energy agrees with
  the noiseless value at this circuit depth.
- The run also exposed a defect in the runner: it read the
  result counts from a register named "c", while SamplerV2
  returns the register measure_all() created, named "meas",
  and crashed after the job had completed. The job result was
  recovered by job ID. Counts are now read through
  counts_from_pub_result, which finds the counts field by
  capability rather than by name, with regression tests.

Proof from the IBM Quantum dashboard (account: Frozen In
Flames, instance: open-instance):

![Job detail for dc71jkds2omc738iqfl0 on ibm_marrakesh, status Completed](docs/images/ibm-hardware-job-detail.png)

![Workloads list showing the completed job on ibm_marrakesh](docs/images/ibm-hardware-workloads.png)

![Job results histogram, output for register meas, 1024 shots](docs/images/ibm-hardware-job-results.png)

## Hardware convergence (v2.1, Nov 30, 2026)

The v2.1 campaign asked the question the first run left open:
with error mitigation, does the hardware estimate agree with
the exact energy of the same circuit? The bar was stated
before the run and did not move: |E_mitigated - E_exact| <=
max(3 sigma, 0.05 x |E_exact|), plus a precision clause,
sigma <= 0.05 x |E_exact|, added after a simulation pass
turned out to be bought by a wide error bar.

- Method: the evolution rebuilt in native gates
  (build_evolution_circuit_native: a Strang split of RX field
  layers and RZZ bond layers, with a nearest-neighbor CNOT
  chain GHZ preparation in place of the star preparation,
  whose long-range gates route through SWAP chains and
  scramble the noise scaling); zero-noise extrapolation by
  local gate folding at scales 1, 2, 3 with per-term
  exponential fits (zne.py); per-term readout calibration
  from GHZ and all-plus circuits whose exact expectations
  are 1; Pauli twirling and dynamical decoupling enabled on
  the Sampler. The protocol and estimator variant were
  frozen by a simulation gate (Aer, noise model matched to
  the first run: 0.8 percent depolarizing per two-qubit
  gate, 1 percent readout) in which the estimator was
  selected on one dataset and graded on an independent one:
  results/hardware_convergence_validation.json.
- Job `dc7354uq4uuc73acfsv0` on **ibm_kingston** (least-busy
  selection; qubit chain 0-1-2-3-4), submitted through
  scripts/run_convergence_campaign.py: one job, 10 circuits
  (evolution in both bases at scales 1, 2, 3; the two
  calibration circuits; the GHZ folding witness at scales 2
  and 3), 8192 shots per circuit. Status: DONE, 25 s of QPU
  time, 0.41 RUs. The run record is
  results/hardware_convergence_run.json.
- Raw scale-1 hardware energy: -4.3562. Mitigated energy:
  **-5.3963** (bootstrap standard error 0.0757) against the
  exact -5.4267 of the identical native circuit, an absolute
  error of **0.0304 against a bar of 0.2713. The bar passed
  as measured.** The folding witness confirms the amplified
  circuits survived on the device (transpiled two-qubit
  counts 84 / 168 / 252 across scales 1 / 2 / 3; GHZ
  retention decreasing across scales), and the extrapolation
  used no fallback fits.
- Two defects this work caught before they could reach a
  claim: an early extrapolation returned the scale-1 value
  instead of the zero-noise intercept, and the campaign
  runner's first dry run transpiled at optimization level 1,
  whose optimization loop cancels folded gate pairs; the
  witness flagged the flat decay and the runner now
  transpiles at level 0 on an explicit qubit chain. Both are
  recorded in the run files and the release notes.

Proof from the IBM Quantum dashboard (account: Frozen In
Flames, instance: open-instance):

![Job detail for dc7354uq4uuc73acfsv0 on ibm_kingston, status Completed](docs/images/ibm-convergence-job-detail.png)

![Job results for the convergence campaign on ibm_kingston](docs/images/ibm-convergence-job-results.png)

## Hardware-in-the-loop optimization (v2.2, Dec 1, 2026)

v2.2 closes the loop on the device: the GP/EI optimizer itself
runs against hardware. Each candidate point (J multiplier in
[0.2, 3.0], h in [0.1, 1.0]) for the N = 5 chain is evaluated
by the frozen v2.1 mitigated hardware evaluator (native
circuits, zero-noise extrapolation, per-term readout
calibration, 8192 shots per circuit), and the objective is
the expectation of the fixed target Hamiltonian H(1.0, 1.0).
The dense-grid exact optimum of the landscape is -5.4555 at
(2.02, 1.0). No human choice sits inside the loop: the
optimizer observes each mitigated energy, refits the GP,
selects the next point, and iterates to its budget.

The bars were stated before the campaigns and scored as
measured. Bar 1: every evaluation satisfies
|E_mitigated - E_exact| <= max(3 sigma, 0.05 x |E_exact|)
and sigma <= max(0.05 x |E_exact|, 0.15). Bar 2: the
recommended point's exact energy is within 0.15 of the grid
optimum. The 0.15 absolute floor in the precision clause is
Amendment 8 in the lineage table below: authorized by the
repo owner as the third step of a pre-stated fallback ladder,
applied prospectively before any hardware run, with every
earlier rehearsal failure left standing under the original
clause and not rescored.

The cleared design (Amendment 8): 3 fixed openings, 3
EI-guided evaluations with boundary candidates on the h
faces carrying an EI bonus, a precision-feasibility screen,
exclusion of the J >= 2.6 corner at the h bounds,
replication of the top 2 points by GP posterior mean,
recommendation by GP posterior mean, 1 confirmation
evaluation, and a reserve of 2 precision retries. Budget: at
most 11 evaluations and 4.51 RUs per campaign.

- **Campaign 1** (results/hardware_loop_campaign.json): 9
  evaluations on **ibm_kingston**, 3.655035 RUs. Bar 2
  PASSED: recommendation (2.125, 1.0), exact energy -5.4393,
  gap 0.0162; the confirmation evaluation measured -5.4430,
  0.0037 from exact (job dc77ildhdvas73btjoag). Bar 1: 8 of
  9. The sole miss is the EI point (2.58, 1.0), a precise but
  inaccurate draw: accuracy error 0.2872 against a bar of
  0.2517. Stated plainly: campaign 1's gate FAILED as
  measured, on that one evaluation.
- **Replication campaign**
  (results/hardware_loop_campaign_replication.json): an
  independent closed-loop run of the same design, 9
  evaluations on **ibm_kingston**, 3.655035 RUs. The gate
  PASSED on both bars: bar 1, 9 of 9; bar 2, recommendation
  (1.915, 1.0), exact energy -5.4330, gap 0.0225. The
  (2.58, 1.0) point passed this time with margin (error
  0.1122 against the 0.2517 bar), and the confirmation
  evaluation measured -5.2853, 0.1477 from exact (job
  dc77r62nj2vs73dnvpag).
- **Combined:** bar 1, 17 of 18 evaluations across both
  campaigns; bar 2 passed twice, with recommendations at
  J 2.125 and J 1.915 bracketing the grid optimum at
  J 2.02, both at h = 1.0. Total spend 7.31007 RUs.
  Hardware sigmas ran 0.054 to 0.072, far below the
  rehearsal noise model (0.11 to 0.13 typical, spikes to
  0.64), which is why the precision clause and the retry
  reserve never bound on hardware; the reserve went unspent
  in both campaigns. No quantum advantage is claimed. The
  claim is a working hardware-in-the-loop optimization with
  a pre-stated, honestly scored gate record.

### Designs tested, in order

The cleared design was the ninth tested. Every design was
rehearsed in simulation against the same two seed sets
before any hardware spend; the failures are part of the
record, because they are what the final design had to earn
its way past.

| Design | Change | Rehearsal verdict |
|---|---|---|
| Original | 5 evaluations, recommendation by raw argmin | Bar 2 failed: gap 0.384 (winner's curse at the rehearsal noise level) |
| Amendment 1 | Recommendation by GP posterior mean | Bar 2 failed: gap 0.288 |
| Amendment 2 | 7 loop evaluations plus replication of the top 2 | Bar 1 passed per evaluation; bar 2 failed. Identification fixed, coverage became the binding failure |
| Amendment 3 | Boundary-covering openings plus boundary-aware EI | Bar 2 10/10; Set A failed bar 1 precision at the J = 3.0 edge |
| Amendment 4 | Boundary EI bonus restricted to the h faces | Bar 2 10/10; Set A bar 1 47/50 at the h-face corners |
| Amendment 5 | Precision-feasibility screen plus a 1-retry reserve | Bar 1 89/90, bar 2 10/10; failed by one retry draw that itself spiked |
| Amendment 6 | Corner exclusion (J >= 2.6 at the h bounds), ladder step 1 | Failed Set A bar 1, 43/45; the trap moved to (0.2, 1.0), whose relative precision limit of 0.0706 sits below the evaluator noise floor |
| Amendment 7 | Second retry, cap raised to 4.51 RUs, ladder step 2 | Failed by that same single structural evaluation, 89/90 |
| Amendment 8 | Precision clause floored: sigma <= max(0.05 x \|E\|, 0.15), ladder step 3 | PASSED both seed sets: bar 1 90/90 as amended, bar 2 10/10, worst gap 0.1212 |

Proof from the IBM Quantum dashboard (account: Frozen In
Flames, instance: open-instance), the confirmation job of
each campaign:

![Confirmation job dc77ildhdvas73btjoag for campaign 1 on ibm_kingston, status Completed](docs/images/ibm-v22-campaign1-confirmation.png)

![Confirmation job dc77r62nj2vs73dnvpag for the replication campaign on ibm_kingston, status Completed](docs/images/ibm-v22-replication-confirmation.png)

## Visualizer (v2.3): watch the loop learn

Live page: https://frozen-in-flames.github.io/mps-tebd-bayesian-quantum-control/visualizer.html

The two v2.2 hardware campaigns, replayed one evaluation at
a time for researchers and students. At every step the page
shows four panels over the same (J, h) box:

- (a) The exact landscape: the true objective, the
  expectation of H(1.0, 1.0) after evolution under H(J, h),
  computed by the repo's own exact evaluator. The loop never
  sees this map; it is drawn so the reader can judge the
  loop's choices against reality. Its valley bottom sits on
  the h = 1.0 boundary, which is why the sampling design
  cares about boundaries.
- (b) The GP posterior mean: what the loop believes the
  landscape looks like, fitted only to the measurements
  taken so far, each weighted by its known measurement
  noise. It shares panel (a)'s color scale, so belief and
  truth can be compared directly as steps accumulate.
- (c) The GP uncertainty: the posterior standard deviation.
  It collapses around measured points and stays high in
  unexplored country, which is what makes exploration
  rational rather than random.
- (d) Expected Improvement: for each candidate, the
  expected gain over the best energy measured so far,
  balancing a low predicted mean (exploit) against high
  uncertainty (explore) in one number. The ring marks the
  point the loop actually evaluated next.

A narrative line per step states what the loop knew, what
it chose, and why: opening points are fixed by the design,
EI steps are the loop's own choices, replication steps
re-measure the leading points against the winner's curse,
and the confirmation closes the run. The final step of
each campaign gives the outcome: the recommendation, its
exact energy, and its gap to the grid optimum.

How it is built: the landscape and the campaign histories
are exported from the repo's exact evaluator and the
recorded campaign JSONs by tools/export_visualizer_data.py
(the exporter first recomputes every recorded evaluation's
exact energy and aborts if any disagrees). The GP and EI
surfaces on the page are computed by a standard-library
C++17 program, visualizer/visualizer.cpp, that mirrors the
Python GP/EI implementation candidate for candidate: the
same kernel, hyperparameter search, known-noise
conditioning, interior grid, boundary candidate set, h-face
selection bonus, precision screen, and corner exclusion.
The page's JavaScript only renders what the C++ computed.

Build and run:

```
python tools/export_visualizer_data.py
g++ -std=c++17 -O2 -Wall -Wextra -o visualizer/visualizer visualizer/visualizer.cpp
./visualizer/visualizer --data visualizer/data -o docs/visualizer.html
./visualizer/visualizer --selftest
./visualizer/visualizer --oracle
./visualizer/visualizer --ascii
```

Modes: the default writes the teaching page to the path
given with -o. --selftest runs the internal checks
(Cholesky against a known system, GP predictions against
the Python implementation's values, EI nonnegativity, the
proposal mirror). --oracle replays both campaigns: before
each EI-guided step it recomputes the proposal from the
recorded history and compares it with the point the real
loop evaluated next, and it rotates the recorded
observations across the same points as a negative control.
--ascii prints the landscape in the terminal with the grid
optimum and both recommendations marked.

Reproduction result for this release: the C++ proposal
reproduced the recorded next point in 6 of 6 EI-guided
steps, all 6 at distance 0.000000 (exact coordinate
matches, inside the stated tolerance of 0.075 set by the
candidate-grid resolution), and the rotated-observation
negative control changed the proposal in 6 of 6 cases.

## Measured results (recorded, reproducible)

**v1 headline (unchanged, still reproducible).** N = 20,
chi = 32, evolution time 1.0, 29-point grid over J in
[0.2, 3.0]. Grid optimum J = 1.90, E = -21.9728; band = optimum
+ 0.005. Headline seed 3 by the rule stated before the runs:
GP/EI reached the band in 8 evaluations, random search in 13.
The full screen is recorded, including the seeds that did not
pass: seed 5 also passed (GP 7, random 9), seed 6 failed
(GP 9, random 7), seed 1 was excluded (random 6, GP 8), and
seed 2's opening already contained a band point.

**v2 multi-parameter screen.** N = 20, chi = 32, evolution
time 1.0, 11 x 9 grid over (J multiplier, h). Grid optimum
(J 0.76, h 0.425), E = -23.0367; band = optimum + 0.005.
Budget 30 (6 random opening + 24 guided). Seed 1: neither
method reached the band. Seed 2: the opening contained a band
point and the methods tied at 4, excluded by the rule. Seed 3:
neither reached the band. Seed 4: GP/EI reached the band in 26
evaluations, random search never within budget. Seed 5: GP/EI
23, random never. Headline seed 4 under the rule (the rule's
clarification for the never-reaches case is recorded in the
build's name sheet). Controls on the headline seed:
shuffled-history GP best -21.9331, never reached the band;
constant-objective max EI 0.00; random-parameter draws best
-21.8507, mean -20.1912 over 5 draws, far above the grid
optimum. All controls hold.

**v2 noise verification.** N = 6, J multiplier 1.7, h = 1.0,
evolution time 0.5, dephasing 0.02 and depolarizing 0.01 per
site per step, 8192 trajectories. Trajectory-mean energy
-4.4052 (standard error 0.0209) against the exact channel
energy -4.3984: difference 0.0068, inside the pre-stated bar of
0.05 with the standard error inside its bar of 0.025.
Trajectory-averaged-state entropy 1.5283 against exact 1.5397:
difference 0.0114, bar 0.05. All checks passed.

**v2 noisy optimizer.** N = 12, chi = 24, 12 trajectories per
evaluation, dephasing 0.01 and depolarizing 0.005 per site per
step. GP/EI best -11.1286, random best -10.7582,
shuffled-history best -10.2726, constant-objective max EI
2.65e-38, random-J mean -9.4008 over 5 draws. Recorded plainly:
the shared opening already contained a point inside the band,
so all three searches show 4 evaluations to band and the
to-band comparison is uninformative for this run; no to-band
win is claimed. The run shows the optimizer working end to end
on the noisy objective, GP/EI finding the lowest
trajectory-averaged energy of the three searches, and the
shuffled control not beating the true GP result.

**v2 Aer verification.** N = 8, chi = 32, evolution time 1.0.
At (J 1.9, h 1.0): Aer -8.528940 against TEBD -8.528794,
difference 0.000145 (bar 0.005); Aer against exact
diagonalization 0.001312 (bar 0.01). At (J 1.3, h 0.7): Aer
-7.454359 against TEBD -7.454443, difference 0.000084; Aer
against exact 0.000443. All checks passed.

**Negative controls, and why they exist.** A shuffled-history
control (the recorded energies deranged across parameters
before GP training, so every energy is paired with a different
parameter value) exists because a plain permutation once left
the best energy on its true parameter by chance and let the
control appear to win; the derangement removes that failure
mode by construction. The constant-objective control checks
that Expected Improvement collapses to zero when the objective
carries no information. The random-parameter control checks
that blind draws do not reach the energies the loop reports.

**Cross-checks.** At small N the TEBD agrees with exact
diagonalization to Trotter error, the exact and MPS energy
evaluators agree to machine precision on identical states, and
the zero-noise trajectory path reproduces the noiseless energy
exactly. Tests: 106 pass in both environments (core install:
OK with the Qiskit-dependent tests skipped when the extra is
not installed; Qiskit venv: OK, no skips). The count includes
the register regression tests for the hardware runner and the
hardware-loop design tests for every amendment in the v2.2
lineage.

## Claims and proofs

Following the patent-office structure: what the system asserts,
what follows, how it is implemented, and the evidence.

- Claim: the loop tunes a parameter vector (J multiplier and
  h) against a fixed target Hamiltonian. Proof: the recorded
  screen above and results/headline2d_run.json, controls
  included.
- Claim: the physics core runs open-system noise and the
  optimizer optimizes the trajectory-averaged energy. Proof:
  the 8192-trajectory verification against the exact
  density-matrix reference (results/noise_verification.json)
  and the noisy optimizer run (results/noisy_run.json),
  including its uninformative to-band comparison, recorded as
  measured.
- Claim: the evolution is portable to the gate-based stack.
  Proof: Aer agreement at the two stated points
  (results/aer_verification.json) and the counts-based energy
  estimator checked on Aer shots.
- Claim: the controller is self-optimizing in the implemented
  sense: it runs its stated algorithm unsupervised within its
  budget, observing, fitting, selecting, executing, and
  iterating with no human choice inside the loop. Proof: the
  recorded runs, in which every evaluation, its phase, and its
  acquisition value are logged. No agency or goal formation is
  claimed; the system optimizes the objective it is given.
- Claim: hardware execution. PROVEN. Job
  dc71jkds2omc738iqfl0 ran on ibm_marrakesh on Nov 30, 2026
  and completed (results/hardware_run.json; dashboard
  screenshots in the hardware run section above). The energy
  estimated from the hardware counts is -0.6914 against a
  noiseless -5.4217 for the identical circuit; the deviation
  is device noise at this circuit depth (depth 665, 265
  two-qubit gates), not agreement, and no stronger hardware
  accuracy is claimed.
- Claim: with error mitigation, the hardware estimate agrees
  with the exact energy of the identical circuit. PROVEN at
  the v2.1 protocol point. Job dc7354uq4uuc73acfsv0 on
  ibm_kingston measured a mitigated -5.3963 (standard error
  0.0757) against the exact -5.4267, an error of 0.0304
  against a pre-stated bar of 0.2713
  (results/hardware_convergence_run.json).
- Claim: hardware-in-the-loop optimization. PROVEN as a
  working loop with an honestly scored gate record. Two
  independent campaigns on ibm_kingston under the cleared
  Amendment 8 design each ran the full loop (openings,
  EI-guided evaluations, replication, recommendation,
  confirmation) with every point evaluated by the mitigated
  hardware evaluator. Bar 2 passed in both (gaps 0.0162 and
  0.0225 against a 0.15 tolerance); bar 1 passed 17 of 18
  evaluations combined, with campaign 1's single accuracy
  miss at (2.58, 1.0) recorded, not hidden
  (results/hardware_loop_campaign.json and
  results/hardware_loop_campaign_replication.json). No
  quantum advantage is claimed.
- Claim: the C++ visualizer teaches the real loop, not an
  illustration of one. Proof: its proposal machinery,
  replayed on the recorded history before each EI-guided
  step of both hardware campaigns, reproduced the point
  the real loop evaluated next in 6 of 6 steps, all at
  distance 0.000000 against a tolerance of 0.075 stated
  from the candidate-grid resolution, and a
  rotated-observation negative control changed the
  proposal in 6 of 6 cases (visualizer/visualizer.cpp,
  --oracle mode; the result is also embedded in the
  generated page's provenance note). Its GP predictions
  match the Python implementation's to 5e-11 on the
  selftest's probe points (--selftest mode).
- Claim: the visualizer's landscape is the objective the
  campaigns were scored against. Proof: the exporter
  recomputes every recorded evaluation's exact energy
  with the repo's exact evaluator before writing any
  data and aborts on disagreement; for this release the
  maximum disagreement over all 18 evaluations was 0.0
  (tools/export_visualizer_data.py).
- UNPROVEN: that the page improves learning outcomes for
  researchers or students. It is built and verified as a
  faithful replay; no classroom or reader study has been
  run, and none is claimed.

## What this is not

Not a quantum computer program: it runs on a classical machine
and simulates a quantum system, and no quantum speedup is
claimed. Not multi-objective: the optimizer minimizes final
energy only, and entanglement entropy is reported as a
diagnostic of the evolved state, not optimized. Not a second
backend family: Qiskit is the one backend that ships. Not a
claim of quantum advantage: the hardware record shows a
mitigated estimator meeting pre-stated accuracy bars at
N = 5 and a closed optimization loop scored against a
classical exact grid; nothing here compares the loop's cost
against a classical optimizer or claims a speedup.

## Layout

- `mps_tebd_bayesian_quantum_control/mps.py`: MPS state, GHZ
  and product states, SVD truncation, entanglement entropy.
- `mps_tebd_bayesian_quantum_control/tebd.py`: second-order
  Trotter TEBD evolution and energy evaluation.
- `mps_tebd_bayesian_quantum_control/exact.py`: exact
  diagonalization reference, plus the exact density-matrix
  channel evolution used as the noise reference.
- `mps_tebd_bayesian_quantum_control/gp.py`: the Gaussian
  Process (1D and ND) and Expected Improvement.
- `mps_tebd_bayesian_quantum_control/optimizer.py`: the
  1-parameter loop and random baseline (v1 behavior unchanged).
- `mps_tebd_bayesian_quantum_control/optimizer2d.py`: the
  multi-parameter loop and baseline (v2).
- `mps_tebd_bayesian_quantum_control/noise.py`: quantum
  trajectories with Pauli jump channels (v2).
- `mps_tebd_bayesian_quantum_control/qiskit_backend.py`:
  optional Qiskit backend, Aer plus the IBM Quantum submission
  path (v2).
- `configs/`: headline.json (v1), headline2d.json, noisy.json,
  hardware_job.json.
- `results/`: the recorded runs (headline_run.json,
  seed_screen.json, headline2d_run.json, seed_screen_2d.json,
  noisy_run.json, noise_verification.json,
  aer_verification.json).
- `scripts/`: the demo page generator, the recorded
  verification scripts, and the ready hardware job runner.
- `tools/export_visualizer_data.py`: exports the exact
  landscape and the recorded campaign histories for the
  visualizer, gated on recomputing every recorded exact
  energy.
- `visualizer/visualizer.cpp`: the standard-library C++17
  GP/EI mirror that generates the teaching page and runs
  the selftest, reproduction oracle, and ASCII modes.
- `visualizer/data/`: the exported landscape and campaign
  CSVs the C++ program reads.
- `docs/`: the demo page source (generated by
  scripts/make_demo.py) and visualizer.html (generated by
  the C++ visualizer).

## Install and run

Core (NumPy only):

```
pip install .
python -m unittest discover -s tests
```

Recorded runs:

```
python -m mps_tebd_bayesian_quantum_control run --config configs/headline.json --out results/headline_run.json
python -m mps_tebd_bayesian_quantum_control reproduce --config configs/headline.json --results results/headline_run.json
python -m mps_tebd_bayesian_quantum_control run2d --config configs/headline2d.json --out results/headline2d_run.json
python -m mps_tebd_bayesian_quantum_control run-noise --config configs/noisy.json --out results/noisy_run.json
python scripts/run_noise_verification.py
```

Qiskit backend (optional extra):

```
pip install ".[qiskit]"
python scripts/run_aer_verification.py
```

Hardware (optional extra; not run by this build; the token is
read from the environment and never stored in the repo, a
config file, or a log):

```
pip install ".[ibm]"
IBM_QUANTUM_TOKEN=<token> python scripts/run_hardware_job.py
```

See REPRODUCING.md for the full verification procedure.

## License

Apache-2.0.
