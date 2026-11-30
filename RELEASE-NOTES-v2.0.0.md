# Release notes: v2.0.0

v2.0.0 extends MPS/TEBD Bayesian Quantum Control on the three
axes v1.0.0 named as its limits: one scalar parameter, no noise,
no hardware path. Each extension ships with the same discipline
as v1: baselines that share the optimizer's opening, negative
controls, pre-stated verification bars, and the full recorded
screen, including the seeds and comparisons that did not pass.

## What is new, and why

**Multi-parameter optimization (gp.py, optimizer2d.py).** The
controller now tunes a parameter vector, the J-coupling
multiplier and the transverse field h jointly, instead of the J
multiplier alone. Why: coupling and field trade off against
each other in the real control landscape, and a one-parameter
scan cannot represent that. The ND Gaussian Process uses an
anisotropic (per-dimension lengthscale) kernel with marginal
likelihood hyperparameter fitting and deterministic grid
Expected Improvement, chosen because the parameter space is
low-dimensional, the objective is deterministic, and the v1
comparison discipline depends on reproducibility: the same
history must always produce the same next point. Energies are
measured against a fixed target Hamiltonian in both parameters
(H(J = 1.0 x J0, h = 1.0)); if the measurement field followed
the tuned field, the h axis would be flat by construction.
Evolution time was considered and left as a protocol setting,
not a tuned parameter: it is not a Hamiltonian coupling, and
the final energy oscillates in it, which would reward phase
matching at one instant instead of control quality.

**Noise channels (noise.py, exact.py).** Open-system evolution
by quantum trajectories: after each Trotter step, each site
takes a dephasing (Pauli Z) jump with probability p_dephase and
a depolarizing jump (uniform Pauli) with total probability
p_depolarize. Why trajectories: the MPS stays a pure state, so
the existing TEBD machinery carries over unchanged, and the
trajectory average is exactly the Pauli channel evolution,
which gives a sharp verification target. The exact reference
(run_exact_noisy) evolves the full density matrix with the same
Trotter unitaries and the same channels as superoperators. The
optimizer also runs on the noisy objective
(trajectory-averaged final energy); each evaluation seeds its
trajectories from the parameter value, so the objective is a
deterministic function the GP can fit.

**Qiskit backend (qiskit_backend.py, optional extra).** The
same evolution built as a circuit (GHZ preparation plus the
exact bond unitaries of the TEBD sweep as UnitaryGates, site i
on qubit n-1-i) and run on the local Aer statevector simulator.
Why: portability to the standard gate-based stack is the
precondition for any hardware execution, and Aer gives an
independent implementation to verify against. The IBM Quantum
hardware path is included in code: Z-basis and X-basis
measurement circuits, a counts-based energy estimator,
least-busy backend selection, and submission with the token
read from the IBM_QUANTUM_TOKEN environment variable (never
stored in the repo, a config, or a log). A ready job
configuration ships at configs/hardware_job.json (N = 5,
1024 shots per basis circuit) with a one-command runner at
scripts/run_hardware_job.py. Qiskit and Aer are optional
extras; the core package stays NumPy-only.

## Measured outcomes

**Multi-parameter screen** (N = 20, chi = 32, t = 1.0, 11 x 9
grid, budget 30, band = grid optimum + 0.005). Grid optimum
(J 0.76, h 0.425), E = -23.0367. Seed 1: neither method reached
the band. Seed 2: opening contained a band point, tie 4/4,
excluded by the rule. Seed 3: neither reached the band. Seed 4:
GP/EI 26 evaluations, random never within budget. Seed 5:
GP/EI 23, random never. Headline seed 4. Controls on the
headline seed: shuffled-history GP best -21.9331, never reached
the band; constant-objective max EI 0.00; random-parameter
draws best -21.8507, mean -20.1912 over 5 draws. All controls
hold.
Rule clarification, recorded in the build's name sheet: the
pre-stated rule did not define the never-reaches case; "never
within budget" counts as more evaluations than any reached
count, which is the reading consistent with the rule's purpose.

**Noise verification** (N = 6, J 1.7, h = 1.0, t = 0.5,
dephasing 0.02, depolarizing 0.01, 8192 trajectories).
Trajectory-mean energy -4.4052 (SEM 0.0209) against exact
-4.3984: difference 0.0068 (bar 0.05, SEM bar 0.025).
Averaged-state entropy 1.5283 against exact 1.5397: difference
0.0114 (bar 0.05). All checks passed. The trajectory count was
raised from the first-stated 256 to 8192 before the official
run because a pilot measured a per-trajectory energy standard
deviation of about 1.9 to 2.0; the bars did not change, the
sample size rose to meet them (amendment recorded in the name
sheet). The pilot also caught and fixed an axis-grouping bug
in the exact reference's partial trace.

**Noisy optimizer** (N = 12, chi = 24, 12 trajectories per
evaluation, dephasing 0.01, depolarizing 0.005). GP/EI best
-11.1286, random best -10.7582, shuffled best -10.2726,
constant-objective max EI 2.65e-38, random-J mean -9.4008.
Recorded plainly: the shared opening already contained a band
point, so all three searches show 4 evaluations to band and
the to-band comparison is uninformative for this run; no
to-band win is claimed. GP/EI found the lowest
trajectory-averaged energy of the three searches, and the
shuffled control did not beat the true GP result.

**Aer verification** (N = 8, chi = 32, t = 1.0). At (J 1.9,
h 1.0): |Aer - TEBD| 0.000145 (bar 0.005), |Aer - exact|
0.001312 (bar 0.01). At (J 1.3, h 0.7): |Aer - TEBD| 0.000084,
|Aer - exact| 0.000443. All checks passed.

**v1 preservation.** The v1 headline is untouched and its
reproduce command was re-run after all v2 changes: PASS
(exit 0).

**Tests.** 37 tests pass under the core install; the 4 Qiskit
backend tests skip without the extra and pass with it (run
under Qiskit 2.6.2 / Aer 0.18.4 during the build).

## Claims and proofs (patent-office structure)

- Claim: the loop tunes a parameter vector against a fixed
  target Hamiltonian. Proof: results/headline2d_run.json
  (screen and controls recorded in full).
- Claim: the physics core runs open-system noise; the
  optimizer optimizes the trajectory-averaged energy. Proof:
  results/noise_verification.json (all bars passed) and
  results/noisy_run.json (recorded as measured, including the
  uninformative to-band comparison).
- Claim: the evolution is portable to the gate-based stack.
  Proof: results/aer_verification.json and the counts-based
  estimator checked on Aer shots.
- Claim: the controller is self-optimizing in the implemented
  sense: it runs its stated algorithm unsupervised within its
  budget, with no human choice inside the loop. Proof: the
  recorded runs log every evaluation, phase, and acquisition
  value. No agency or goal formation is claimed.
- Claim: hardware execution. UNPROVEN. The submission path is
  implemented and ready (configs/hardware_job.json,
  scripts/run_hardware_job.py); no hardware job has been
  submitted and no hardware result is claimed. It runs when an
  IBM Quantum token is provided.

## Still unclaimed

No quantum hardware execution, no multi-objective optimization
(entropy remains a diagnostic), no PennyLane backend, no
quantum speedup, no agency claim, no production-ready claim.
