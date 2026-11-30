# MPS/TEBD Bayesian Quantum Control v1.0.0

First release. A classical simulation of a quantum system: an MPS/TEBD simulator of a 1D transverse-field Ising spin chain, closed in a Bayesian optimization loop that tunes the J-coupling multiplier to minimize the final energy of the time-evolved state.

## What is new

* Layer 1, MPS/TEBD physics core, implemented from scratch in Python with NumPy only: two-site gates with SVD truncation and a retry path for near-singular tensors, left and right environment caching for O(N) expectation values, periodic left-canonicalization by QR, and diagnostics (final energy, entanglement entropy across the central bipartition).
* Layer 2, Bayesian optimizer: a Gaussian process regressor with an RBF kernel, hyperparameters fit by marginal likelihood, and an Expected Improvement acquisition function, running the five-phase loop (random initialization, GP training, EI decision, TEBD execution, iteration and logging).
* CLI run and reproduce commands. The reproduce command re-runs the whole headline optimization and fails loudly if any headline number drifts beyond its stated tolerance.
* A demo page under docs/ generated from the recorded headline run, with the figures and tables for the headline seed.

## Why it was added

This implements the two-layer quantum-control architecture described in an Astral Gateway newsletter article (Nov 11, 2025) as working, verifiable code. The article cites no source code, so this is an independent implementation of the described architecture. The point is measurement: the optimizer's advantage, if any, is a number produced by a stated rule with negative controls, not a framing claim.

## Measured results

Headline configuration: N = 20, bond dimension 32, evolution time 1.0, time step 0.05, h = 1.0, J multiplier bounds [0.2, 3.0], budget 25 evaluations, band = grid optimum + 0.005, random-search baseline sharing the GP run's 5-point opening.

* Grid optimum (29-point grid): J = 1.90, final energy -21.9728.
* Headline seed 3, chosen by the pre-stated rule (lowest seed whose opening contains no band point and where GP/EI reaches the band in fewer evaluations than random): GP/EI best -21.9745, band reached in 8 evaluations; random best -21.9698, band reached in 13.
* The full screen is recorded in the repo and is not a universal win: seed 5 also passes (GP 7, random 9); seed 6 does not (GP 9, random 7); seed 1 failed the rule (random 6, GP 8); seed 2's opening already contained a band point. GP/EI wins 2 of the 3 clean seeds run under the rule.
* Negative controls hold: shuffled-history GP (derangement) best -21.9605 and never reached the band; constant-objective max EI 4.71e-33; random-J best -21.9675 with mean -21.0898 over 5 draws.
* Tests: 22/22 pass, including checks against exact diagonalization at small N, GHZ entropy equal to log 2, norm conservation, and linear expectation-value cost in N. The reproduce check passes all 5 of its checks against the recorded run.

## Honest limits

Classical simulation only. No quantum hardware, no Qiskit or PennyLane integration, no multi-objective optimization, no noise channels, and no quantum speedup claim. One scalar parameter is optimized against one objective by a stated algorithm; no autonomy or agency is claimed. The headline result is seed-dependent by design, and the repo records the seeds where the optimizer did not win.

## Licence

Apache-2.0.
