"""Generate the GitHub Pages results page from a recorded run.

Reads results/headline_run.json, refits the GP on the recorded
history, draws three figures as inline SVG, and writes docs/index.html.
Run from the repo root: python scripts/make_demo.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotting import line_chart  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.gp import GaussianProcess  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    path = ROOT / "results" / name
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _to_band(value):
    return str(value) if value is not None else "never within budget"


def build_v2_sections():
    """HTML sections for the v2 runs, from their recorded results."""
    parts = []
    run2d = _load("headline2d_run.json")
    if run2d is not None:
        cfg = run2d["config"]
        params2d = (
            f"N = {cfg['n']}, bond dimension {cfg['chi_max']}, "
            f"evolution time {cfg['total_time']}, time step {cfg['dt']}, "
            f"parameters (J multiplier in [{cfg['bounds'][0][0]}, "
            f"{cfg['bounds'][0][1]}], h in [{cfg['bounds'][1][0]}, "
            f"{cfg['bounds'][1][1]}]), budget {cfg['budget']} "
            f"({cfg['n_init']} random + {cfg['budget'] - cfg['n_init']} "
            f"EI-guided), grid {cfg['grid_j']} x {cfg['grid_h']}, "
            f"band = grid optimum + {cfg['band']}"
        )
        rows = []
        for pair in run2d["screen"]:
            rows.append(
                f"<tr><td>{pair['seed']}</td>"
                f"<td>{_to_band(pair['gp_evaluations_to_band'])}</td>"
                f"<td>{_to_band(pair['random_evaluations_to_band'])}</td>"
                f"<td>{'yes' if pair['opening_has_band_point'] else 'no'}</td>"
                f"<td>{'yes' if pair['passes_rule'] else 'no'}</td></tr>"
            )
        opt = run2d["grid_optimum"]
        opt_point = opt["point"]

        def best_so_far(history):
            best = np.inf
            out = []
            for h in history:
                best = min(best, h["final_energy"])
                out.append(best)
            return out

        iters = list(range(1, cfg["budget"] + 1))
        fig = line_chart(
            680, 380,
            [
                {"xs": iters, "ys": best_so_far(run2d["gp_history"]),
                 "color": "#1f77b4", "label": "GP/EI best so far",
                 "kind": "line"},
                {"xs": iters, "ys": best_so_far(run2d["random_history"]),
                 "color": "#ff7f0e", "label": "Random search best so far",
                 "kind": "line"},
                {"xs": iters, "ys": [opt["final_energy"]] * len(iters),
                 "color": "#2ca02c", "label": "Grid optimum",
                 "kind": "line", "dash": "5,4"},
                {"xs": iters, "ys": [run2d["band_energy"]] * len(iters),
                 "color": "#999999", "label": "Band", "kind": "line",
                 "dash": "2,3"},
            ],
            "Evaluation", "Best final energy so far",
            "Multi-parameter convergence (headline seed "
            f"{run2d['headline_seed']})",
            x_ticks=list(range(0, cfg["budget"] + 1, 5)),
        )
        parts.append(f"""
<h2>v2: Multi-parameter optimization</h2>
<p class="params">{params2d}</p>
<p>The optimizer tunes two parameters, the J multiplier and the
transverse field h, against a fixed target Hamiltonian
H(J = {cfg['target_j_multiplier']} x J0, h = {cfg['target_h_field']}).
Grid optimum: J multiplier {opt_point[0]:.2f}, h {opt_point[1]:.2f},
final energy {opt['final_energy']:.4f}. Headline seed
{run2d['headline_seed']} (rule satisfied:
{'yes' if run2d['rule_satisfied'] else 'no'}): GP/EI reached the band
in {_to_band(run2d['gp_evaluations_to_band'])} evaluations, random
search in {_to_band(run2d['random_evaluations_to_band'])}.</p>
<table>
<tr><th>Seed</th><th>GP/EI to band</th><th>Random to band</th>
<th>Opening has band point</th><th>Passes rule</th></tr>
{''.join(rows)}
</table>
<p>Controls on the headline seed: shuffled-history GP best
{run2d['shuffled_best_energy']:.4f} (to band:
{_to_band(run2d['shuffled_evaluations_to_band'])}); constant-objective
max EI {run2d['constant_objective_max_ei']:.2e}; random-parameter
draws best {run2d['random_param_best_energy']:.4f}, mean
{run2d['random_param_mean_energy']:.4f} over 5 draws.</p>
<figure>{fig}
<figcaption>Run parameters: {params2d}. Best final energy found so
far at each evaluation for the headline seed, GP/EI against random
search sharing the same opening.</figcaption></figure>
""")

    noise_ver = _load("noise_verification.json")
    noisy = _load("noisy_run.json")
    if noise_ver is not None or noisy is not None:
        parts.append("<h2>v2: Noise channels</h2>")
    if noise_ver is not None:
        nv = noise_ver
        parts.append(f"""
<p>Verification (recorded in <code>results/noise_verification.json</code>):
quantum trajectories against the exact density-matrix channel
evolution at N = {nv['config']['n']}, J multiplier
{nv['config']['j_multiplier']}, dephasing {nv['config']['p_dephase']}
and depolarizing {nv['config']['p_depolarize']} per site per step,
{nv['config']['n_trajectories']} trajectories. Trajectory-mean energy
{nv['trajectory_mean_energy']:.4f} (SEM {nv['trajectory_energy_sem']:.4f})
against exact {nv['exact_energy']:.4f}: difference
{nv['energy_abs_diff']:.4f} (bar {nv['bars']['energy_abs_diff']}).
Averaged-state entropy {nv['trajectory_averaged_state_entropy']:.4f}
against exact {nv['exact_entropy']:.4f}: difference
{nv['entropy_abs_diff']:.4f} (bar {nv['bars']['entropy_abs_diff']}).
All checks passed: {'yes' if nv['passed'] else 'no'}.</p>
""")
    if noisy is not None:
        nz = noisy
        ncfg = nz["config"]
        opening = nz["gp_history"][: ncfg["n_init"]]
        opening_in_band = min(
            h["final_energy"] for h in opening
        ) <= nz["band_energy"]
        band_note = (
            " The shared opening already contained a point inside "
            "the band, so all three searches show the same "
            "evaluations-to-band count and the to-band comparison "
            "is uninformative for this run; no to-band win is "
            "claimed. GP/EI found the lowest trajectory-averaged "
            "energy of the three searches."
            if opening_in_band else ""
        )
        parts.append(f"""
<p>Noisy optimizer run (recorded in <code>results/noisy_run.json</code>):
the J optimization at N = {ncfg['n']} with the objective replaced by
the trajectory-averaged final energy ({ncfg['n_trajectories']}
trajectories per evaluation, dephasing {ncfg['p_dephase']},
depolarizing {ncfg['p_depolarize']} per site per step). Noisy grid
optimum {nz['grid_optimum']['final_energy']:.4f}, band
{nz['band_energy']:.4f}. GP/EI reached the band in
{_to_band(nz['gp_evaluations_to_band'])} evaluations, random search
in {_to_band(nz['random_evaluations_to_band'])}.{band_note} GP/EI
best {nz['gp_best_energy']:.4f}, random best
{nz['random_best_energy']:.4f}. Shuffled-history GP best
{nz['shuffled_best_energy']:.4f} (to band:
{_to_band(nz['shuffled_evaluations_to_band'])}); constant-objective
max EI {nz['constant_objective_max_ei']:.2e}; random-J mean
{nz['random_j_mean_energy']:.4f} over 5 draws.</p>
""")

    aer_ver = _load("aer_verification.json")
    if aer_ver is not None:
        rows = []
        for rec in aer_ver["points"]:
            rows.append(
                f"<tr><td>{rec['point']['j_multiplier']}</td>"
                f"<td>{rec['point']['h_field']}</td>"
                f"<td>{rec['aer_energy']:.4f}</td>"
                f"<td>{rec['tebd_energy']:.4f}</td>"
                f"<td>{rec['exact_energy']:.4f}</td>"
                f"<td>{rec['aer_vs_tebd_abs_diff']:.2e}</td></tr>"
            )
        parts.append(f"""
<h2>v2: Qiskit backend (Aer)</h2>
<p>The same evolution built as a Qiskit circuit and run on the
local Aer statevector simulator (recorded in
<code>results/aer_verification.json</code>, N =
{aer_ver['common']['n']}). Bars stated before the run: Aer against
TEBD within {aer_ver['bars']['aer_vs_tebd']}, Aer against exact
diagonalization within {aer_ver['bars']['aer_vs_exact']}. All checks
passed: {'yes' if aer_ver['passed'] else 'no'}.</p>
<table>
<tr><th>J multiplier</th><th>h</th><th>Aer energy</th>
<th>TEBD energy</th><th>Exact energy</th><th>|Aer - TEBD|</th></tr>
{''.join(rows)}
</table>
<p>Hardware: the IBM Quantum submission path is in code
(measurement circuits, counts-based energy estimator, least-busy
backend selection, token read from an environment variable), with
a ready job configuration at <code>configs/hardware_job.json</code>.
The path has run on real hardware since the v2.0.0 release; see
the hardware run section below.</p>

<h2>Hardware run (Nov 30, 2026)</h2>
<p>Job <code>dc71jkds2omc738iqfl0</code> ran on
<strong>ibm_marrakesh</strong> through
<code>scripts/run_hardware_job.py</code> (N = 5, 1024 shots per
basis circuit) and completed: 3 s of QPU time, 0.04 RUs. The run
record is <code>results/hardware_run.json</code> in the repo.
Measured energy of the target Hamiltonian from the hardware
counts: <strong>-0.6914</strong> (bootstrap standard error
0.089), against a noiseless -5.4217 for the identical circuit
(Aer sampling of the same circuits at the same shots: -5.3008,
which validates the measurement chain). The gap is device
noise: the circuit transpiles to depth 665 with 265 two-qubit
gates on ibm_marrakesh and retains about 13 percent of the
ideal signal. The run proves execution on hardware; it does
not claim the hardware energy agrees with the noiseless value
at this circuit depth.</p>
<p><img src="images/ibm-hardware-job-detail.png"
alt="IBM Quantum job detail for dc71jkds2omc738iqfl0 on ibm_marrakesh, status Completed"
style="max-width:100%"></p>
<p><img src="images/ibm-hardware-workloads.png"
alt="IBM Quantum workloads list showing the completed job on ibm_marrakesh"
style="max-width:100%"></p>
<p><img src="images/ibm-hardware-job-results.png"
alt="IBM Quantum job results histogram, output for register meas, 1024 shots"
style="max-width:100%"></p>

<h2>Hardware convergence (v2.1, Nov 30, 2026)</h2>
<p>The v2.1 campaign asked the question the first run left
open: with error mitigation, does the hardware estimate agree
with the exact energy of the same circuit? The bar was stated
before the run: |E_mitigated - E_exact| &lt;= max(3 sigma,
0.05 x |E_exact|), with sigma &lt;= 0.05 x |E_exact| as a
precision clause. The method: native RZZ circuits with a
nearest-neighbor GHZ preparation, local gate folding at noise
scales 1, 2, 3, per-term exponential extrapolation to zero
noise, and per-term readout calibration from GHZ and all-plus
circuits with exactly known expectations. The estimator was
frozen by a simulation gate on independent data before any
hardware submission.</p>
<p>Job <code>dc7354uq4uuc73acfsv0</code> ran on
<strong>ibm_kingston</strong> through
<code>scripts/run_convergence_campaign.py</code> (one job, 10
circuits, 8192 shots each; 25 s of QPU time, 0.41 RUs) and
completed. Raw scale-1 hardware energy: -4.3562. Mitigated
energy: <strong>-5.3963</strong> (bootstrap standard error
0.0757) against the exact -5.4267 for the identical native
circuit: an absolute error of 0.0304 against a bar of 0.2713.
<strong>The bar passed as measured.</strong> The folding
witness (GHZ retention across scales) confirms the folded
circuits kept their amplified gate counts on the device
(transpiled two-qubit counts 84 / 168 / 252 across scales 1 /
2 / 3). The full record is
<code>results/hardware_convergence_run.json</code>; the
simulation gate record is
<code>results/hardware_convergence_validation.json</code>.</p>
<p><img src="images/ibm-convergence-job-detail.png"
alt="IBM Quantum job detail for dc7354uq4uuc73acfsv0 on ibm_kingston, status Completed"
style="max-width:100%"></p>
<p><img src="images/ibm-convergence-job-results.png"
alt="IBM Quantum job results for the convergence campaign on ibm_kingston"
style="max-width:100%"></p>
""")

    loop1 = _load("hardware_loop_campaign.json")
    loop2 = _load("hardware_loop_campaign_replication.json")
    if loop1 is not None and loop2 is not None:
        s1, s2 = loop1["scoring"], loop2["scoring"]
        r1, r2 = loop1["recommendation"], loop2["recommendation"]
        parts.append(f"""
<h2>Hardware-in-the-loop optimization (v2.2, Dec 1, 2026)</h2>
<p>v2.2 closes the loop on the device: the GP/EI optimizer
itself runs against hardware. Each candidate point (J
multiplier in [0.2, 3.0], h in [0.1, 1.0]) for the N = 5
chain is evaluated by the frozen v2.1 mitigated hardware
evaluator (8192 shots per circuit), and the objective is the
expectation of the fixed target Hamiltonian H(1.0, 1.0). The
dense-grid exact optimum is {s1['grid_optimum_exact_energy']:.4f}
at (2.02, 1.0). Bars stated before the campaigns: bar 1,
every evaluation within max(3 sigma, 0.05 x |E_exact|) of
exact with sigma &lt;= max(0.05 x |E_exact|, 0.15); bar 2,
the recommended point's exact energy within 0.15 of the grid
optimum. The cleared design (Amendment 8, the ninth design
tested; the full lineage is in the README) runs 3 fixed
openings, 3 EI-guided evaluations, replication of the top 2
points, a posterior-mean recommendation, 1 confirmation, and
a 2-retry precision reserve, at most 11 evaluations and
4.51 RUs per campaign.</p>
<p>Campaign 1 (recorded in
<code>results/hardware_loop_campaign.json</code>): 9
evaluations on <strong>ibm_kingston</strong>,
{s1['total_ru_usage']:.6f} RUs. Bar 2 passed: recommendation
(2.125, 1.0), exact energy
<strong>{s1['recommended_exact_energy']:.4f}</strong>, gap
{s1['bar2']['gap']:.4f}; the confirmation measured
{r1['confirmation_mitigated_energy']:.4f}, 0.0037 from exact.
Bar 1: 8 of 9; the sole miss is the EI point (2.58, 1.0),
accuracy error 0.2872 against a bar of 0.2517, so campaign
1's gate failed as measured on that one evaluation.</p>
<p>Replication campaign (recorded in
<code>results/hardware_loop_campaign_replication.json</code>):
an independent closed-loop run of the same design, 9
evaluations on <strong>ibm_kingston</strong>,
{s2['total_ru_usage']:.6f} RUs. The gate passed on both
bars: bar 1, 9 of 9; bar 2, recommendation (1.915, 1.0),
exact energy
<strong>{s2['recommended_exact_energy']:.4f}</strong>, gap
{s2['bar2']['gap']:.4f}. The (2.58, 1.0) point passed with
margin (error 0.1122 against the 0.2517 bar). Combined
across both campaigns: bar 1, 17 of 18; bar 2 passed twice,
with recommendations at J 2.125 and J 1.915 bracketing the
grid optimum at J 2.02, both at h = 1.0; total spend
7.31007 RUs. No quantum advantage is claimed; the claim is a
working hardware-in-the-loop optimization with a pre-stated,
honestly scored gate record.</p>
<p><img src="images/ibm-v22-campaign1-confirmation.png"
alt="IBM Quantum confirmation job dc77ildhdvas73btjoag for campaign 1 on ibm_kingston, status Completed"
style="max-width:100%"></p>
<p><img src="images/ibm-v22-replication-confirmation.png"
alt="IBM Quantum confirmation job dc77r62nj2vs73dnvpag for the replication campaign on ibm_kingston, status Completed"
style="max-width:100%"></p>
""")
    return "\n".join(parts)


def main():
    with open(ROOT / "results" / "headline_run.json") as f:
        results = json.load(f)
    config = results["config"]
    params = (
        f"N = {config['n']}, bond dimension {config['chi_max']}, "
        f"evolution time {config['total_time']}, time step {config['dt']}, "
        f"h = {config['h_field']}, J multiplier bounds "
        f"[{config['bounds'][0]}, {config['bounds'][1]}], "
        f"budget {config['budget']} evaluations "
        f"({config['n_init']} random + {config['budget'] - config['n_init']} EI-guided), "
        f"seed {config['seed']}"
    )

    # Figure 1: GP predictive landscape with uncertainty band.
    gp_history = results["gp_history"]
    xs = np.array([h["j_multiplier"] for h in gp_history])
    ys = np.array([h["final_energy"] for h in gp_history])
    gp = GaussianProcess().fit(xs, ys)
    grid_x = np.linspace(config["bounds"][0], config["bounds"][1], 200)
    mu, sigma = gp.predict(grid_x)
    grid = results["grid"]
    fig1 = line_chart(
        680, 380,
        [
            {"xs": list(grid_x), "ys": list(mu),
             "ys_hi": list(mu + 2 * sigma), "ys_lo": list(mu - 2 * sigma),
             "color": "#1f77b4", "label": "GP mean +/- 2 sigma", "kind": "band"},
            {"xs": [g["j_multiplier"] for g in grid],
             "ys": [g["final_energy"] for g in grid],
             "color": "#2ca02c", "label": "TEBD grid reference", "kind": "line",
             "dash": "5,4"},
            {"xs": list(xs), "ys": list(ys),
             "color": "#d62728", "label": "Evaluated points", "kind": "points"},
        ],
        "J multiplier", "Final energy", "GP landscape over the J multiplier",
    )

    # Figure 2: best energy so far against iteration, GP vs random.
    def best_so_far(history):
        best = np.inf
        out = []
        for h in history:
            best = min(best, h["final_energy"])
            out.append(best)
        return out

    iters = list(range(1, config["budget"] + 1))
    gp_best = best_so_far(gp_history)
    rand_best = best_so_far(results["random_history"])
    opt = results["grid_optimum"]["final_energy"]
    band = results["band_energy"]
    fig2 = line_chart(
        680, 380,
        [
            {"xs": iters, "ys": gp_best, "color": "#1f77b4",
             "label": "GP/EI best so far", "kind": "line"},
            {"xs": iters, "ys": rand_best, "color": "#ff7f0e",
             "label": "Random search best so far", "kind": "line"},
            {"xs": iters, "ys": [opt] * len(iters), "color": "#2ca02c",
             "label": "Grid optimum", "kind": "line", "dash": "5,4"},
            {"xs": iters, "ys": [band] * len(iters), "color": "#999999",
             "label": "Band (optimum + 0.005)", "kind": "line", "dash": "2,3"},
        ],
        "Evaluation", "Best final energy so far",
        "Convergence: GP/EI against random search",
        x_ticks=list(range(0, config["budget"] + 1, 5)),
    )

    # Figure 3: entanglement entropy trace of the GP/EI run.
    trace = results["entropy_trace"]
    fig3 = line_chart(
        680, 380,
        [
            {"xs": [t["evaluation"] for t in trace],
             "ys": [t["entanglement_entropy"] for t in trace],
             "color": "#9467bd", "label": "Entropy at each evaluation",
             "kind": "line"},
            {"xs": [t["evaluation"] for t in trace],
             "ys": [t["entanglement_entropy"] for t in trace],
             "color": "#9467bd", "label": None, "kind": "points"},
        ],
        "Evaluation", "Entanglement entropy (nats)",
        "Entanglement entropy trace (GP/EI run)",
        x_ticks=list(range(0, config["budget"] + 1, 5)),
    )

    gp_to_band = results["gp_evaluations_to_band"]
    rand_to_band = results["random_evaluations_to_band"]
    random_j_mean = results.get("random_j_mean_energy")
    random_j_mean_text = (
        f"{random_j_mean:.4f}" if random_j_mean is not None else "not recorded"
    )

    v2_html = build_v2_sections()
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MPS/TEBD Bayesian Quantum Control: recorded run</title>
<style>
body {{ font-family: sans-serif; max-width: 760px; margin: 0 auto;
  padding: 24px; color: #222; line-height: 1.5; }}
h1 {{ font-size: 24px; }} h2 {{ font-size: 19px; margin-top: 32px; }}
figure {{ margin: 24px 0; }} figcaption {{ font-size: 13px; color: #555; }}
code {{ background: #f4f4f4; padding: 1px 4px; }}
.params {{ background: #f4f4f4; padding: 12px; font-size: 14px; }}
table {{ border-collapse: collapse; }}
td, th {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
</style>
</head>
<body>
<h1>MPS/TEBD Bayesian Quantum Control: recorded run</h1>
<p>A classical simulation of a quantum system. An MPS/TEBD simulator
of a 1D transverse-field Ising spin chain, closed in a Gaussian
Process / Expected Improvement loop that tunes the J-coupling
multiplier to minimize the final energy of the time-evolved state.
Every figure below comes from the recorded run in
<code>results/headline_run.json</code>; nothing here is illustrative.
The v2 sections further down come from their own recorded runs,
named in each section.</p>

<h2>Run parameters</h2>
<p class="params">{params}</p>
<p>The state starts as a GHZ state and evolves under H(J) with
J = multiplier x J0. The reported final energy is measured against the
fixed target Hamiltonian H(J0). The grid reference is a
{config['grid_size']}-point TEBD scan over the same bounds.</p>

<h2>Headline numbers</h2>
<table>
<tr><th>Measure</th><th>Value</th></tr>
<tr><td>Grid optimum</td><td>J = {results['grid_optimum']['j_multiplier']:.2f}, final energy {results['grid_optimum']['final_energy']:.4f}</td></tr>
<tr><td>GP/EI best energy</td><td>{results['gp_best_energy']:.4f}</td></tr>
<tr><td>GP/EI evaluations to band</td><td>{gp_to_band if gp_to_band is not None else 'never within budget'}</td></tr>
<tr><td>Random-search best energy</td><td>{results['random_best_energy']:.4f}</td></tr>
<tr><td>Random-search evaluations to band</td><td>{rand_to_band if rand_to_band is not None else 'never within budget'}</td></tr>
<tr><td>Shuffled-history GP best energy</td><td>{results['shuffled_best_energy']:.4f} (control: energies permuted before GP training; whether it reached the band on this seed is stated in REPRODUCING.md)</td></tr>
<tr><td>Constant-objective max EI</td><td>{results['constant_objective_max_ei']:.2e} (control: near zero, no false convergence claim)</td></tr>
<tr><td>Random-J best energy</td><td>{results['random_j_best_energy']:.4f} (mean {random_j_mean_text} over 5 draws; control: random J does not minimize energy)</td></tr>
</table>

<h2>Figure 1: GP predictive landscape</h2>
<figure>{fig1}
<figcaption>Run parameters: {params}. The GP is refit on the 25
evaluated (J, energy) points of the recorded run; the band is the GP
mean plus/minus two standard deviations. The dashed line is the
29-point TEBD grid reference.</figcaption></figure>

<h2>Figure 2: Convergence against random search</h2>
<figure>{fig2}
<figcaption>Run parameters: {params}. Best final energy found so far
at each evaluation, GP/EI against a random search over the same budget
and bounds, sharing the same 5-point random opening. The band is the
grid optimum plus 0.005.</figcaption></figure>

<h2>Figure 3: Entanglement entropy trace</h2>
<figure>{fig3}
<figcaption>Run parameters: {params}. Entanglement entropy across the
central bipartition of the time-evolved state at each GP/EI
evaluation.</figcaption></figure>

{v2_html}
<h2>What this is not</h2>
<p>Not a quantum computer program: it runs on a classical machine and
simulates a quantum system, and no quantum speedup is claimed. Two
executions on quantum hardware have happened (see the hardware
sections above): the first proves execution, with an energy
dominated by device noise at that circuit depth; the second, with
error mitigation, converged to the exact energy of its circuit
within the pre-stated bar. Neither run claims a quantum advantage;
the system size (N = 5) is exactly simulable classically, which is
what makes the convergence check possible. The optimizer minimizes
one objective (final energy); entanglement entropy is a diagnostic,
not a second objective, and there is no multi-objective claim.</p>

<p>Reproduce this run: <code>python -m
mps_tebd_bayesian_quantum_control reproduce --config configs/headline.json
--results results/headline_run.json</code>. Source:
<a href="https://github.com/Frozen-In-Flames/mps-tebd-bayesian-quantum-control">Frozen-In-Flames/mps-tebd-bayesian-quantum-control</a>.
License: Apache-2.0.</p>
</body>
</html>
"""
    out = ROOT / "docs" / "index.html"
    out.write_text(html)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
