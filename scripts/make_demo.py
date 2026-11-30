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
<code>results/headline_run.json</code>; nothing here is illustrative.</p>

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

<h2>What this is not</h2>
<p>Not a quantum computer program: it runs on a classical machine and
simulates a quantum system, and no quantum speedup is claimed. Not a
hardware interface: there is no execution on quantum hardware. One
scalar parameter is optimized against one objective, with no noise
channels and no multi-objective claim.</p>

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
