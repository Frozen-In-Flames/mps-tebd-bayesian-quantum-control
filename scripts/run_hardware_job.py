"""Run the ready IBM Quantum hardware job (one command).

    IBM_QUANTUM_TOKEN=<token> python scripts/run_hardware_job.py \
        [--config configs/hardware_job.json] [--out results/hardware_run.json]

Reads configs/hardware_job.json (small N GHZ + TFIM circuit,
1024 shots per basis circuit, least-busy backend), submits the
two measurement circuits through the package's hardware path,
waits for the result, estimates the target-Hamiltonian energy
from the counts, and prints it (and writes it when --out is
given). The token comes from the IBM_QUANTUM_TOKEN environment
variable and is never stored in the repo, the config, or the
output.

First real run: Nov 30, 2026, job dc71jkds2omc738iqfl0 on
ibm_marrakesh, recorded in results/hardware_run.json. That run
exposed a result-parsing defect (the runner assumed a counts
register named "c"; SamplerV2 returns "meas"), fixed by reading
counts through counts_from_pub_result. The v2.0.0 release itself
claimed no hardware execution; this record postdates it.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mps_tebd_bayesian_quantum_control.qiskit_backend import (  # noqa: E402
    TOKEN_ENV_VAR,
    counts_from_pub_result,
    estimate_energy_from_counts,
)

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "hardware_job.json")
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    # Imported here so --help and the no-token refusal do not need
    # the ibm extra until a submission is actually attempted.
    from mps_tebd_bayesian_quantum_control.qiskit_backend import (
        submit_hardware_job,
    )
    from qiskit_ibm_runtime import QiskitRuntimeService

    import os

    token = os.environ.get(TOKEN_ENV_VAR)
    if not token:
        print(
            f"refusing to submit: {TOKEN_ENV_VAR} is not set. "
            "Provide the IBM Quantum token through the environment; "
            "it is never stored in the repo or a config file."
        )
        return 2
    with open(args.config) as f:
        config = json.load(f)

    job_id = submit_hardware_job(config, token=token)
    print(f"submitted job {job_id}; waiting for the result...")
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform", token=token
    )
    job = service.job(job_id)
    result = job.result()
    counts_z = counts_from_pub_result(result[0])
    counts_x = counts_from_pub_result(result[1])
    energy = estimate_energy_from_counts(
        counts_z, counts_x, int(config["n"]),
        config["target_j_multiplier"] * config.get("j0", 1.0),
        config["target_h_field"],
    )
    record = {
        "config": config,
        "job_id": job_id,
        "backend": str(job.backend()),
        "estimated_energy": energy,
    }
    print(json.dumps(record, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(record, f, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
