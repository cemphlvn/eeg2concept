"""Run the decoder on an IBM quantum processor."""

import argparse
import json
import time

import numpy as np

from eeg2concept import config, dataset, hardware, runs
from eeg2concept.circuits import feature_map, side_by_side
from eeg2concept.decoder import Decoder

SECONDS_PER_CIRCUIT = 170 / 1040
CIRCUITS_PER_JOB = 350


def build_circuits(model, responses, lines, n_device_qubits):
    """Return one circuit for each group of responses, category and prototype side."""
    states = model.classifier.encode(model.reducer.transform(responses))
    forward = [feature_map(state) for state in states]
    sides = zip(model.classifier.prototypes, model.classifier.anti_prototypes, strict=True)
    backward = [feature_map(state).inverse() for pair in sides for state in pair]
    return [
        side_by_side([(f, b) for f in forward[k : k + len(lines)]], lines, n_device_qubits)
        for k in range(0, len(forward), len(lines))
        for b in backward
    ]


def send(circuits, backend, jobs_file):
    """Send the circuits in a few jobs and store each job number at once."""
    sampler, jobs = hardware.make_sampler(backend), []
    translated = hardware.to_device(circuits, backend)
    for k in range(0, len(translated), CIRCUITS_PER_JOB):
        jobs.append(sampler.run(translated[k : k + CIRCUITS_PER_JOB]).job_id())
        record = {
            "backend": backend.name,
            "sent": time.strftime("%Y-%m-%d %H:%M:%S"),
            "jobs": jobs,
        }
        jobs_file.write_text(json.dumps(record, indent=1))
    print(f"{len(jobs)} jobs sent: {jobs_file}")


def fetch(service, jobs_file, n_responses, n_categories):
    """Read the counts and return the measured similarities."""
    jobs = [service.job(job) for job in json.loads(jobs_file.read_text())["jobs"]]
    results = [result for job in jobs for result in job.result()]
    measured = np.empty((n_responses, n_categories, 2))
    for k, result in enumerate(results):
        group, circuit = divmod(k, 2 * n_categories)
        category, side = divmod(circuit, 2)
        first = group * config.N_COPIES
        for copy in range(min(config.N_COPIES, n_responses - first)):
            measured[first + copy, category, side] = hardware.share_of_zeros(result, copy)
    return measured


def main():
    """Plan, send or fetch one run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "send", "fetch"))
    parser.add_argument("run", choices=runs.RUNS)
    parser.add_argument("--instance", help="name of your IBM Quantum instance")
    parser.add_argument("--backend", default=config.BACKEND)
    parser.add_argument("--new-lines", action="store_true", help="choose the qubits again")
    args = parser.parse_args()

    run = runs.RUNS[args.run]
    rows, model = run.selected_rows(), Decoder.load(run.model_path)
    n_circuits = -(-len(rows) // config.N_COPIES) * 2 * len(model.categories)
    print(f"{len(rows)} responses, {n_circuits} circuits, {config.SHOTS} shots for each circuit")
    print(f"estimated processor time: {n_circuits * SECONDS_PER_CIRCUIT:.0f} s")
    if args.action == "plan":
        return

    service = hardware.connect(args.instance)
    jobs_file = runs.FOLDER / f"{args.run}_jobs.json"
    if args.action == "fetch":
        measured = fetch(service, jobs_file, len(rows), len(model.categories))
        np.savez_compressed(runs.FOLDER / f"{args.run}.npz", measured=measured)
        return
    if jobs_file.exists():
        raise SystemExit(f"{jobs_file} exists. Move it before you send a new run.")
    backend = service.backend(args.backend)
    lines = hardware.choose_lines(backend, config.N_COPIES) if args.new_lines else runs.load_lines()
    responses = dataset.Responses.load().features[rows]
    send(build_circuits(model, responses, lines, backend.num_qubits), backend, jobs_file)


if __name__ == "__main__":
    main()
