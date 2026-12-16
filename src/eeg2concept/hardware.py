"""Access to IBM Quantum: placement, jobs and counts."""

import itertools
import os

import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from . import config

N_TWIRLS = 32
FIRST_LINK_GATES, SECOND_LINK_GATES = 4, 6
BROKEN_GATE_ERROR = 0.5
MAX_ERROR = 0.99
SOLVER_SECONDS = 40


def connect(instance):
    """Open the IBM Quantum service with the key in QISKIT_IBM_TOKEN."""
    from qiskit_ibm_runtime import QiskitRuntimeService  # noqa: PLC0415

    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise RuntimeError("Set QISKIT_IBM_TOKEN first. See .env.example.")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)


def make_sampler(backend):
    """Return a sampler with dynamical decoupling and gate twirling."""
    from qiskit_ibm_runtime import SamplerV2  # noqa: PLC0415

    sampler = SamplerV2(mode=backend)
    options = sampler.options
    options.default_shots = config.SHOTS
    options.dynamical_decoupling.enable = True
    options.dynamical_decoupling.sequence_type = "XY4"
    options.twirling.enable_gates = True
    options.twirling.num_randomizations = N_TWIRLS
    options.twirling.shots_per_randomization = config.SHOTS // N_TWIRLS
    return sampler


def to_device(circuits, backend):
    """Translate the circuits and keep every qubit in its place."""
    manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1,
        initial_layout=list(range(backend.num_qubits)),
        seed_transpiler=0,
    )
    return manager.run(circuits)


def share_of_zeros(result, copy):
    """Return the share of 000 of one comparison."""
    counts = getattr(result.data, f"c{copy}").get_counts()
    return counts.get("000", 0) / sum(counts.values())


def choose_lines(backend, n_lines):
    """Choose separate lines of three qubits with the lowest expected error."""
    target = backend.target
    links = {tuple(sorted(pair)): error_of(item) for pair, item in target["cz"].items()}
    qubits = range(backend.num_qubits)
    readout = [error_of(target["measure"][(q,)]) for q in qubits]
    neighbours = {q: [a + b - q for a, b in links if q in (a, b)] for q in qubits}

    def log_survival(line):
        first, middle, last = line
        errors = [links[tuple(sorted((first, middle)))]] * FIRST_LINK_GATES
        errors += [links[tuple(sorted((middle, last)))]] * SECOND_LINK_GATES
        errors += [readout[q] for q in line]
        return np.log1p(-np.minimum(errors, MAX_ERROR)).sum()

    def works(line):
        pairs = (line[:2], line[1:])
        return max(links[tuple(sorted(pair))] for pair in pairs) < BROKEN_GATE_ERROR

    candidates = [
        max(((a, q, b), (b, q, a)), key=log_survival)
        for q in neighbours
        for a, b in itertools.combinations(neighbours[q], 2)
        if works((a, q, b))
    ]
    costs = [-log_survival(line) for line in candidates]
    return [candidates[k] for k in pack(candidates, list(links), costs, n_lines)]


def error_of(properties):
    """Return the reported error, or 1 if the device reports none."""
    return 1.0 if properties is None or properties.error is None else properties.error


def pack(lines, links, costs, n_lines):
    """Solve the packing problem: no shared qubit and no link between two lines."""
    touches = lil_matrix((len(links), len(lines)))
    for row, (a, b) in enumerate(links):
        touches[row, [k for k, line in enumerate(lines) if a in line or b in line]] = 1
    solution = milp(
        costs,
        constraints=[
            LinearConstraint(touches.tocsr(), -np.inf, 1),
            LinearConstraint(np.ones((1, len(lines))), n_lines, n_lines),
        ],
        integrality=1,
        bounds=Bounds(0, 1),
        options={"time_limit": SOLVER_SECONDS},
    )
    if solution.x is None:
        raise RuntimeError("The device has no room for this number of lines.")
    return np.flatnonzero(solution.x > 0.5)
