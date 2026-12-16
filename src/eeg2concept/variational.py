"""A variational quantum classifier on three qubits, simulated exactly."""

import math

import torch

N_QUBITS = 3
N_LAYERS = 2
N_PARAMETERS = (N_LAYERS + 1) * N_QUBITS * 2
INITIAL_SPREAD = 0.1


def apply_gate(states, gate, qubit):
    """Apply a one-qubit gate to a batch of states."""
    shape = states.shape
    states = states.reshape(len(states), 2**qubit, 2, -1)
    return torch.einsum("ij,bajc->baic", gate, states).reshape(shape)


def rotation(tilt, phase):
    """Return an RY gate followed by an RZ gate."""
    cos, sin = torch.cos(tilt / 2), torch.sin(tilt / 2)
    turn = torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])])
    half = torch.polar(torch.ones(()), phase / 2)
    return torch.stack([half.conj(), half])[:, None] * turn


def ring_of_links():
    """Return the signs of the CZ gates between all pairs of the three qubits."""
    bits = [[(i >> (N_QUBITS - 1 - q)) & 1 for q in range(N_QUBITS)] for i in range(2**N_QUBITS)]
    return torch.tensor([(-1.0) ** (a * b + b * c + c * a) for a, b, c in bits])


def probability_of_yes(states, angles):
    """Return the probability that the first qubit reads 1."""
    angles = angles.reshape(N_LAYERS + 1, N_QUBITS, 2)
    for layer, layer_angles in enumerate(angles):
        for qubit, (tilt, phase) in enumerate(layer_angles):
            states = apply_gate(states, rotation(tilt, phase), qubit)
        if layer < N_LAYERS:
            states = states * ring_of_links()
    return (states.abs() ** 2)[:, 2 ** (N_QUBITS - 1) :].sum(dim=1)


def train(states, answers, learning_rate, shots, seed, n_steps=300, batch_size=32):
    """Train with SPSA, the method for a real device: two loss values for each step."""
    generator = torch.Generator().manual_seed(seed)
    angles = INITIAL_SPREAD * torch.randn(N_PARAMETERS, generator=generator)

    def measured_loss(trial, rows):
        exact = probability_of_yes(states[rows], trial).clamp(0, 1)
        counts = torch.binomial(torch.full_like(exact, float(shots)), exact, generator=generator)
        return ((counts / shots - answers[rows]) ** 2).mean()

    warm_up = 0.1 * n_steps
    for step in range(n_steps):
        rate = learning_rate * ((1 + warm_up) / (step + 1 + warm_up)) ** 0.602
        nudge = 0.2 / math.pow(step + 1, 0.101)
        direction = torch.randint(0, 2, (N_PARAMETERS,), generator=generator) * 2.0 - 1
        rows = torch.randperm(len(states), generator=generator)[:batch_size]
        plus = measured_loss(angles + nudge * direction, rows)
        minus = measured_loss(angles - nudge * direction, rows)
        angles = angles - rate * (plus - minus) / (2 * nudge) * direction
    return angles
