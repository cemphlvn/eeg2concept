"""Four ways to write classical features into qubits, simulated exactly."""

import numpy as np


def amplitude_states(features, constant):
    """Write two features into each amplitude and a constant into the last one."""
    features = np.asarray(features, dtype=float)
    amplitudes = features[:, 0::2] + 1j * features[:, 1::2]
    reference = np.full((len(features), 1), constant, dtype=complex)
    states = np.hstack([amplitudes, reference])
    return states / np.linalg.norm(states, axis=1, keepdims=True)


def similarity(states, others):
    """Return the probability of reading only zeros for each pair of states."""
    return np.abs(states.conj() @ others.T) ** 2


def amplitude_phase_kernel(a, b, scale):
    """Use 3 qubits for 14 features: amplitude and phase of each outcome."""
    constant = scale * np.sqrt(a.shape[1])
    return similarity(amplitude_states(a, constant), amplitude_states(b, constant))


def amplitude_kernel(a, b, scale):
    """Use 4 qubits for 14 features: one feature for each outcome."""

    def states(features):
        constant = scale * np.sqrt(features.shape[1]) / np.sqrt(2)
        padded = np.hstack([features, np.full((len(features), 2), constant)])
        return padded / np.linalg.norm(padded, axis=1, keepdims=True)

    return similarity(states(a), states(b))


def angle_kernel(a, b, scale):
    """Use 14 qubits for 14 features: one rotation for each qubit."""
    kernel = np.ones((len(a), len(b)))
    for j in range(a.shape[1]):
        kernel *= np.cos(scale * (a[:, j, None] - b[None, :, j]) / 2) ** 2
    return kernel


def dense_angle_kernel(a, b, scale):
    """Use 7 qubits for 14 features: two rotations for each qubit."""

    def qubit(features, j):
        tilt = np.pi / 2 + scale * features[:, j]
        phase = np.exp(1j * scale * features[:, j + 1])
        return np.column_stack([np.cos(tilt / 2) + 0j, phase * np.sin(tilt / 2)])

    kernel = np.ones((len(a), len(b)))
    for j in range(0, a.shape[1], 2):
        kernel *= similarity(qubit(a, j), qubit(b, j))
    return kernel


def rbf_kernel(a, b, gamma):
    """Return the classical radial basis function kernel."""
    distance = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None] - 2 * a @ b.T
    return np.exp(-gamma * distance)


def sample_shots(probabilities, shots, rng):
    """Replace exact probabilities with shares from a limited number of shots."""
    return rng.binomial(shots, np.clip(probabilities, 0, 1)) / shots
