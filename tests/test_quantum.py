import numpy as np
import pytest
import torch
from qiskit.quantum_info import Statevector

from eeg2concept import circuits, encodings, variational


@pytest.fixture
def states():
    features = np.random.default_rng(0).normal(size=(2, 14))
    return encodings.amplitude_states(features, constant=np.sqrt(14))


def test_states_have_length_one(states):
    assert states.shape == (2, 8)
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1)


def test_circuit_returns_the_similarity(states):
    circuit = circuits.comparison(*states)
    share_of_zeros = abs(Statevector(circuit).data[0]) ** 2
    np.testing.assert_allclose(share_of_zeros, encodings.similarity(states, states)[0, 1])
    assert circuit.num_nonlocal_gates() <= 10


def test_copies_use_separate_qubits(states):
    pair = circuits.feature_map(states[0]), circuits.feature_map(states[1]).inverse()
    lines = [(0, 1, 2), (4, 5, 6)]
    circuit = circuits.side_by_side([pair, pair], lines, n_device_qubits=7)
    links = [
        {circuit.find_bit(qubit).index for qubit in item.qubits}
        for item in circuit.data
        if item.operation.name == "cz"
    ]
    assert circuit.num_clbits == 6
    assert all(any(link <= set(line) for line in lines) for link in links)


@pytest.mark.parametrize(
    "kernel",
    [
        encodings.angle_kernel,
        encodings.dense_angle_kernel,
        encodings.amplitude_kernel,
        encodings.amplitude_phase_kernel,
    ],
)
def test_kernels_are_one_for_equal_features(kernel):
    features = np.random.default_rng(1).normal(size=(5, 14))
    gram = kernel(features, features, 0.5)
    np.testing.assert_allclose(np.diag(gram), 1)
    np.testing.assert_allclose(gram, gram.T, atol=1e-12)


def test_variational_circuit_keeps_probability(states):
    angles = torch.zeros(variational.N_PARAMETERS)
    states = torch.tensor(states, dtype=torch.complex64)
    expected = (states.abs() ** 2)[:, 4:].sum(dim=1)
    torch.testing.assert_close(variational.probability_of_yes(states, angles), expected)
