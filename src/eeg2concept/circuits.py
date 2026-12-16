"""Circuits that compare two responses on three qubits in a line."""

import itertools

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import Isometry, StatePreparation
from qiskit.quantum_info import Statevector

N_QUBITS = 3
NATIVE_GATES = ["cz", "rz", "sx", "x"]
LINE = [[0, 1], [1, 0], [1, 2], [2, 1]]
TOLERANCE = 1e-9


def feature_map(state):
    """Return the circuit with the fewest two-qubit gates that prepares a state."""
    best = None
    for order in itertools.permutations(range(N_QUBITS)):
        reordered = state.reshape(2, 2, 2).transpose(order).reshape(-1)
        isometry = Isometry(reordered.reshape(-1, 1), 0, 0)
        for gate in (StatePreparation(reordered), isometry):
            circuit = route(gate)
            fidelity = abs(np.vdot(state, Statevector(circuit).data)) ** 2
            if fidelity < 1 - TOLERANCE:
                continue
            if best is None or circuit.num_nonlocal_gates() < best.num_nonlocal_gates():
                best = circuit
    if best is None:
        raise ValueError("No circuit prepares this state.")
    return best


def route(gate):
    """Translate a gate to native gates and drop the final qubit permutation."""
    circuit = QuantumCircuit(N_QUBITS)
    circuit.append(gate, range(N_QUBITS))
    routed = transpile(
        circuit,
        basis_gates=NATIVE_GATES,
        coupling_map=LINE,
        optimization_level=3,
        seed_transpiler=0,
    )
    plain = QuantumCircuit(N_QUBITS)
    for item in routed.data:
        plain.append(item.operation, [routed.find_bit(qubit).index for qubit in item.qubits])
    return plain


def comparison(state, other):
    """Return the circuit whose share of 000 is the similarity of two states."""
    circuit = feature_map(state)
    circuit.barrier()
    return circuit.compose(feature_map(other).inverse())


def side_by_side(pairs, lines, n_device_qubits):
    """Place one comparison on each line of device qubits and measure all of them."""
    registers = [ClassicalRegister(N_QUBITS, f"c{copy}") for copy in range(len(pairs))]
    circuit = QuantumCircuit(QuantumRegister(n_device_qubits, "q"), *registers)
    for (forward, backward), line in zip(pairs, lines, strict=False):
        circuit.compose(forward, line, inplace=True)
        circuit.barrier(line)
        circuit.compose(backward, line, inplace=True)
    circuit.barrier([qubit for line in lines[: len(pairs)] for qubit in line])
    for register, line in zip(registers, lines, strict=False):
        circuit.measure(line, register)
    return circuit
