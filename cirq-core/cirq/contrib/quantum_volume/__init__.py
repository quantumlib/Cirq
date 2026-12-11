# Copyright 2019 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utilities for running the Quantum Volume benchmark on devices.

Quantum Volume (Cross et al., https://arxiv.org/abs/1811.12926) is a
hardware-agnostic benchmark that measures the largest square random circuit of
width `m` qubits and depth `m` layers that a quantum device can execute
reliably, yielding a quantum volume of `2**m`.

The benchmark proceeds in four stages:

*   Generate random model circuits consisting of layers of random qubit
    permutations followed by Haar-random SU(4) two-qubit gates
    (`generate_model_circuit`).

*   Classically simulate each model circuit to compute its heavy output set—the
    computational-basis bitstrings whose ideal probability exceeds the median
    (`compute_heavy_set`).

*   Route and optionally compile each model circuit onto a target device
    connectivity graph (`compile_circuit`), optionally adding parity-check
    ancillas for readout error detection.

*   Execute each compiled circuit on a `cirq.Sampler` and measure the fraction
    of sampled bitstrings that fall in the heavy set (`sample_heavy_set`).

The high-level entry point `calculate_quantum_volume` orchestrates these four
stages for a fixed `(num_qubits, depth)` and returns a list of
`QuantumVolumeResult` objects. Determining whether a given circuit size passes
the benchmark (mean heavy output probability exceeding 2/3 with sufficient
statistical confidence) and sweeping over sizes to find the maximum passing `m`
is left to the caller.

Key components of this module include:

*   `calculate_quantum_volume`: Runs the end-to-end trial pipeline for a given
    `(num_qubits, depth)` across one or more samplers and returns a flat list
    of `QuantumVolumeResult` objects.

*   `generate_model_circuit`: Builds a measurement-free Quantum Volume model
    circuit of two-qubit `cirq.MatrixGate` operations on `cirq.LineQubit`s.

*   `compute_heavy_set`: Simulates a model circuit with `cirq.Simulator` and
    returns its heavy output bitstrings as big-endian integers.

*   `compile_circuit`: Routes a model circuit onto a `networkx.Graph` device
    topology (for example, built with `cirq.contrib.routing.get_grid_device_graph`
    or `cirq.contrib.routing.gridqubits_to_graph_device`) across multiple
    attempts, unrolls routing permutation gates into swap gates, and applies an
    optional gate-set compiler (such as
    `lambda c: cirq.optimize_for_target_gateset(c, gateset=cirq.CZTargetGateset())`).

*   `sample_heavy_set`: Appends measurements in logical-qubit order, runs a
    compiled circuit on a `cirq.Sampler`, applies parity post-selection when
    enabled, and returns the empirical heavy output probability.

*   `CompilationResult`: Dataclass bundling a compiled `cirq.Circuit`, its
    final physical-to-logical qubit `mapping`, and its logical `parity_map`.

*   `QuantumVolumeResult`: JSON-serializable dataclass storing a single trial's
    `model_circuit`, `heavy_set`, `compiled_circuit`, and empirical
    `sampler_result`.

Example:

>>> import numpy as np
>>> import cirq
>>> from cirq.contrib import quantum_volume, routing
>>> rng = np.random.default_rng(0)
>>> model_circuit = quantum_volume.generate_model_circuit(4, 4, random_state=rng)
>>> heavy_set = quantum_volume.compute_heavy_set(model_circuit)
>>> device_graph = routing.get_grid_device_graph(2, 2)
>>> compiled = quantum_volume.compile_circuit(
...     model_circuit, device_graph=device_graph, routing_attempts=2
... )
>>> prob = quantum_volume.sample_heavy_set(
...     compiled, heavy_set, repetitions=200, sampler=cirq.Simulator(seed=0)
... )
Dropping 0 measurements
>>> prob > 2 / 3
True
"""

from cirq.contrib.quantum_volume.quantum_volume import (
    generate_model_circuit as generate_model_circuit,
    compute_heavy_set as compute_heavy_set,
    sample_heavy_set as sample_heavy_set,
    compile_circuit as compile_circuit,
    calculate_quantum_volume as calculate_quantum_volume,
    QuantumVolumeResult as QuantumVolumeResult,
    CompilationResult as CompilationResult,
)
