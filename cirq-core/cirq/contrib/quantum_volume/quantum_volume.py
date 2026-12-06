# pylint: disable=wrong-or-nonexistent-copyright-notice
"""Utilities for running the Quantum Volume benchmark.

Implements the circuit generation, heavy-set computation, compilation, and
sampling steps of the Quantum Volume benchmark defined in Cross et al.
(https://arxiv.org/abs/1811.12926).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np

import cirq
import cirq.contrib.routing as ccr

if TYPE_CHECKING:
    import networkx as nx
    import pandas as pd


def generate_model_circuit(
    num_qubits: int, depth: int, *, random_state: cirq.RANDOM_STATE_OR_SEED_LIKE = None
) -> cirq.Circuit:
    """Generates a Quantum Volume model circuit with the given width and depth.

    The circuit draws qubits from `cirq.LineQubit.range(num_qubits)` and
    consists of `depth` layers. In each layer, the qubits are randomly permuted
    and consecutive disjoint pairs receive random two-qubit `cirq.MatrixGate`
    operations sampled from the Haar measure on SU(4). When `num_qubits` is
    odd, one qubit is left idle in each layer; any qubit left idle across all
    layers (always the case when `depth == 1` and `num_qubits` is odd) does not
    appear in `circuit.all_qubits()`.

    Gates are left un-decomposed as `cirq.MatrixGate` instances and no
    measurement gates are appended, so the returned circuit can be simulated
    classically by `compute_heavy_set`. If `num_qubits < 2` or `depth <= 0`, an
    empty `cirq.Circuit` is returned.

    Args:
        num_qubits: The number of qubits in the generated circuit.
        depth: The number of permutation and two-qubit gate layers to generate.
        random_state: A random state or seed (`int`, `np.random.Generator`,
            `np.random.RandomState`, or `None`) used to sample qubit
            permutations and Haar-random SU(4) gates.

    Returns:
        A measurement-free `cirq.Circuit` of two-qubit `cirq.MatrixGate`
        operations on `cirq.LineQubit`s.
    """
    # Setup the circuit and its qubits.
    qubits = cirq.LineQubit.range(num_qubits)
    circuit = cirq.Circuit()
    prng = cirq.value.parse_random_generator(random_state)

    # For each layer.
    for _ in range(depth):
        # Generate uniformly random permutation Pj of [0...n-1]
        perm = prng.permutation(num_qubits)

        # For each consecutive pair in Pj, generate Haar random SU(4)
        # Decompose each SU(4) into CNOT + SU(2) and add to Ci
        for k in range(0, num_qubits - 1, 2):
            permuted_indices = [int(perm[k]), int(perm[k + 1])]
            special_unitary = cirq.testing.random_special_unitary(4, random_state=prng)

            # Convert the decomposed unitary to Cirq operations and add them to
            # the circuit.
            circuit.append(
                cirq.MatrixGate(special_unitary).on(
                    qubits[permuted_indices[0]], qubits[permuted_indices[1]]
                )
            )

    # Don't measure all of the qubits at the end of the circuit because we will
    # need to classically simulate it to compute its heavy set.
    return circuit


def compute_heavy_set(circuit: cirq.Circuit) -> list[int]:
    """Classically computes the heavy output set of a model circuit.

    Simulates `circuit` noiselessly from the all-zeros state using
    `cirq.Simulator` and computes the Born probabilities from the resulting
    state vector. The heavy set consists of all computational-basis bitstrings
    whose ideal probability is strictly greater than the median probability
    across all `2**n` outcomes. Because the comparison is strict, ties at the
    median (such as a uniform distribution) produce fewer than `2**(n - 1)`
    heavy outputs.

    Because exact state-vector simulation scales exponentially in the number of
    qubits, this function is practical only for modest circuit widths.

    Args:
        circuit: A measurement-free, resolved (non-parameterized)
            `cirq.Circuit` to simulate classically.

    Returns:
        An ascending list of big-endian integer encodings of the heavy output
        bitstrings, ordered according to `sorted(circuit.all_qubits())`.
    """
    # Classically compute the probabilities of each output bit-string through
    # simulation.
    simulator = cirq.Simulator()
    results = simulator.simulate(program=circuit)

    # Compute the median probability of the output bit-strings. Note that heavy
    # output is defined in terms of probabilities, where our wave function is in
    # terms of amplitudes. We convert it by using the Born rule: squaring each
    # amplitude and taking their absolute value
    median = np.median(np.abs(results.state_vector() ** 2))

    # The output wave function is a vector from the result value (big-endian) to
    # the probability of that bit-string. Return all of the bit-string
    # values that have a probability greater than the median.
    return [idx for idx, amp in enumerate(results.state_vector()) if np.abs(amp**2) > median]


@dataclass
class CompilationResult:
    """Stores a compiled Quantum Volume circuit and its qubit mappings.

    Returned by `compile_circuit` and consumed by `sample_heavy_set` so that
    measurements on physical device qubits can be ordered back into logical
    qubit order and post-selected for readout parity errors. Unlike
    `QuantumVolumeResult`, this dataclass is not JSON-serializable.

    Attributes:
        circuit: The routed and optionally gate-set-compiled `cirq.Circuit` on
            physical device qubits, without measurement gates.
        mapping: Final mapping from physical (compiled) qubits to logical
            (original model) qubits, as returned by
            `cirq.contrib.routing.SwapNetwork.final_mapping`. Includes parity
            ancilla qubits when readout error correction is enabled.
        parity_map: Mapping from each logical data qubit to its logical
            parity-check ancilla qubit, or an empty dict if readout error
            correction was not enabled.
    """

    circuit: cirq.Circuit
    mapping: dict[cirq.Qid, cirq.Qid]
    parity_map: dict[cirq.Qid, cirq.Qid]


def sample_heavy_set(
    compilation_result: CompilationResult,
    heavy_set: list[int],
    *,
    repetitions=10_000,
    sampler: cirq.Sampler = cirq.Simulator(),
) -> float:
    """Samples a compiled circuit and returns its heavy output probability.

    Appends individual single-qubit measurement gates to a copy of
    `compilation_result.circuit` in logical-qubit order according to
    `compilation_result.mapping` (or `sorted(circuit.all_qubits())` when
    `mapping` is empty) using default `cirq.InsertStrategy.EARLIEST` insertion.
    Note that because measurements are inserted at the earliest available
    moment per qubit rather than a single terminal moment, bitstring column
    alignment with `heavy_set` relies on the measured qubits terminating in the
    same moment (qubits finishing earlier can reorder columns in the result
    table).

    Executes the measured circuit on `sampler`, filters out shots that fail
    parity checks via `cirq.contrib.quantum_volume.quantum_volume.process_results`
    (which prints the count of dropped measurements), and returns the fraction
    of surviving shots in `heavy_set`. `compilation_result.circuit` must not
    already contain any measurement gates, as extra measurement columns corrupt
    bitstring decoding.

    Args:
        compilation_result: A `CompilationResult` containing the
            measurement-free compiled circuit, physical-to-logical qubit
            mapping, and optional parity map.
        heavy_set: Heavy output bitstrings (as big-endian integers) computed by
            `compute_heavy_set` for the corresponding model circuit.
        repetitions: Number of shots to sample from `sampler`. Defaults to
            `10_000`.
        sampler: The `cirq.Sampler` (hardware backend or simulator) to execute
            the circuit on. Defaults to `cirq.Simulator()`.

    Returns:
        Fraction of valid (post-selected) sampled bitstrings that belong to
        `heavy_set`, as a `float` in `[0.0, 1.0]`.

    Raises:
        ZeroDivisionError: If `repetitions` is `0` or every shot is discarded
            by parity post-selection.
    """
    mapping = compilation_result.mapping
    circuit = compilation_result.circuit

    # Add measure gates to the end of (a copy of) the circuit. Ensure that those
    # gates measure those in the given mapping, preserving this order.
    qubits = circuit.all_qubits()
    key: Callable[[cirq.Qid], cirq.Qid] | None = None
    if mapping:
        # Add any qubits that were not explicitly mapped, so they aren't lost in
        # the sorting.
        key = lambda q: mapping.get(q, q)
        qubits = frozenset(mapping.keys())

    # Don't do a single large measurement gate because then the key will be one
    # large string. Instead, do a bunch of single-qubit measurement gates so we
    # preserve the qubit keys.
    sorted_qubits = sorted(qubits, key=key)
    circuit_copy = circuit + [cirq.measure(q) for q in sorted_qubits]

    # Run the sampler to compare each output against the Heavy Set.
    trial_result = sampler.run(program=circuit_copy, repetitions=repetitions)

    # Post-process the results, e.g. to handle error corrections.
    results = process_results(mapping, compilation_result.parity_map, trial_result)

    # Aggregate the results into bit-strings (since we are using individual
    # measurement gates).

    results = results.agg(lambda meas: cirq.value.big_endian_bits_to_int(meas), axis=1)
    # Compute the number of outputs that are in the heavy set.
    num_in_heavy_set = np.sum(np.isin(results, heavy_set)).item()

    # Return the number of Heavy outputs over the number of valid runs.
    return num_in_heavy_set / len(results)


def process_results(
    mapping: dict[cirq.Qid, cirq.Qid],
    parity_mapping: dict[cirq.Qid, cirq.Qid],
    trial_result: cirq.Result,
) -> pd.DataFrame:
    """Filters measurement results using parity-check qubits.

    When `parity_mapping` is non-empty, each logical data qubit was paired with
    a parity ancilla prepared as its logical complement in `compile_circuit`.
    Any shot in which a data qubit and its parity ancilla measure the same bit
    is discarded as a readout error, and parity-qubit columns are removed from
    the returned frame (without modifying `trial_result.data`). The number of
    dropped measurements is always printed to standard output, even when
    `parity_mapping` is empty.

    Args:
        mapping: Final qubit mapping from physical (compiled) qubits to logical
            (original) qubits, as in `CompilationResult.mapping`.
        parity_mapping: Mapping from logical data qubits to their logical
            parity-check ancilla qubits, as in `CompilationResult.parity_map`.
        trial_result: The `cirq.Result` from executing the measured circuit,
            with columns keyed by `str(qubit)` for each measured physical
            qubit.

    Returns:
        A `pandas.DataFrame` containing the measurement rows that passed parity
        checking, with parity-qubit columns removed.
    """
    # The circuit's mapping from logical qubit to physical qubit.
    inverse_mapping: dict[cirq.Qid, cirq.Qid] = {v: k for k, v in mapping.items()}

    # Calculate all the invalid parity pairs.
    data = trial_result.data
    bad_measurements: set[int] = set()
    for final_qubit, original_qubit in mapping.items():
        if original_qubit in parity_mapping:
            final_parity_qubit = inverse_mapping[parity_mapping[original_qubit]]
            mismatches = np.nonzero(
                np.atleast_1d(data[str(final_qubit)] == data[str(final_parity_qubit)])
            )
            bad_measurements.update(*mismatches)

    # Remove the parity qubits from the measurements.
    for parity_qubit in parity_mapping.values():
        data = data.drop(str(inverse_mapping[parity_qubit]), axis=1)

    print(f"Dropping {len(bad_measurements)} measurements")
    data = data.drop(bad_measurements)

    return data


def compile_circuit(
    circuit: cirq.Circuit,
    *,
    device_graph: nx.Graph,
    routing_attempts: int,
    compiler: Callable[[cirq.Circuit], cirq.Circuit] | None = None,
    routing_algo_name: str | None = None,
    router: Callable[..., ccr.SwapNetwork] | None = None,
    add_readout_error_correction=False,
) -> CompilationResult:
    """Routes and optionally compiles a model circuit onto a device graph.

    Unlike the 7-step compilation procedure in Appendix A of Cross et al.
    (https://arxiv.org/abs/1811.12926), this function routes a copy of
    `circuit` onto `device_graph` using `cirq.contrib.routing.route_circuit`,
    replaces `cirq.contrib.acquaintance.SwapPermutationGate` operations with
    their underlying swap gates (typically `cirq.SWAP`), and then applies an
    optional user-supplied `compiler` callable. The input `circuit` is not
    modified.

    Routing is attempted `routing_attempts` times, and the resulting
    `cirq.contrib.routing.SwapNetwork` using the fewest qubits—and, on ties,
    the fewest moments—is kept.

    When `add_readout_error_correction=True`, letting `n = len(circuit.all_qubits())`,
    a complement parity ancilla `cirq.LineQubit(idx + n)` is appended for each
    qubit at 0-based index `idx` in `sorted(circuit.all_qubits())` via `X`,
    `CNOT`, `X` before routing. This doubles the required qubit count on `device_graph` and
    assumes `cirq.LineQubit(n)` through `cirq.LineQubit(2 * n - 1)` are not
    already present in `circuit` (which holds for contiguous `cirq.LineQubit`s
    starting at `0`, but can collide if an odd-width circuit omits an idle
    qubit).

    Args:
        circuit: The measurement-free model circuit to compile.
        device_graph: A `networkx.Graph` whose nodes are physical device qubits
            and whose edges represent allowed two-qubit interactions (for
            example, from `cirq.contrib.routing.get_grid_device_graph`,
            `cirq.contrib.routing.get_linear_device_graph`, or
            `cirq.contrib.routing.gridqubits_to_graph_device`). For the default
            `'greedy'` router, `device_graph` should be connected with at least
            the required number of nodes.
        routing_attempts: Number of routing attempts to perform (must be at
            least `1`). The attempt minimizing `(num_qubits, num_moments)` is
            selected.
        compiler: Optional callable that decomposes the routed circuit into the
            target device's native gate set and optimizes it (for example,
            `lambda c: cirq.optimize_for_target_gateset(c, gateset=cirq.CZTargetGateset())`).
            Because the final qubit mapping is captured before `compiler` runs,
            `compiler` must not alter the logical-to-physical qubit
            permutation.
        routing_algo_name: Name of a routing algorithm in
            `cirq.contrib.routing.ROUTERS` (for example, `'greedy'`). Defaults
            to `'greedy'` when both `routing_algo_name` and `router` are
            `None`. Mutually exclusive with `router`.
        router: Optional custom routing callable passed to
            `cirq.contrib.routing.route_circuit` that takes
            `(circuit, device_graph)` and returns a
            `cirq.contrib.routing.SwapNetwork`. Mutually exclusive with
            `routing_algo_name`.
        add_readout_error_correction: If `True`, appends parity-check ancilla
            qubits before routing so `sample_heavy_set` can discard shots with
            detected readout errors. Defaults to `False`.

    Returns:
        A `CompilationResult` containing the compiled circuit, the final
        physical-to-logical qubit `mapping`, and the logical `parity_map`.

    Raises:
        AssertionError: If `routing_attempts` is less than `1`.
        ValueError: If `circuit` contains operations on more than two qubits,
            requires more qubits than nodes in `device_graph`, if `device_graph`
            is insufficiently connected for the router (for example, `'greedy'`
            starting in a component smaller than the circuit), or if both
            `routing_algo_name` and `router` are specified.
        KeyError: If `routing_algo_name` is not in
            `cirq.contrib.routing.ROUTERS`.
    """
    compiled_circuit = circuit.copy()

    # Optionally add some the parity check bits.
    parity_map: dict[cirq.Qid, cirq.Qid] = {}  # original -> parity
    if add_readout_error_correction:
        num_qubits = len(compiled_circuit.all_qubits())
        # Sort just to make it deterministic.
        for idx, qubit in enumerate(sorted(compiled_circuit.all_qubits())):
            # For each qubit, create a new qubit that will serve as its parity
            # check. An inverse-controlled-NOT is performed on the qubit and its
            # parity bit. Later, these two qubits will be checked for parity -
            # if they are equal, there was likely a readout error.
            qubit_num = idx + num_qubits
            parity_qubit = cirq.LineQubit(qubit_num)
            compiled_circuit.append(cirq.X(qubit))
            compiled_circuit.append(cirq.CNOT(qubit, parity_qubit))
            compiled_circuit.append(cirq.X(qubit))
            parity_map[qubit] = parity_qubit

    # Swap Mapping (Routing). Ensure the gates can actually operate on the
    # target qubits given our topology.
    if router is None and routing_algo_name is None:
        # TODO: The routing algorithm sometimes does a poor job with the parity
        # qubits, adding SWAP gates that are unnecessary. This should be fixed,
        # or we can add the parity qubits manually after routing.
        # GitHub issue: https://github.com/quantumlib/Cirq/issues/2967
        routing_algo_name = 'greedy'

    swap_networks: list[ccr.SwapNetwork] = []
    for _ in range(routing_attempts):
        swap_network = ccr.route_circuit(
            compiled_circuit, device_graph, router=router, algo_name=routing_algo_name
        )
        swap_networks.append(swap_network)
    assert len(swap_networks) > 0, 'Unable to get routing for circuit'

    # Sort by the least number of qubits first (as routing sometimes adds extra
    # ancilla qubits), and then the length of the circuit second.
    swap_networks.sort(
        key=lambda swap_network: (len(swap_network.circuit.all_qubits()), len(swap_network.circuit))
    )

    routed_circuit = swap_networks[0].circuit
    mapping = swap_networks[0].final_mapping()
    # Replace the PermutationGates with regular gates, so we don't proliferate
    # the routing implementation details to the compiler and the device itself.

    def replace_swap_permutation_gate(op: cirq.Operation, _):
        if isinstance(op.gate, cirq.contrib.acquaintance.SwapPermutationGate):
            return [op.gate.swap_gate.on(*op.qubits)]
        return op

    routed_circuit = cirq.map_operations_and_unroll(
        routed_circuit, map_func=replace_swap_permutation_gate
    )

    if not compiler:
        return CompilationResult(circuit=routed_circuit, mapping=mapping, parity_map=parity_map)

    # Compile. This should decompose the routed circuit down to a gate set that
    # our device supports, and then optimize. The paper uses various
    # compiling techniques - because Quantum Volume is intended to test those
    # as well, we allow this to be passed in. This compiler is not allowed to
    # change the order of the qubits.
    return CompilationResult(
        circuit=compiler(routed_circuit), mapping=mapping, parity_map=parity_map
    )


@dataclass
class QuantumVolumeResult:
    """Stores the inputs and outcome of a single Quantum Volume circuit trial.

    Returned by `calculate_quantum_volume` (and
    `cirq.contrib.quantum_volume.quantum_volume.execute_circuits`) so trial
    circuits and heavy-output probabilities can be analyzed or archived
    afterwards. Supports Cirq JSON serialization via `cirq.to_json` and
    `cirq.read_json`.

    Attributes:
        model_circuit: The uncompiled random model `cirq.Circuit`.
        heavy_set: The classically computed heavy output bitstrings (as
            big-endian integers) for `model_circuit`.
        compiled_circuit: The routed and optionally compiled `cirq.Circuit`
            executed on the sampler, without appended measurement gates.
        sampler_result: Empirical heavy output probability for this trial, as a
            `float` in `[0.0, 1.0]`.
    """

    model_circuit: cirq.Circuit
    heavy_set: list[int]
    compiled_circuit: cirq.Circuit
    sampler_result: float

    def _json_dict_(self) -> dict[str, Any]:
        return cirq.protocols.obj_to_dict_helper(
            self, ['model_circuit', 'heavy_set', 'compiled_circuit', 'sampler_result']
        )


def prepare_circuits(
    *,
    num_qubits: int,
    depth: int,
    num_circuits: int,
    random_state: cirq.RANDOM_STATE_OR_SEED_LIKE = None,
) -> list[tuple[cirq.Circuit, list[int]]]:
    """Generates random model circuits and computes their heavy sets.

    Calls `generate_model_circuit` and `compute_heavy_set` `num_circuits`
    times, printing each circuit's heavy set to standard output.

    Args:
        num_qubits: Number of qubits in each generated model circuit.
        depth: Number of layers in each generated model circuit.
        num_circuits: Number of random model circuits to create.
        random_state: Random state or seed passed to `generate_model_circuit`.
            When `num_circuits > 1`, pass `None` or a mutable generator such as
            `np.random.default_rng(seed)` rather than an integer; an integer
            seed is re-parsed on each iteration and produces identical
            circuits.

    Returns:
        A list of `(model_circuit, heavy_set)` tuples of length `num_circuits`.
    """
    circuits = []
    print("Computing heavy sets")
    for circuit_i in range(num_circuits):
        model_circuit = generate_model_circuit(num_qubits, depth, random_state=random_state)
        heavy_set = compute_heavy_set(model_circuit)
        print(f"  Circuit {circuit_i + 1} Heavy Set: {heavy_set}")
        circuits.append((model_circuit, heavy_set))
    return circuits


def execute_circuits(
    *,
    device_graph: nx.Graph,
    samplers: list[cirq.Sampler],
    circuits: list[tuple[cirq.Circuit, list[int]]],
    routing_attempts: int,
    compiler: Callable[[cirq.Circuit], cirq.Circuit] | None = None,
    repetitions: int = 10_000,
    add_readout_error_correction=False,
) -> list[QuantumVolumeResult]:
    """Compiles prepared model circuits and executes them on the given samplers.

    Each model circuit in `circuits` is compiled once onto `device_graph` using
    `compile_circuit` (with the default `'greedy'` router), and the resulting
    compiled circuits are then sampled on every sampler in `samplers`. Progress
    and per-circuit heavy output probabilities are printed to standard output.

    Args:
        device_graph: A `networkx.Graph` whose nodes are physical device qubits
            and whose edges represent allowed two-qubit interactions. For the
            default `'greedy'` router, it should be connected with at least the
            required number of nodes.
        samplers: List of `cirq.Sampler` instances on which to execute the
            compiled circuits.
        circuits: A list of `(model_circuit, heavy_set)` pairs, as returned by
            `prepare_circuits`.
        routing_attempts: Number of routing attempts per model circuit (must be
            at least `1`). The attempt minimizing `(num_qubits, num_moments)`
            is selected.
        compiler: Optional callable to decompose routed circuits into the
            target device's native gate set and optimize them without changing
            the qubit permutation.
        repetitions: Number of bitstrings to sample per circuit per sampler.
            Defaults to `10_000`.
        add_readout_error_correction: If `True`, appends parity-check ancillas
            before routing to detect and discard readout errors. Defaults to
            `False`.

    Returns:
        A flat list of `len(samplers) * len(circuits)` `QuantumVolumeResult`
        objects in sampler-major order (all circuit results for `samplers[0]`,
        followed by all circuit results for `samplers[1]`, and so on).
    """
    # First, compile all of the model circuits.
    print("Compiling model circuits")
    compiled_circuits: list[CompilationResult] = []
    for idx, (model_circuit, heavy_set) in enumerate(circuits):
        print(f"  Compiling model circuit #{idx + 1}")
        compiled_circuits.append(
            compile_circuit(
                model_circuit,
                device_graph=device_graph,
                compiler=compiler,
                routing_attempts=routing_attempts,
                add_readout_error_correction=add_readout_error_correction,
            )
        )

    # Next, run the compiled circuits on each sampler.
    results = []
    print("Running samplers over compiled circuits")
    for sampler_i, sampler in enumerate(samplers):
        print(f"  Running sampler #{sampler_i + 1}")
        for circuit_i, compilation_result in enumerate(compiled_circuits):
            model_circuit, heavy_set = circuits[circuit_i]
            prob = sample_heavy_set(
                compilation_result, heavy_set, repetitions=repetitions, sampler=sampler
            )
            print(f"    Compiled HOG probability #{circuit_i + 1}: {prob}")
            results.append(
                QuantumVolumeResult(
                    model_circuit=model_circuit,
                    heavy_set=heavy_set,
                    compiled_circuit=compilation_result.circuit,
                    sampler_result=prob,
                )
            )
    return results


def calculate_quantum_volume(
    *,
    num_qubits: int,
    depth: int,
    num_circuits: int,
    device_graph: nx.Graph,
    samplers: list[cirq.Sampler],
    random_state: cirq.RANDOM_STATE_OR_SEED_LIKE = None,
    compiler: Callable[[cirq.Circuit], cirq.Circuit] | None = None,
    repetitions=10_000,
    routing_attempts=30,
    add_readout_error_correction=False,
) -> list[QuantumVolumeResult]:
    """Runs Quantum Volume benchmark trials for a given circuit width and depth.

    Executes the circuit generation, heavy-set computation, compilation, and
    sampling stages of Algorithm 1 in Cross et al.
    (https://arxiv.org/abs/1811.12926) by calling
    `cirq.contrib.quantum_volume.quantum_volume.prepare_circuits` followed by
    `cirq.contrib.quantum_volume.quantum_volume.execute_circuits` (using the
    `'greedy'` router; call `compile_circuit` directly to use a custom router).
    Progress is printed to standard output.

    In the Quantum Volume protocol, a square benchmark of size `m`
    (`num_qubits == depth == m`) passes if the mean heavy output probability
    over the circuits exceeds 2/3 with sufficient statistical confidence,
    demonstrating a quantum volume of `2**m`. This function returns the raw
    per-circuit `QuantumVolumeResult` records; aggregating the mean, testing
    statistical confidence, and sweeping over sizes are left to the caller.

    Args:
        num_qubits: Number of qubits in each generated model circuit.
        depth: Number of permutation and two-qubit gate layers per circuit
            (typically equal to `num_qubits` for square Quantum Volume
            circuits).
        num_circuits: Number of random model circuits to generate and evaluate.
        device_graph: A `networkx.Graph` whose nodes are physical device qubits
            and whose edges represent allowed two-qubit interactions (for
            example, from `cirq.contrib.routing.get_grid_device_graph`,
            `cirq.contrib.routing.get_linear_device_graph`, or
            `cirq.contrib.routing.gridqubits_to_graph_device`). Should be
            connected with at least `num_qubits` nodes (or `2 * num_qubits`
            nodes when `add_readout_error_correction=True`).
        samplers: List of `cirq.Sampler` instances on which to execute the
            compiled circuits. All samplers evaluate the same compiled
            circuits.
        random_state: Random state or seed used when generating model circuits.
            When `num_circuits > 1`, pass `None` or a mutable generator such as
            `np.random.default_rng(seed)` rather than an integer; an integer
            seed is re-parsed on each circuit and produces identical circuits.
        compiler: Optional callable to decompose routed circuits into the
            target device's native gate set and optimize them without changing
            the qubit permutation (for example,
            `lambda c: cirq.optimize_for_target_gateset(c, gateset=cirq.CZTargetGateset())`).
        repetitions: Number of bitstrings to sample per circuit per sampler.
            Defaults to `10_000`.
        routing_attempts: Number of `'greedy'` routing attempts per model
            circuit (must be at least `1`). The attempt using the fewest
            qubits—and, on ties, the fewest moments—is selected. Defaults to
            `30`.
        add_readout_error_correction: If `True`, appends a parity-check ancilla
            for each data qubit to discard shots with detected readout errors.
            Defaults to `False`. Doubles the number of circuit qubits, which
            makes classical simulation slow for widths of 4 or more.

    Returns:
        A flat list of `len(samplers) * num_circuits` `QuantumVolumeResult`
        objects in sampler-major order (all `num_circuits` results for
        `samplers[0]`, followed by `samplers[1]`, and so on).

    Example:

    >>> import numpy as np
    >>> import cirq
    >>> from cirq.contrib import quantum_volume, routing
    >>> device_graph = routing.get_grid_device_graph(2, 2)
    >>> results = quantum_volume.calculate_quantum_volume(
    ...     num_qubits=4,
    ...     depth=4,
    ...     num_circuits=2,
    ...     device_graph=device_graph,
    ...     samplers=[cirq.Simulator(seed=0)],
    ...     random_state=np.random.default_rng(0),
    ...     repetitions=200,
    ...     routing_attempts=2,
    ... )
    Computing heavy sets
    ...
    >>> len(results)
    2
    >>> float(np.mean([r.sampler_result for r in results])) > 2 / 3
    True
    """
    circuits = prepare_circuits(
        num_qubits=num_qubits, depth=depth, num_circuits=num_circuits, random_state=random_state
    )

    return execute_circuits(
        circuits=circuits,
        device_graph=device_graph,
        compiler=compiler,
        samplers=samplers,
        repetitions=repetitions,
        routing_attempts=routing_attempts,
        add_readout_error_correction=add_readout_error_correction,
    )
