# Copyright 2026 The Cirq Developers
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

"""Performance tests for cirq_google.CircuitSerializer.

Every benchmark round serializes freshly constructed circuits.  Cirq operations
and moments cache their hash values after first use, so re-serializing the same
circuit object would only measure the warm path and hide regressions in the cost
of serializing a newly built circuit, which is the typical use case.

Garbage collection triggered by the freshly built circuits can account for a
large part of the measured time.  Use the `--benchmark-disable-gc` option to
measure the serializer code alone.
"""

from collections.abc import Sequence

import numpy as np
import pytest

import cirq
import cirq_google as cg


def _cz_moment(qubits: Sequence[cirq.GridQubit], pattern: int) -> cirq.Moment:
    """Returns a moment of CZ gates on neighboring qubits in one of 4 brickwork patterns."""
    qubit_set = set(qubits)
    horizontal = pattern % 2 == 0
    offset = (0, 1) if horizontal else (1, 0)
    ops = []
    for q in qubits:
        if (q.col if horizontal else q.row) % 2 != pattern // 2:
            continue
        neighbor = q + offset
        if neighbor in qubit_set:
            ops.append(cirq.CZ(q, neighbor))
    return cirq.Moment(ops)


def _random_circuit(
    rows: int, cols: int, num_cycles: int, *, physical_z: bool = False
) -> cirq.Circuit:
    """Returns a circuit of random PhasedXZ layers alternating with brickwork CZ layers.

    The circuit ends with a measurement of all qubits.  If `physical_z` is set, each
    cycle also has a layer of random Z rotations tagged with `cg.PhysicalZTag`.
    """
    rng = np.random.default_rng()
    qubits = cirq.GridQubit.rect(rows, cols)
    moments = []
    for cycle in range(num_cycles):
        x, z, a = rng.random((3, len(qubits)))
        moments.append(
            cirq.Moment(
                cirq.PhasedXZGate(x_exponent=xi, z_exponent=zi, axis_phase_exponent=ai)(q)
                for q, xi, zi, ai in zip(qubits, x, z, a)
            )
        )
        if physical_z:
            moments.append(
                cirq.Moment(
                    cirq.ZPowGate(exponent=e)(q).with_tags(cg.PhysicalZTag())
                    for q, e in zip(qubits, rng.random(len(qubits)))
                )
            )
        moments.append(_cz_moment(qubits, cycle % 4))
    moments.append(cirq.Moment(cirq.measure(*qubits, key='m')))
    return cirq.Circuit(moments)


def _repeated_moments_circuit(rows: int, cols: int, num_cycles: int) -> cirq.Circuit:
    """Returns a circuit which reuses the same few Moment objects in every cycle."""
    qubits = cirq.GridQubit.rect(rows, cols)
    x_moment = cirq.Moment(cirq.X(q) ** 0.5 for q in qubits)
    y_moment = cirq.Moment(cirq.Y(q) ** 0.5 for q in qubits)
    cz_moments = [_cz_moment(qubits, pattern) for pattern in range(4)]
    moments = []
    for cycle in range(num_cycles):
        moments.append(y_moment if cycle % 2 else x_moment)
        moments.append(cz_moments[cycle % 4])
    moments.append(cirq.Moment(cirq.measure(*qubits, key='m')))
    return cirq.Circuit(moments)


def _rounds(num_cycles: int) -> int:
    """Returns the number of benchmark rounds, using more rounds for faster cases."""
    return max(5, 1000 // num_cycles)


SIZES = [
    # rows, cols, num_cycles
    pytest.param(5, 5, 20, id='5x5-20'),
    pytest.param(10, 10, 50, id='10x10-50'),
    pytest.param(10, 10, 500, id='10x10-500', marks=pytest.mark.slow),
]


@pytest.mark.parametrize(['rows', 'cols', 'num_cycles'], SIZES)
@pytest.mark.benchmark(group='circuit_serializer')
def test_serialize_random_circuit(benchmark, rows: int, cols: int, num_cycles: int) -> None:
    """Benchmark CircuitSerializer.serialize of a circuit with random single-qubit gates."""
    msg = benchmark.pedantic(
        cg.CIRCUIT_SERIALIZER.serialize,
        setup=lambda: ((_random_circuit(rows, cols, num_cycles),), {}),
        rounds=_rounds(num_cycles),
        warmup_rounds=1,
    )
    assert len(msg.circuit.moment_indices) == 2 * num_cycles + 1
    # Unique PhasedXZ moments, 4 deduplicated CZ moments, and the measurement moment.
    assert sum(c.HasField('moment_value') for c in msg.constants) == num_cycles + 5


@pytest.mark.parametrize(['rows', 'cols', 'num_cycles'], SIZES)
@pytest.mark.benchmark(group='circuit_serializer')
def test_serialize_random_circuit_with_tags(
    benchmark, rows: int, cols: int, num_cycles: int
) -> None:
    """Benchmark CircuitSerializer.serialize with a layer of PhysicalZTag-tagged Z rotations."""
    msg = benchmark.pedantic(
        cg.CIRCUIT_SERIALIZER.serialize,
        setup=lambda: ((_random_circuit(rows, cols, num_cycles, physical_z=True),), {}),
        rounds=_rounds(num_cycles),
        warmup_rounds=1,
    )
    assert len(msg.circuit.moment_indices) == 3 * num_cycles + 1
    # Unique PhasedXZ and Z moments, 4 deduplicated CZ moments, and the measurement moment.
    assert sum(c.HasField('moment_value') for c in msg.constants) == 2 * num_cycles + 5


@pytest.mark.parametrize(['rows', 'cols', 'num_cycles'], SIZES)
@pytest.mark.benchmark(group='circuit_serializer')
def test_serialize_repeated_moments(benchmark, rows: int, cols: int, num_cycles: int) -> None:
    """Benchmark CircuitSerializer.serialize of a circuit which reuses the same Moment objects.

    This exercises the deduplication of moments in the serialized constants table.
    """
    msg = benchmark.pedantic(
        cg.CIRCUIT_SERIALIZER.serialize,
        setup=lambda: ((_repeated_moments_circuit(rows, cols, num_cycles),), {}),
        rounds=_rounds(num_cycles),
        warmup_rounds=1,
    )
    assert len(msg.circuit.moment_indices) == 2 * num_cycles + 1
    # X, Y, 4 CZ patterns, and the measurement moment.
    assert sum(c.HasField('moment_value') for c in msg.constants) == 7


@pytest.mark.parametrize(
    ['num_circuits', 'rows', 'cols', 'num_cycles'],
    [
        pytest.param(10, 10, 10, 50, id='10circuits-10x10-50'),
        pytest.param(100, 10, 10, 50, id='100circuits-10x10-50', marks=pytest.mark.slow),
    ],
)
@pytest.mark.benchmark(group='circuit_serializer')
def test_serialize_multi_program(
    benchmark, num_circuits: int, rows: int, cols: int, num_cycles: int
) -> None:
    """Benchmark CircuitSerializer.serialize_multi_program, which is used for batched jobs."""
    msg = benchmark.pedantic(
        cg.CIRCUIT_SERIALIZER.serialize_multi_program,
        setup=lambda: (
            ([_random_circuit(rows, cols, num_cycles) for _ in range(num_circuits)],),
            {},
        ),
        rounds=5,
        warmup_rounds=1,
    )
    assert len(msg.keyed_circuits) == num_circuits
    # Unique PhasedXZ moments, plus 4 CZ moments and the measurement moment shared by all circuits.
    assert sum(c.HasField('moment_value') for c in msg.constants) == num_circuits * num_cycles + 5
