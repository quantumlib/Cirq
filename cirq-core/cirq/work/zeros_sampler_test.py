# Copyright 2020 The Cirq Developers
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

from __future__ import annotations

import numpy as np
import pytest
import sympy

import cirq


def test_run_sweep() -> None:
    a, b, c = [cirq.NamedQubit(s) for s in ['a', 'b', 'c']]
    circuit = cirq.Circuit([cirq.measure(a)], [cirq.measure(b, c)])
    sampler = cirq.ZerosSampler()

    result = sampler.run_sweep(circuit, None, 3)

    assert len(result) == 1
    assert result[0].measurements.keys() == {'a', 'b,c'}
    assert result[0].measurements['a'].shape == (3, 1)
    assert np.all(result[0].measurements['a'] == 0)
    assert result[0].measurements['b,c'].shape == (3, 2)
    assert np.all(result[0].measurements['b,c'] == 0)


def test_sample() -> None:
    # Create a circuit whose measurements are always zeros, and check that
    # results of ZeroSampler on this circuit are identical to results of
    # actual simulation.
    qs = cirq.LineQubit.range(6)
    c = cirq.Circuit([cirq.CNOT(qs[0], qs[1]), cirq.X(qs[2]), cirq.X(qs[2])])
    c += cirq.Z(qs[3]) ** sympy.Symbol('p')
    c += [cirq.measure(q) for q in qs[0:3]]
    c += cirq.measure(qs[4], qs[5])
    # Z to even power is an identity.
    params = cirq.Points(sympy.Symbol('p'), [0, 2, 4, 6])

    result1 = cirq.ZerosSampler().sample(c, repetitions=10, params=params)
    result2 = cirq.Simulator().sample(c, repetitions=10, params=params)

    assert np.all(result1 == result2)


def test_repeated_keys() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)

    c = cirq.Circuit(
        cirq.measure(q0, key='a'),
        cirq.measure(q1, q2, key='b'),
        cirq.measure(q0, key='a'),
        cirq.measure(q1, q2, key='b'),
        cirq.measure(q1, q2, key='b'),
    )
    result = cirq.ZerosSampler().run(c, repetitions=10)
    assert result.records['a'].shape == (10, 2, 1)
    assert result.records['b'].shape == (10, 3, 2)

    c2 = cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q1, q2, key='a'))
    with pytest.raises(ValueError, match="Different qid shapes for repeated measurement"):
        cirq.ZerosSampler().run(c2, repetitions=10)


class OnlyMeasurementsDevice(cirq.Device):
    def validate_operation(self, operation: cirq.Operation) -> None:
        if not cirq.is_measurement(operation):
            raise ValueError(f'{operation} is not a measurement and this device only measures!')


def test_validate_device() -> None:
    device = OnlyMeasurementsDevice()
    sampler = cirq.ZerosSampler(device)

    a, b, c = [cirq.NamedQubit(s) for s in ['a', 'b', 'c']]
    circuit = cirq.Circuit(cirq.measure(a), cirq.measure(b, c))

    _ = sampler.run_sweep(circuit, None, 3)

    circuit = cirq.Circuit(cirq.measure(a), cirq.X(b))
    with pytest.raises(ValueError, match=r'X\(b\) is not a measurement'):
        _ = sampler.run_sweep(circuit, None, 3)


def test_circuit_operation_schemas_match_simulator() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    body = cirq.FrozenCircuit(cirq.measure(q0, key='m'))

    # Fixed repetitions with and without repetition IDs
    for use_ids in (False, True):
        c = cirq.Circuit(cirq.CircuitOperation(body, repetitions=3, use_repetition_ids=use_ids))
        r_sim = cirq.Simulator(seed=1).run(c, repetitions=1)
        r_zero = cirq.ZerosSampler().run(c, repetitions=2)
        assert set(r_zero.records) == set(r_sim.records)
        for k, v in r_sim.records.items():
            assert r_zero.records[k].shape == (2, v.shape[1], v.shape[2])

    # Unmeasured qubit inside CircuitOperation must not inflate measured width
    body_unmeasured = cirq.FrozenCircuit(cirq.X(q1), cirq.measure(q0, key='m'))
    c_unmeasured = cirq.Circuit(
        cirq.CircuitOperation(body_unmeasured, repetitions=1, use_repetition_ids=False)
    )
    assert cirq.ZerosSampler().run(c_unmeasured, repetitions=2).records['m'].shape == (2, 1, 1)

    # Multiple distinct keys, multiple occurrences, nested repetitions, and key/qubit maps
    body_multi = cirq.FrozenCircuit(
        cirq.measure(q0, key='a'), cirq.measure(q1, q2, key='b'), cirq.measure(q0, key='a')
    )
    inner = cirq.CircuitOperation(
        body_multi,
        repetitions=2,
        use_repetition_ids=False,
        measurement_key_map={'a': 'a_mapped'},
        qubit_map={q0: q2, q2: q0},
    )
    outer = cirq.CircuitOperation(
        cirq.FrozenCircuit(inner), repetitions=2, repetition_ids=['first', 'second']
    )
    c_nested = cirq.Circuit(cirq.measure(q1, key='direct'), outer)
    r_sim = cirq.Simulator(seed=1).run(c_nested, repetitions=1)
    r_zero = cirq.ZerosSampler().run(c_nested, repetitions=3)
    assert set(r_zero.records) == set(r_sim.records)
    for k, v in r_sim.records.items():
        assert r_zero.records[k].shape == (3, v.shape[1], v.shape[2])

    # Zero-repetition CircuitOperation contributes no measurement records
    c_zero_rep = cirq.Circuit(cirq.CircuitOperation(body, repetitions=0))
    assert cirq.ZerosSampler().run(c_zero_rep, repetitions=2).records == {}

    # Parameterized repetition counts resolved per sweep resolver
    n = sympy.Symbol('n')
    c_param = cirq.Circuit(cirq.CircuitOperation(body, repetitions=n, use_repetition_ids=False))
    results = cirq.ZerosSampler().run_sweep(c_param, params=[{'n': 2}, {'n': 4}], repetitions=2)
    assert [r.records['m'].shape for r in results] == [(2, 2, 1), (2, 4, 1)]

    # Dynamic repeat_until has no statically fixed schema
    c_repeat_until = cirq.Circuit(
        cirq.CircuitOperation(
            cirq.FrozenCircuit(cirq.X(q0), cirq.measure(q0, key='m')),
            repeat_until=cirq.KeyCondition(cirq.MeasurementKey('m')),
        )
    )
    with pytest.raises(ValueError, match='nondeterministic'):
        cirq.ZerosSampler().run(c_repeat_until, repetitions=2)
