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

import numpy as np
import pytest
import sympy

import cirq


def test_init() -> None:
    q = cirq.LineQubit(0)
    op = cirq.If('m', cirq.X(q))
    assert op.conditions == (cirq.KeyCondition(cirq.MeasurementKey('m')),)
    assert op.sub_operation == cirq.X(q)
    assert op.qubits == (q,)
    assert op.classical_controls == frozenset([cirq.KeyCondition(cirq.MeasurementKey('m'))])
    assert op.without_classical_controls() == cirq.X(q)


def test_init_condition_types() -> None:
    q = cirq.LineQubit(0)
    key = cirq.MeasurementKey('k')
    cond = cirq.KeyCondition(key)
    sym = sympy.Symbol('s')

    assert cirq.If(key, cirq.X(q)).conditions == (cond,)
    assert cirq.If(cond, cirq.X(q)).conditions == (cond,)
    assert cirq.If(sym, cirq.X(q)).conditions == (cirq.SympyCondition(sym),)


def test_init_multiple_conditions() -> None:
    q = cirq.LineQubit(0)
    op = cirq.If(['a', 'b'], cirq.X(q))
    assert op.conditions == (
        cirq.KeyCondition(cirq.MeasurementKey('a')),
        cirq.KeyCondition(cirq.MeasurementKey('b')),
    )


def test_init_multiple_operations() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.If('m', cirq.X(q0), cirq.Y(q1))
    assert isinstance(op.sub_operation, cirq.CircuitOperation)
    assert op.sub_operation.circuit == cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert op.qubits == (q0, q1)

    op_list = cirq.If('m', [cirq.X(q0), cirq.Y(q1)])
    assert isinstance(op_list.sub_operation, cirq.CircuitOperation)
    assert op_list.sub_operation.circuit == cirq.Circuit(cirq.X(q0), cirq.Y(q1))


def test_init_squash_nested_if() -> None:
    q = cirq.LineQubit(0)
    inner = cirq.If('a', cirq.X(q))
    outer = cirq.If('b', inner)
    assert outer.conditions == (
        cirq.KeyCondition(cirq.MeasurementKey('b')),
        cirq.KeyCondition(cirq.MeasurementKey('a')),
    )
    assert outer.sub_operation == cirq.X(q)

    cco = cirq.ClassicallyControlledOperation(cirq.X(q), ['a'])
    outer_cco = cirq.If('b', cco)
    assert outer_cco.conditions == (
        cirq.KeyCondition(cirq.MeasurementKey('b')),
        cirq.KeyCondition(cirq.MeasurementKey('a')),
    )
    assert outer_cco.sub_operation == cirq.X(q)


def test_init_errors() -> None:
    q = cirq.LineQubit(0)
    with pytest.raises(TypeError, match='Unrecognized condition type'):
        _ = cirq.If(123, cirq.X(q))

    with pytest.raises(TypeError, match='Unrecognized condition type'):
        _ = cirq.If(['a', 123], cirq.X(q))

    with pytest.raises(ValueError, match='At least one condition must be provided'):
        _ = cirq.If([], cirq.X(q))

    with pytest.raises(ValueError, match='Cannot conditionally run operations with measurements'):
        _ = cirq.If('m', cirq.measure(q, key='out'))


def test_with_qubits() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.If('m', cirq.X(q0))
    new_op = op.with_qubits(q1)
    assert new_op == cirq.If('m', cirq.X(q1))


def test_decomposition() -> None:
    q = cirq.LineQubit(0)
    op = cirq.If('m', cirq.X(q))
    decomposed = cirq.decompose_once(op)
    expected = [cirq.ClassicallyControlledOperation(cirq.X(q), ['m'])]
    assert decomposed == expected
    assert op._decompose_() == expected[0]

    circuit = cirq.Circuit(cirq.measure(q, key='m'), op)
    full_decomposed = cirq.Circuit(cirq.decompose(circuit))
    assert full_decomposed == cirq.Circuit(
        cirq.measure(q, key='m'), cirq.X(q).with_classical_controls('m')
    )


def test_value_equality() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    eq = cirq.testing.EqualsTester()
    eq.add_equality_group(cirq.If('a', cirq.X(q0)), cirq.If(cirq.MeasurementKey('a'), cirq.X(q0)))
    eq.add_equality_group(cirq.If('b', cirq.X(q0)))
    eq.add_equality_group(cirq.If('a', cirq.X(q1)))
    eq.add_equality_group(cirq.If(['a', 'b'], cirq.X(q0)))


def test_str_and_repr() -> None:
    q = cirq.LineQubit(0)
    op1 = cirq.If('m', cirq.X(q))
    assert str(op1) == 'If(m, X(q(0)))'
    assert repr(op1) == (
        "cirq.If(cirq.KeyCondition(cirq.MeasurementKey(name='m')), cirq.X(cirq.LineQubit(0)))"
    )
    assert eval(repr(op1)) == op1

    op2 = cirq.If(['a', 'b'], cirq.X(q))
    assert str(op2) == 'If([a, b], X(q(0)))'
    assert repr(op2) == (
        "cirq.If([cirq.KeyCondition(cirq.MeasurementKey(name='a')), "
        "cirq.KeyCondition(cirq.MeasurementKey(name='b'))], cirq.X(cirq.LineQubit(0)))"
    )
    assert eval(repr(op2)) == op2

    q0, q1 = cirq.LineQubit.range(2)
    op_multiline = cirq.If(sympy.Symbol('s'), cirq.X(q0), cirq.X(q1))
    assert str(op_multiline) == """\
If(s, [ 0: ───X─── ]
      [            ]
      [ 1: ───X─── ])"""

    op_multiline_multi_cond = cirq.If(['a', 'b'], cirq.X(q0), cirq.X(q1))
    assert str(op_multiline_multi_cond) == """\
If([a, b], [ 0: ───X─── ]
           [            ]
           [ 1: ───X─── ])"""


def test_parameterized_and_resolve() -> None:
    q = cirq.LineQubit(0)
    sym = sympy.Symbol('theta')
    cond_sym = sympy.Symbol('cond')

    op = cirq.If(cond_sym, cirq.Rx(rads=sym).on(q))
    assert cirq.is_parameterized(op)
    assert cirq.parameter_names(op) == {'theta'}

    resolved = cirq.resolve_parameters(op, cirq.ParamResolver({'theta': np.pi, 'cond': 1}))
    assert not cirq.is_parameterized(resolved)
    assert resolved == cirq.If(cond_sym, cirq.Rx(rads=np.pi).on(q))


def test_diagram() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), cirq.If('a', cirq.X(q1)))
    cirq.testing.assert_has_diagram(
        circuit,
        """
0: ───M───────
      ║
1: ───╫───X───
      ║   ║
a: ═══@═══^═══
""",
        use_unicode_characters=True,
    )


def test_diagram_multiple_conditions() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.measure(q0, key='a'), cirq.measure(q1, key='b'), cirq.If(['a', 'b'], cirq.X(q2))
    )
    cirq.testing.assert_has_diagram(
        circuit,
        """
      ┌──┐
0: ────M─────────
       ║
1: ────╫M────────
       ║║
2: ────╫╫────X───
       ║║    ║
a: ════@╬════^═══
        ║    ║
b: ═════@════^═══
      └──┘
""",
        use_unicode_characters=True,
    )


def test_diagram_sympy_condition() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.If(sympy.Symbol('s'), cirq.X(q)))
    cirq.testing.assert_has_diagram(
        circuit,
        """
0: ───X(If=s)───
      ║
s: ═══^═════════
""",
        use_unicode_characters=True,
    )


def test_diagram_multiple_sympy_conditions() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.If([sympy.Symbol('s'), sympy.Symbol('t')], cirq.X(q)))
    cirq.testing.assert_has_diagram(
        circuit,
        """
0: ───X(If=s, t)───
      ║
s: ═══^════════════
      ║
t: ═══^════════════
""",
        use_unicode_characters=True,
    )


def test_diagram_nested_while_same_key() -> None:
    q0 = cirq.LineQubit(0)
    op = cirq.If('a', cirq.While('a', cirq.X(q0)))
    cirq.testing.assert_has_diagram(
        cirq.Circuit(op),
        """
0: ───X(While=a)(If=a)───
      ║
a: ═══^══════════════════
""",
        use_unicode_characters=True,
    )


def test_diagram_nested_while_different_key() -> None:
    q0 = cirq.LineQubit(0)
    op = cirq.If('a', cirq.While('b', cirq.X(q0)))
    cirq.testing.assert_has_diagram(
        cirq.Circuit(op),
        """
0: ───X(While=b)───
      ║
a: ═══^════════════
      ║
b: ═══^════════════
""",
        use_unicode_characters=True,
    )


@pytest.mark.parametrize('sub_operation', [[], cirq.Circuit()])
def test_diagram_empty_op_tree(sub_operation: cirq.OP_TREE) -> None:
    op = cirq.If('a', sub_operation)

    assert isinstance(op.sub_operation, cirq.CircuitOperation)
    assert op.sub_operation.circuit == cirq.FrozenCircuit()

    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    assert op._circuit_diagram_info_(args) is NotImplemented
    assert cirq.circuit_diagram_info(op, default=None) is None


def test_diagram_sub_operation_empty_wire_symbols() -> None:
    class EmptyWireSymbolsOp(cirq.Operation):
        @property
        def qubits(self) -> tuple[cirq.Qid, ...]:
            return ()

        def with_qubits(self, *new_qubits: cirq.Qid) -> cirq.Operation:
            return self  # pragma: no cover

        def _circuit_diagram_info_(
            self, args: cirq.CircuitDiagramInfoArgs
        ) -> cirq.CircuitDiagramInfo:
            return cirq.CircuitDiagramInfo(wire_symbols=())

    sub_op = EmptyWireSymbolsOp()
    op = cirq.If('a', sub_op)
    assert op.sub_operation is sub_op
    assert op.qubits == ()

    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    assert cirq.circuit_diagram_info(sub_op, args) == cirq.CircuitDiagramInfo(wire_symbols=())
    assert op._circuit_diagram_info_(args) is NotImplemented
    assert cirq.circuit_diagram_info(op, default=None) is None


def test_simulation() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    # If q0 measured as 1, flip q1.
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key='a'), cirq.If('a', cirq.X(q1)))
    sim = cirq.Simulator()
    res = sim.simulate(circuit)
    assert res.measurements['a'] == [1]
    # Since 'a' is 1, X(q1) ran, so final state vector should have both q0 and q1 in |1>.
    np.testing.assert_equal(res.state_vector(), [0, 0, 0, 1])

    # Now if q0 measured as 0, do not flip q1.
    circuit_zero = cirq.Circuit(cirq.measure(q0, key='a'), cirq.If('a', cirq.X(q1)))
    res_zero = sim.simulate(circuit_zero)
    assert res_zero.measurements['a'] == [0]
    np.testing.assert_equal(res_zero.state_vector(), [1, 0, 0, 0])


def test_key_mappings_and_scoping() -> None:
    q = cirq.LineQubit(0)
    op = cirq.If('a', cirq.X(q))

    mapped = cirq.with_measurement_key_mapping(op, {'a': 'b'})
    assert mapped == cirq.If('b', cirq.X(q))

    prefixed = cirq.with_key_path_prefix(op, ('path',))
    assert prefixed == cirq.If('path:a', cirq.X(q))

    rescoped = cirq.with_rescoped_keys(
        op, ('scope',), frozenset([cirq.MeasurementKey.parse_serialized('scope:a')])
    )
    assert rescoped == cirq.If('scope:a', cirq.X(q))

    assert cirq.control_keys(op) == frozenset([cirq.MeasurementKey('a')])


def test_qasm() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.If('a', cirq.X(q1))
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), op)
    qasm_str = cirq.qasm(circuit)
    assert 'if (m_a==1) x q[1];\n' in qasm_str
    # A single-statement sub-operation is not wrapped in a block in QASM 3.0.
    qasm_str_3_single = cirq.qasm(circuit, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0) x q[1];\n' in qasm_str_3_single

    op_multi = cirq.If(['a', 'b'], cirq.X(q1))
    with pytest.raises(ValueError, match='QASM 2.0 does not support multiple conditions'):
        _ = cirq.qasm(op_multi)

    circuit_multi = cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q0, key='b'), op_multi)
    qasm_str_3 = cirq.qasm(circuit_multi, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0 && m_b!=0) x q[1];\n' in qasm_str_3

    op_nested = cirq.If('a', cirq.If('b', cirq.X(q1)))
    assert op_nested == op_multi
    qasm_nested = cirq.qasm(
        cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q0, key='b'), op_nested),
        args=cirq.QasmArgs(version='3.0'),
    )
    assert 'if (m_a!=0 && m_b!=0) x q[1];\n' in qasm_nested


def test_qasm_multi_statement_sub_operation() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    # CCZ is exported as 3 QASM statements, all of which must be conditioned.
    op = cirq.If('a', cirq.CCZ(q1, q2, q3))
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), op)

    qasm_2 = cirq.qasm(circuit)
    assert 'if (m_a==1) h q[3];\nif (m_a==1) ccx q[1],q[2],q[3];\nif (m_a==1) h q[3];\n' in qasm_2

    qasm_3 = cirq.qasm(circuit, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0) {\n    h q[3];\n    ccx q[1],q[2],q[3];\n    h q[3];\n}\n' in qasm_3


def test_qasm_circuit_operation_sub_operation() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.If('a', cirq.X(q1), cirq.Y(q2))
    assert isinstance(op.sub_operation, cirq.CircuitOperation)
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), op)

    qasm_2 = cirq.qasm(circuit)
    assert 'if (m_a==1) x q[1];\nif (m_a==1) y q[2];\n' in qasm_2

    qasm_3 = cirq.qasm(circuit, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0) {\n    x q[1];\n    y q[2];\n}\n' in qasm_3


def test_qasm_single_statement_circuit_operation() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.If('a', cirq.CircuitOperation(cirq.FrozenCircuit(cirq.X(q1))))
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), op)

    assert 'if (m_a==1) x q[1];\n' in cirq.qasm(circuit)
    qasm_3 = cirq.qasm(circuit, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0) x q[1];\n' in qasm_3


def test_qasm_nested_circuit_operation_sub_operation() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    inner = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.X(q1), cirq.Y(q2)))
    op = cirq.If('a', cirq.CircuitOperation(cirq.FrozenCircuit(inner, cirq.Z(q1))))
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), op)

    qasm_2 = cirq.qasm(circuit)
    assert 'if (m_a==1) x q[1];\nif (m_a==1) y q[2];\nif (m_a==1) z q[1];\n' in qasm_2

    qasm_3 = cirq.qasm(circuit, args=cirq.QasmArgs(version='3.0'))
    assert 'if (m_a!=0) {\n    x q[1];\n    y q[2];\n    z q[1];\n}\n' in qasm_3


@pytest.mark.parametrize(
    'sub_operation',
    [
        # A circuit operation containing another If alongside an unconditioned gate.
        cirq.CircuitOperation(
            cirq.FrozenCircuit(cirq.X(cirq.q(1)), cirq.If('b', cirq.Y(cirq.q(2))))
        ),
        # A circuit operation containing a ClassicallyControlledOperation.
        cirq.CircuitOperation(
            cirq.FrozenCircuit(cirq.X(cirq.q(1)), cirq.Y(cirq.q(2)).with_classical_controls('b'))
        ),
        # A circuit operation whose only statement is conditional.
        cirq.CircuitOperation(cirq.FrozenCircuit(cirq.If('b', cirq.Y(cirq.q(2))))),
        cirq.CircuitOperation(cirq.FrozenCircuit(cirq.Y(cirq.q(2)).with_classical_controls('b'))),
        # A conditional buried inside nested circuit operations.
        cirq.CircuitOperation(
            cirq.FrozenCircuit(
                cirq.X(cirq.q(1)),
                cirq.CircuitOperation(cirq.FrozenCircuit(cirq.If('b', cirq.Y(cirq.q(2))))),
            )
        ),
    ],
)
def test_qasm_2_nested_conditional_raises(sub_operation: cirq.Operation) -> None:
    q0 = cirq.LineQubit(0)
    op = cirq.If('a', sub_operation)
    assert isinstance(op.sub_operation, cirq.CircuitOperation)
    circuit = cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q0, key='b'), op)

    with pytest.raises(ValueError, match='QASM 2.0 does not support multiple conditions'):
        _ = cirq.qasm(circuit)


def test_qasm_3_nested_conditional_in_block() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    measurements = [cirq.measure(q0, key='a'), cirq.measure(q0, key='b')]
    args = cirq.QasmArgs(version='3.0')

    op_if = cirq.If('a', cirq.X(q1), cirq.If('b', cirq.Y(q2)))
    qasm_if = cirq.qasm(cirq.Circuit(measurements, op_if), args=args)
    assert 'if (m_a!=0) {\n    x q[1];\n    if (m_b!=0) y q[2];\n}\n' in qasm_if

    op_cco = cirq.If('a', cirq.X(q1), cirq.Y(q2).with_classical_controls('b'))
    qasm_cco = cirq.qasm(cirq.Circuit(measurements, op_cco), args=args)
    assert 'if (m_a!=0) {\n    x q[1];\n    if (m_b!=0) y q[2];\n}\n' in qasm_cco


def test_qasm_3_single_nested_conditional_in_block() -> None:
    # Even when the sub-operation produces a single statement, a nested conditional
    # must be wrapped in a block rather than emitted as `if (x) if (y) ...`.
    q0, q1 = cirq.LineQubit.range(2)
    measurements = [cirq.measure(q0, key='a'), cirq.measure(q0, key='b')]
    args = cirq.QasmArgs(version='3.0')

    for inner in [cirq.If('b', cirq.X(q1)), cirq.X(q1).with_classical_controls('b')]:
        op = cirq.If('a', cirq.CircuitOperation(cirq.FrozenCircuit(inner)))
        qasm_3 = cirq.qasm(cirq.Circuit(measurements, op), args=args)
        assert 'if (m_a!=0) {\n    if (m_b!=0) x q[1];\n}\n' in qasm_3
        assert 'if (m_a!=0) if' not in qasm_3


def test_qasm_sub_op_no_qasm() -> None:
    class NoQasmOp(cirq.Operation):
        @property
        def qubits(self):
            return (cirq.LineQubit(0),)  # pragma: nocover

        def with_qubits(self, *new_qubits):
            return self  # pragma: nocover

    op = cirq.If('a', NoQasmOp())
    assert cirq.qasm(op, default=None) is None

    # A circuit operation containing an op with no QASM also yields no QASM.
    op_circuit_op = cirq.If('a', NoQasmOp(), cirq.X(cirq.LineQubit(1)))
    assert isinstance(op_circuit_op.sub_operation, cirq.CircuitOperation)
    assert cirq.qasm(op_circuit_op, args=cirq.QasmArgs(version='3.0'), default=None) is None
