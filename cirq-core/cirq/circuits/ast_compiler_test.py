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

from __future__ import annotations

import numpy as np
import pytest
import sympy

import cirq


def test_basic_bell_state_and_yield_syntax() -> None:
    @cirq.circuit_function
    def make_bell(q0: cirq.LineQubit, q1: cirq.LineQubit):
        """Creates a Bell state."""
        cirq.H(q0)
        cirq.CNOT(q0, q1)

    assert isinstance(make_bell, cirq.CircuitFunction)
    assert make_bell.name == "make_bell"
    assert make_bell.function_params == (sympy.Symbol("q0"), sympy.Symbol("q1"))

    a, b = cirq.LineQubit.range(2)
    assert make_bell(a, b) == cirq.FrozenCircuit(cirq.H(a), cirq.CNOT(a, b))
    assert make_bell(3, 4) == cirq.FrozenCircuit(
        cirq.H(cirq.LineQubit(3)), cirq.CNOT(cirq.LineQubit(3), cirq.LineQubit(4))
    )

    @cirq.circuit_function
    def make_bell_yield(q0: cirq.LineQubit, q1: cirq.LineQubit):
        yield cirq.H(q0)
        yield cirq.CNOT(q0, q1)

    assert make_bell_yield(a, b) == cirq.FrozenCircuit(cirq.H(a), cirq.CNOT(a, b))


def test_grid_qubit_and_parameter_defaults() -> None:
    @cirq.circuit_function
    def grid_rot(q: cirq.GridQubit, theta: float = 0.5):
        cirq.X(q) ** theta

    assert grid_rot.function_params == (
        sympy.Symbol("q_row"),
        sympy.Symbol("q_col"),
        sympy.Symbol("theta"),
    )
    g = cirq.GridQubit(1, 2)
    assert grid_rot(g) == cirq.FrozenCircuit(cirq.X(g) ** 0.5)
    assert grid_rot(g, 0.25) == cirq.FrozenCircuit(cirq.X(g) ** 0.25)
    assert grid_rot(q=g, theta=sympy.Symbol("alpha")) == cirq.FrozenCircuit(
        cirq.X(g) ** sympy.Symbol("alpha")
    )


def test_parameter_annotation_validation() -> None:
    with pytest.raises(TypeError, match="must have a type annotation"):

        @cirq.circuit_function
        def missing_annotation(q):
            cirq.H(q)

    with pytest.raises(TypeError, match="Unsupported type annotation"):

        @cirq.circuit_function
        def unsupported_annotation(q: cirq.Qid):
            cirq.H(q)


def test_measurement_auto_key_and_if_statement() -> None:
    @cirq.circuit_function
    def teleport_correction(q_msg: cirq.LineQubit, q_anc: cirq.LineQubit, q_target: cirq.LineQubit):
        cirq.H(q_anc)
        cirq.CNOT(q_anc, q_target)
        cirq.CNOT(q_msg, q_anc)
        cirq.H(q_msg)
        m_msg = cirq.measure(q_msg)
        m_anc = cirq.measure(q_anc)
        if m_anc == 1:
            cirq.X(q_target)
        if m_msg == 1:
            cirq.Z(q_target)

    q0, q1, q2 = cirq.LineQubit.range(3)
    full_circuit = cirq.Circuit(
        cirq.X(q0), teleport_correction(q0, q1, q2), cirq.measure(q2, key="out")
    )
    res = cirq.Simulator().run(full_circuit, repetitions=20)
    assert np.all(res.measurements["out"] == 1)


def test_if_else_and_elif_translation() -> None:
    @cirq.circuit_function
    def branch_prog(q0: cirq.LineQubit, q1: cirq.LineQubit):
        cirq.X(q0)
        m = cirq.measure(q0)
        if m == 0:
            cirq.X(q1)
        else:
            cirq.Y(q1)

    q0, q1 = cirq.LineQubit.range(2)
    c = branch_prog(q0, q1)
    if_ops = [op for op in c.all_operations() if isinstance(op, cirq.If)]
    assert len(if_ops) == 2

    res = cirq.Simulator().simulate(c)
    expected = cirq.Circuit(cirq.X(q0), cirq.Y(q1)).final_state_vector()
    np.testing.assert_allclose(res.final_state_vector, expected)


def test_set_variable_and_adaptive_rotation() -> None:
    @cirq.circuit_function
    def adaptive_phase(q0: cirq.LineQubit, q1: cirq.LineQubit):
        cirq.X(q0)
        m = cirq.measure(q0)
        angle = m * np.pi / 2
        angle += np.pi / 2
        cirq.Rx(rads=angle).on(q1)

    q0, q1 = cirq.LineQubit.range(2)
    c = adaptive_phase(q0, q1)
    set_var_ops = [op for op in c.all_operations() if isinstance(op, cirq.SetVariable)]
    assert len(set_var_ops) == 2

    res = cirq.Simulator().simulate(c)
    expected = cirq.Circuit(cirq.X(q0), cirq.Rx(rads=np.pi).on(q1)).final_state_vector()
    np.testing.assert_allclose(res.final_state_vector, expected)


def test_while_loop_repeat_until_success() -> None:
    @cirq.circuit_function
    def rus_prep(q_herald: cirq.LineQubit, q_target: cirq.LineQubit):
        cirq.H(q_herald)
        cirq.CNOT(q_herald, q_target)
        success = cirq.measure(q_herald)
        while success == 0:
            cirq.ResetChannel().on_each(q_herald, q_target)
            cirq.H(q_herald)
            cirq.CNOT(q_herald, q_target)
            success = cirq.measure(q_herald)

    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(rus_prep(q0, q1), cirq.measure(q1, key="target"))

    while_ops = [op for op in c.all_operations() if isinstance(op, cirq.While)]
    assert len(while_ops) == 1

    res = cirq.Simulator(seed=42).run(c, repetitions=15)
    assert np.all(res.records["target"] == 1)


def test_for_loops_repetitions_and_hardware_while() -> None:
    @cirq.circuit_function
    def repeat_x(q: cirq.LineQubit):
        for _ in range(5):
            cirq.X(q)

    q0 = cirq.LineQubit(0)
    c_rep = repeat_x(q0)
    circuit_ops = [op for op in c_rep.all_operations() if isinstance(op, cirq.CircuitOperation)]
    assert len(circuit_ops) == 1
    assert circuit_ops[0].repetitions == 5

    @cirq.circuit_function
    def symbolic_for(q: cirq.LineQubit):
        for k in range(1, 4):
            cirq.Rx(rads=k * 0.1).on(q)

    c_sym = symbolic_for(q0)
    assert any(isinstance(op, cirq.While) for op in c_sym.all_operations())
    assert any(isinstance(op, cirq.SetVariable) for op in c_sym.all_operations())


def test_match_statement_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="cirq.Switch"):

        @cirq.circuit_function
        def decode_syndrome(q0: cirq.LineQubit, syndrome: int):
            match syndrome:
                case 1:
                    cirq.X(q0)


def test_nested_circuit_function_emits_call_function_operation() -> None:
    @cirq.circuit_function
    def rot_step(q: cirq.LineQubit, angle: float):
        cirq.Rx(rads=angle).on(q)

    @cirq.circuit_function
    def two_steps(q: cirq.LineQubit):
        rot_step(q, 0.25 * np.pi)
        rot_step(q, 0.5 * np.pi)

    q0 = cirq.LineQubit(0)
    c = two_steps(q0)
    call_ops = [op for op in c.all_operations() if isinstance(op, cirq.CallFunctionOperation)]
    assert len(call_ops) == 2
    assert call_ops[0].circuit_function == rot_step

    res = cirq.Simulator().simulate(c)
    expected = cirq.Circuit(cirq.Rx(rads=0.75 * np.pi).on(q0)).final_state_vector()
    np.testing.assert_allclose(res.final_state_vector, expected, atol=1e-6)


def test_inline_circuit_function() -> None:
    @cirq.circuit_function(inline=True)
    def prep_plus(q: cirq.LineQubit):
        cirq.H(q)

    @cirq.circuit_function
    def main_prog(q: cirq.LineQubit):
        prep_plus(q)
        cirq.Z(q)

    q0 = cirq.LineQubit(0)
    c = main_prog(q0)
    assert not any(isinstance(op, cirq.CallFunctionOperation) for op in c.all_operations())
    assert list(c.all_operations()) == [cirq.H(q0), cirq.Z(q0)]


def test_bitwise_subscript_indexing() -> None:
    @cirq.circuit_function
    def parity_check(q0: cirq.LineQubit, q1: cirq.LineQubit, q_out: cirq.LineQubit):
        cirq.X(q0)
        cirq.X(q1)
        m = cirq.measure(q0, q1, key="m")
        if (m[0] ^ m[1]) == 0:  # type: ignore[index]
            cirq.X(q_out)

    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(parity_check(q0, q1, q2), cirq.measure(q2, key="out"))
    res = cirq.Simulator().run(c, repetitions=5)
    assert np.all(res.measurements["out"] == 1)


def test_list_of_line_and_grid_qubits() -> None:
    @cirq.circuit_function
    def ghz(qs: list[cirq.LineQubit]):
        cirq.H(qs[0])
        for i in range(len(qs) - 1):
            cirq.CNOT(qs[i], qs[i + 1])

    q0, q1, q2 = cirq.LineQubit.range(3)
    c3 = ghz([q0, q1, q2])
    assert c3 == cirq.FrozenCircuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.CNOT(q1, q2))
    assert ghz([q0, q1]) == cirq.FrozenCircuit(cirq.H(q0), cirq.CNOT(q0, q1))

    # Nested call passing a list of qubits
    @cirq.circuit_function
    def ghz_and_flip(qs: list[cirq.LineQubit]):
        ghz(qs)
        for q in qs:
            cirq.X(q)

    c_nested = ghz_and_flip([q0, q1, q2])
    call_ops = [
        op for op in c_nested.all_operations() if isinstance(op, cirq.CallFunctionOperation)
    ]
    assert len(call_ops) == 1
    assert call_ops[0].circuit_function.name == "ghz_3"

    # GridQubit sequence
    @cirq.circuit_function
    def hadamard_all_grid(qs: list[cirq.GridQubit]):
        for q in qs:
            cirq.H(q)

    gs = [cirq.GridQubit(0, 0), cirq.GridQubit(1, 2)]
    assert hadamard_all_grid(gs) == cirq.FrozenCircuit(cirq.H(gs[0]), cirq.H(gs[1]))
