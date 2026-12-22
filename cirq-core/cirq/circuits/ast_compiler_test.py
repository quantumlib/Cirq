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
    def make_bell(q0: cirq.LineQubit, q1: cirq.LineQubit):  # pragma: no cover
        """Creates a Bell state."""
        cirq.H(q0)
        cirq.CNOT(q0, q1)

    assert isinstance(make_bell, cirq.CircuitFunction)
    assert make_bell.name == "make_bell"
    assert make_bell.function_params == (sympy.Symbol("q0"), sympy.Symbol("q1"))
    assert make_bell.specialize() is make_bell
    cirq.testing.assert_equivalent_repr(make_bell)
    assert cirq.read_json(json_text=cirq.to_json(make_bell)) == make_bell

    a, b = cirq.LineQubit.range(2)
    assert make_bell(a, b) == cirq.FrozenCircuit(cirq.H(a), cirq.CNOT(a, b))
    assert make_bell(3, 4) == cirq.FrozenCircuit(
        cirq.H(cirq.LineQubit(3)), cirq.CNOT(cirq.LineQubit(3), cirq.LineQubit(4))
    )

    @cirq.circuit_function(name="custom_bell")
    def make_bell_yield(q0: cirq.LineQubit, q1: cirq.LineQubit):  # pragma: no cover
        yield cirq.H(q0)
        return cirq.CNOT(q0, q1)

    assert make_bell_yield.name == "custom_bell"
    assert make_bell_yield(a, b) == cirq.FrozenCircuit(cirq.H(a), cirq.CNOT(a, b))


def test_grid_qubit_and_parameter_defaults() -> None:
    @cirq.circuit_function
    def grid_rot(q: cirq.GridQubit, theta: float = 0.5):  # pragma: no cover
        cirq.X(q) ** theta

    assert grid_rot.function_params == (
        sympy.Symbol("q_row"),
        sympy.Symbol("q_col"),
        sympy.Symbol("theta"),
    )
    cirq.testing.assert_equivalent_repr(grid_rot)
    g = cirq.GridQubit(1, 2)
    assert grid_rot(g) == cirq.FrozenCircuit(cirq.X(g) ** 0.5)
    assert grid_rot(g, 0.25) == cirq.FrozenCircuit(cirq.X(g) ** 0.25)
    assert grid_rot((1, 2), 0.25) == cirq.FrozenCircuit(cirq.X(g) ** 0.25)
    vq = cirq.VariableGridQid(sympy.Symbol("r"), sympy.Symbol("c"))
    assert grid_rot(vq, 0.25) == cirq.FrozenCircuit(cirq.X(vq) ** 0.25)
    assert grid_rot(q=g, theta=sympy.Symbol("alpha")) == cirq.FrozenCircuit(
        cirq.X(g) ** sympy.Symbol("alpha")
    )


def test_parameter_annotation_and_call_validation() -> None:
    with pytest.raises(TypeError, match="must have a type annotation"):

        @cirq.circuit_function
        def missing_annotation(q):  # pragma: no cover
            cirq.H(q)

    with pytest.raises(TypeError, match="Unsupported type annotation"):

        @cirq.circuit_function
        def unsupported_annotation(q: cirq.Qid):  # pragma: no cover
            cirq.H(q)

    @cirq.circuit_function
    def simple_line(q: cirq.LineQubit, x: float):  # pragma: no cover
        cirq.X(q) ** x

    with pytest.raises(TypeError, match="Expected LineQubit"):
        simple_line("bad", 0.5)
    with pytest.raises(TypeError, match="takes at most 2"):
        simple_line(0, 0.5, 1.0)  # pylint: disable=too-many-function-args
    with pytest.raises(TypeError, match="duplicate parameters"):
        simple_line(0, q=1)  # pylint: disable=no-value-for-parameter
    with pytest.raises(TypeError, match="unrecognized keyword arguments"):
        simple_line(0, 0.5, extra=1)
    with pytest.raises(TypeError, match="missing required argument"):
        simple_line(0)  # pylint: disable=no-value-for-parameter
    with pytest.raises(ValueError, match="no sequence parameters to specialize"):
        simple_line.specialize(2)

    @cirq.circuit_function
    def simple_grid(q: cirq.GridQubit):  # pragma: no cover
        cirq.H(q)

    with pytest.raises(TypeError, match="Expected GridQubit"):
        simple_grid("bad")


def test_measurement_auto_key_and_if_statement() -> None:
    @cirq.circuit_function
    def teleport_correction(  # pragma: no cover
        q_msg: cirq.LineQubit, q_anc: cirq.LineQubit, q_target: cirq.LineQubit
    ):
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


def test_if_else_and_static_if() -> None:
    apply_x = True

    @cirq.circuit_function
    def branch_prog(q0: cirq.LineQubit, q1: cirq.LineQubit):  # pragma: no cover
        pass  # noqa: PIE790
        if apply_x:
            cirq.X(q0)
        else:
            cirq.Z(q0)
        m = cirq.measure(q0)
        if m == 0:
            cirq.X(q1)
        else:
            cirq.Y(q1)
        return  # noqa: PLR1711

    q0, q1 = cirq.LineQubit.range(2)
    c = branch_prog(q0, q1)
    if_ops = [op for op in c.all_operations() if isinstance(op, cirq.If)]
    assert len(if_ops) == 2

    res = cirq.Simulator().simulate(c)
    expected = cirq.Circuit(cirq.X(q0), cirq.Y(q1)).final_state_vector()
    np.testing.assert_allclose(res.final_state_vector, expected)


def test_set_variable_and_expressions() -> None:
    @cirq.circuit_function
    def adaptive_phase(q0: cirq.LineQubit, q1: cirq.LineQubit):  # pragma: no cover
        cirq.X(q0)
        m = cirq.measure(q0)
        angle: float = m * np.pi / 2
        angle += np.pi / 2
        cirq.Rx(rads=angle).on(q1)

    q0, q1 = cirq.LineQubit.range(2)
    c = adaptive_phase(q0, q1)
    set_var_ops = [op for op in c.all_operations() if isinstance(op, cirq.SetVariable)]
    assert len(set_var_ops) == 2

    res = cirq.Simulator().simulate(c)
    expected = cirq.Circuit(cirq.X(q0), cirq.Rx(rads=np.pi).on(q1)).final_state_vector()
    np.testing.assert_allclose(res.final_state_vector, expected)

    @cirq.circuit_function
    def expr_coverage(q: cirq.LineQubit, x: int):  # pragma: no cover
        uninit: int
        uninit ^= 1  # noqa: F821
        y = +1 + (-1)
        flag = (1 < 2 <= 3) and (False or not False) and (1 in [1, 2])
        _ = (1, 2), [3, 4], {5, 6}, {"a": 7}
        [1, 2]  # noqa: B018
        _ = [cirq.I(q) for _ in range(1) if flag]
        sym_cond = (0 <= x < 5) and (x == 1 or x != 2) and not (x > 10)
        sym_bits = ((x == 1) & (x != 2)) | ((x ^ 1) == 0)
        if sym_cond and sym_bits:
            cirq.X(q) if flag else cirq.Z(q)
        if y == 0:
            cirq.I(q)

    c_expr = expr_coverage(q0, 1)
    assert any(isinstance(op, cirq.If) for op in c_expr.all_operations())


def test_while_loop_repeat_until_success() -> None:
    @cirq.circuit_function
    def rus_prep(q_herald: cirq.LineQubit, q_target: cirq.LineQubit):  # pragma: no cover
        cirq.H(q_herald)
        cirq.CNOT(q_herald, q_target)
        success = cirq.measure(q_herald)
        while success == 0:
            cirq.ResetChannel().on_each(q_herald, q_target)
            cirq.H(q_herald)
            cirq.CNOT(q_herald, q_target)
            success = cirq.measure(q_herald)
        while loop_var == 0:  # type: ignore[has-type]  # noqa: F821
            loop_var = 1  # noqa: F841
            cirq.I(q_target)

    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(rus_prep(q0, q1), cirq.measure(q1, key="target"))

    while_ops = [op for op in c.all_operations() if isinstance(op, cirq.While)]
    assert len(while_ops) == 2

    c_rus_only = cirq.Circuit(
        [op for op in c.all_operations() if not isinstance(op, cirq.While) or len(op.qubits) == 2]
    )
    assert len(c_rus_only) >= 1

    # Run the first while loop (RUS) by testing a standalone RUS function
    @cirq.circuit_function
    def rus_only(q_herald: cirq.LineQubit, q_target: cirq.LineQubit):  # pragma: no cover
        cirq.H(q_herald)
        cirq.CNOT(q_herald, q_target)
        success = cirq.measure(q_herald)
        while success == 0:
            cirq.ResetChannel().on_each(q_herald, q_target)
            cirq.H(q_herald)
            cirq.CNOT(q_herald, q_target)
            success = cirq.measure(q_herald)

    res = cirq.Simulator(seed=42).run(
        cirq.Circuit(rus_only(q0, q1), cirq.measure(q1, key="target")), repetitions=15
    )
    assert np.all(res.records["target"] == 1)


def test_for_loops_repetitions_and_hardware_while() -> None:
    @cirq.circuit_function
    def repeat_x(q: cirq.LineQubit):  # pragma: no cover
        for _ in range(5):
            cirq.X(q)

    q0 = cirq.LineQubit(0)
    c_rep = repeat_x(q0)
    circuit_ops = [op for op in c_rep.all_operations() if isinstance(op, cirq.CircuitOperation)]
    assert len(circuit_ops) == 1
    assert circuit_ops[0].repetitions == 5

    @cirq.circuit_function
    def symbolic_for(q: cirq.LineQubit):  # pragma: no cover
        for k in range(1, 3):
            cirq.Rx(rads=k * 0.1).on(q)
        for k in range(1, 5, 2):
            cirq.Rx(rads=k * 0.1).on(q)

    c_sym = symbolic_for(q0)
    assert any(isinstance(op, cirq.While) for op in c_sym.all_operations())
    assert any(isinstance(op, cirq.SetVariable) for op in c_sym.all_operations())

    @cirq.circuit_function
    def unrolled_int_for(q: cirq.LineQubit):  # pragma: no cover
        for k in range(2):
            qs_inner = cirq.LineQubit.range(k + 1)
            cirq.X(qs_inner[-1])

    assert unrolled_int_for(q0) == cirq.FrozenCircuit(
        cirq.X(cirq.LineQubit(0)), cirq.X(cirq.LineQubit(1))
    )


def test_match_statement_and_error_cases() -> None:
    with pytest.raises(NotImplementedError, match="cirq.Switch"):

        @cirq.circuit_function
        def decode_syndrome(q0: cirq.LineQubit, syndrome: int):  # pragma: no cover
            match syndrome:
                case 1:
                    cirq.X(q0)

    with pytest.raises(NameError, match="not defined"):

        @cirq.circuit_function
        def undef_name(q: cirq.LineQubit):  # pragma: no cover
            cirq.X(missing_var)  # type: ignore[name-defined]  # noqa: F821

    with pytest.raises(ValueError, match="Ternary expressions"):

        @cirq.circuit_function
        def bad_ternary(q: cirq.LineQubit, x: int):  # pragma: no cover
            cirq.X(q) if x == 1 else cirq.Z(q)

    with pytest.raises(ValueError, match="Cannot unpack"):

        @cirq.circuit_function
        def bad_unpack(q: cirq.LineQubit):  # pragma: no cover
            _, _ = [1, 2, 3]  # type: ignore[misc]

    with pytest.raises(ValueError, match="range\\(\\) expects 1 to 3 arguments"):

        @cirq.circuit_function
        def bad_range(q: cirq.LineQubit):  # pragma: no cover
            for _ in range(1, 2, 3, 4):  # type: ignore[call-overload]
                cirq.X(q)

    with pytest.raises(ValueError, match="Could not find FunctionDef"):
        cirq.circuit_function(lambda q: q)

    with pytest.raises(TypeError, match="Cannot convert value of type 'str'"):

        @cirq.circuit_function
        def bad_sympy_str(q: cirq.LineQubit, x: int):  # pragma: no cover
            if x == "evil()":
                cirq.X(q)


def test_nested_circuit_function_and_plain_circuit_function() -> None:
    @cirq.circuit_function
    def rot_step(q: cirq.LineQubit, angle: float):  # pragma: no cover
        cirq.Rx(rads=angle).on(q)

    plain_theta = sympy.Symbol("theta")
    plain_q = cirq.VariableLineQid(sympy.Symbol("q"))
    plain_cf = cirq.CircuitFunction("plain_rz", cirq.Circuit(cirq.Rz(rads=plain_theta).on(plain_q)))

    @cirq.circuit_function
    def two_steps(q: cirq.LineQubit):  # pragma: no cover
        q_alias = q
        args_tuple = (q_alias,)
        kw_dict = {"angle": 0.25 * np.pi}
        rot_step(*args_tuple, **kw_dict)
        rot_step(q_alias, 0.5 * np.pi)
        plain_cf(cirq.LineQubit(0), 0.1)
        plain_cf(q_alias, 0.2)

    q0 = cirq.LineQubit(0)
    c = two_steps(q0)
    call_ops = [op for op in c.all_operations() if isinstance(op, cirq.CallFunctionOperation)]
    assert len(call_ops) == 4
    assert call_ops[0].circuit_function == rot_step
    assert call_ops[2].circuit_function == plain_cf


def test_inline_circuit_function() -> None:
    @cirq.circuit_function(inline=True)
    def prep_plus(q: cirq.LineQubit):  # pragma: no cover
        cirq.H(q)

    @cirq.circuit_function
    def main_prog(q: cirq.LineQubit):  # pragma: no cover
        prep_plus(q)
        cirq.Z(q)

    q0 = cirq.LineQubit(0)
    c = main_prog(q0)
    assert not any(isinstance(op, cirq.CallFunctionOperation) for op in c.all_operations())
    assert list(c.all_operations()) == [cirq.H(q0), cirq.Z(q0)]


def test_bitwise_subscript_indexing() -> None:
    @cirq.circuit_function
    def parity_check(  # pragma: no cover
        q0: cirq.LineQubit, q1: cirq.LineQubit, q_out: cirq.LineQubit
    ):
        cirq.X(q0)
        cirq.X(q1)
        m = cirq.measure(q0, q1, key="m")
        if (m[0] ^ m[1]) == 0:  # type: ignore[index]
            cirq.X(q_out)

    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(parity_check(q0, q1, q2), cirq.measure(q2, key="out"))
    res = cirq.Simulator().run(c, repetitions=5)
    assert np.all(res.measurements["out"] == 1)


def test_list_of_line_and_grid_qubits_and_unpacking() -> None:
    @cirq.circuit_function
    def ghz(qs: list[cirq.LineQubit]):  # pragma: no cover
        cirq.H(qs[0])
        for i in range(len(qs) - 1):
            cirq.CNOT(qs[i], qs[i + 1])
        sub = qs[1:3:1]
        q_a, q_b = sub
        cirq.Z(q_a)
        cirq.Z(q_b)

    q0, q1, q2 = cirq.LineQubit.range(3)
    c3 = ghz([q0, q1, q2])
    assert c3 == cirq.FrozenCircuit(
        cirq.H(q0), cirq.CNOT(q0, q1), cirq.CNOT(q1, q2), cirq.Z(q1), cirq.Z(q2)
    )

    with pytest.raises(ValueError, match="expects 1 sequence length"):
        ghz.specialize(1, 2)
    with pytest.raises(TypeError, match="Expected a sequence of qubits"):
        ghz(123)

    @cirq.circuit_function
    def ghz_and_flip(qs: list[cirq.LineQubit]):  # pragma: no cover
        ghz(qs)
        for q in qs:
            cirq.X(q)

    c_nested = ghz_and_flip([q0, q1, q2])
    call_ops = [
        op for op in c_nested.all_operations() if isinstance(op, cirq.CallFunctionOperation)
    ]
    assert len(call_ops) == 1
    assert call_ops[0].circuit_function.name == "ghz_3"

    @cirq.circuit_function
    def hadamard_all_grid(qs: list[cirq.GridQubit]):  # pragma: no cover
        for q in qs:
            cirq.H(q)

    gs = [cirq.GridQubit(0, 0), cirq.GridQubit(1, 2)]
    assert hadamard_all_grid(gs) == cirq.FrozenCircuit(cirq.H(gs[0]), cirq.H(gs[1]))
    with pytest.raises(TypeError, match="Expected a sequence of qubits"):
        hadamard_all_grid(123)
