# Copyright 2025 The Cirq Developers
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

import textwrap
import types
from typing import Any

import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.quantikz import CircuitToQuantikz, GATE_STYLES_COLORFUL
from cirq.contrib.quantikz.circuit_to_latex_quantikz import DEFAULT_PREAMBLE_TEMPLATE


def assert_has_quantikz_body(circuit: cirq.AbstractCircuit, expected: str, **kwargs: Any) -> None:
    doc = CircuitToQuantikz(circuit, **kwargs).generate_latex_document()
    body = doc.partition("\\begin{document}\n")[2].removesuffix("\n\\end{document}")
    assert body == textwrap.dedent(expected).strip()


def gate_cell(gate: cirq.Gate, **kwargs: Any) -> str:
    qubits = cirq.LineQubit.range(cirq.num_qubits(gate))
    doc = CircuitToQuantikz(cirq.Circuit(gate.on(*qubits)), **kwargs).generate_latex_document()
    return doc.split(" & ", maxsplit=2)[1]


class _StrGate(cirq.testing.SingleQubitGate):
    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


class _SymbolGate(cirq.testing.SingleQubitGate):
    def __init__(self, *symbols: str, exponent: Any = 1) -> None:
        self._symbols = symbols
        self._exponent = exponent

    def _circuit_diagram_info_(self, args: cirq.CircuitDiagramInfoArgs) -> cirq.CircuitDiagramInfo:
        return cirq.CircuitDiagramInfo(wire_symbols=self._symbols, exponent=self._exponent)

    def __str__(self) -> str:
        return "EmptySymGate"


class _SubCZ(cirq.CZPowGate):
    pass


class _SubZ(cirq.ZPowGate):
    pass


@pytest.mark.parametrize(
    ("circuit", "kwargs", "match"),
    [
        pytest.param(cirq.Circuit(), {}, "Input circuit cannot be empty.", id="empty"),
        pytest.param(
            cirq.Circuit(cirq.global_phase_operation(-1)),
            {},
            "Circuit contains no qubits.",
            id="no-qubits",
        ),
        pytest.param(
            cirq.Circuit(cirq.H(cirq.LineQubit(0))),
            {"fold_at": -1},
            "fold_at must be non-negative.",
            id="negative-fold",
        ),
    ],
)
def test_invalid_inputs_raise_value_error(
    circuit: cirq.Circuit, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        CircuitToQuantikz(circuit, **kwargs)


@pytest.mark.parametrize(
    "op",
    [
        cirq.If("a", cirq.CircuitOperation(cirq.FrozenCircuit(cirq.X(cirq.LineQubit(0))))),
        cirq.While("a", cirq.X(cirq.LineQubit(0))),
    ],
)
def test_unsupported_operation_raises_value_error(op: cirq.Operation) -> None:
    converter = CircuitToQuantikz(cirq.Circuit(op))
    with pytest.raises(ValueError, match="Only GateOperations are supported, got:"):
        converter.generate_latex_document()


def test_generate_latex_document() -> None:
    q = cirq.LineQubit(0)
    doc = CircuitToQuantikz(
        cirq.Circuit(cirq.H(q)),
        custom_preamble=r"\usepackage{mycustompackage}",
        custom_postamble=r"\end{tikzpicture}",
    ).generate_latex_document()
    assert doc == "\n".join(
        [
            DEFAULT_PREAMBLE_TEMPLATE.rstrip(),
            "% --- Custom Preamble Injection Point ---",
            r"\usepackage{mycustompackage}",
            "% --- End Custom Preamble ---",
            r"\begin{document}",
            r"\begin{quantikz}",
            r"\lstick{$q(0)$} & \gate[style={fill=yellow!20}]{H} & \qw",
            r"\end{quantikz}",
            "% --- Custom Postamble Start ---",
            r"\end{tikzpicture}",
            "% --- Custom Postamble End ---",
            r"\end{document}",
        ]
    )

    custom_doc = CircuitToQuantikz(cirq.FrozenCircuit(cirq.H(q))).generate_latex_document(
        preamble_template=r"\documentclass{article}"
    )
    assert custom_doc == textwrap.dedent(r"""
        \documentclass{article}
        % --- Custom Preamble Injection Point ---
        % --- End Custom Preamble ---
        \begin{document}
        \begin{quantikz}
        \lstick{$q(0)$} & \gate[style={fill=yellow!20}]{H} & \qw
        \end{quantikz}
        \end{document}
        """).strip()


@pytest.mark.parametrize(
    ("gate", "with_params", "without_params"),
    [
        (cirq.X, r"\gate[style={fill=blue!20}]{X}", None),
        (cirq.S, r"\gate[style={fill=green!20}]{S}", None),
        (cirq.S**-1, r"\gate[style={fill=green!20}]{S^{-1}}", r"\gate[style={fill=green!20}]{S}"),
        (cirq.XPowGate(exponent=1), r"\gate[style={fill=blue!20}]{X}", None),
        (cirq.XPowGate(exponent=1.0000000001), r"\gate[style={fill=blue!20}]{X}", None),
        (cirq.X**0.5, r"\gate[style={fill=green!20}]{X^{0.5}}", r"\gate[style={fill=green!20}]{X}"),
        (
            cirq.rx(2 * sympy.Symbol("theta")),
            r"\gate[style={fill=green!20}]{R_{X}(2 \theta)}",
            r"\gate[style={fill=green!20}]{R_{X}}",
        ),
        (
            cirq.FSimGate(np.pi / 2, sympy.Symbol("phi_1")),
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{fSim}(0.5\pi, phi\_1)}",
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{fSim}}",
        ),
        (
            cirq.PhasedXPowGate(phase_exponent=sympy.Symbol("p") ** 2, exponent=0.5),
            r"\gate{PhX(p**2)^{0.5}}",
            r"\gate{PhX}",
        ),
        (
            cirq.CNOT**0.5,
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{CX}^{0.5}}",
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{CX}}",
        ),
        (cirq.SWAP**0.5, r"\gate[wires=2]{\mathrm{SWAP}^{0.5}}", r"\gate[wires=2]{\mathrm{SWAP}}"),
        (cirq.TOFFOLI**0.12345, r"\gate[wires=3]{TOFFOLI^{0.12}}", r"\gate[wires=3]{TOFFOLI}"),
        (
            cirq.depolarize(0.01),
            r"\gate[style={fill=red!20}]{D(0.01)}",
            r"\gate[style={fill=red!20}]{D}",
        ),
        (cirq.WaitGate(cirq.Duration(nanos=10)), r"\gate{WaitGate(10 ns)}", r"\gate{WaitGate}"),
        (_StrGate("FooGate()**1.0"), r"\gate{Foo}", None),
        (_StrGate("CZ**a_1"), r"\gate{\mathrm{CZ}^{a\_1}}", r"\gate{\mathrm{CZ}}"),
        (_SymbolGate("CZ**a_1"), r"\gate{\mathrm{CZ}^{a\_1}}", r"\gate{\mathrm{CZ}}"),
        (_SymbolGate(r"\beta**a_1"), r"\gate{\beta^{a\_1}}", r"\gate{\beta}"),
        (_SymbolGate(r"x_1**\beta"), r"\gate{x\_1^{\beta}}", r"\gate{x\_1}"),
        (_SymbolGate("G", exponent="k_1"), r"\gate{G^{k\_1}}", r"\gate{G}"),
        (_SymbolGate("A^2", exponent=0.5), r"\gate{{A^2}^{0.5}}", r"\gate{A}"),
        (_SymbolGate("G(p^2)", exponent=0.5), r"\gate{G(p^2)^{0.5}}", r"\gate{G}"),
        (_SymbolGate(), r"\gate{EmptySym}", None),
        (
            cirq.rx(0.123456).controlled(1, control_values=[0]),
            r"\gate[wires=2]{C0R_{X}(0.04\pi)}",
            r"\gate[wires=2]{C0R_{X}}",
        ),
        (
            cirq.X.controlled(control_values=cirq.SumOfProducts([[0, 1], [1, 0]])),
            r"\gate[wires=3]{C\_01\_10X}",
            None,
        ),
        (cirq.MatrixGate(np.eye(2)).controlled(1), r"\gate[wires=2]{CMatrix}", None),
        (
            cirq.CliffordGate.from_clifford_tableau(cirq.CliffordTableau(1)),
            r"\gate{Clifford}",
            None,
        ),
        (
            cirq.PauliStringPhasor(
                cirq.X(cirq.LineQubit(0)) * cirq.Y(cirq.LineQubit(1)), exponent_neg=0.5
            ).gate,
            r"\gate[wires=2]{(+XY)^{0.5}}",
            r"\gate[wires=2]{(+XY)}",
        ),
        (cirq.MatrixGate(cirq.unitary(cirq.X), name="sub:U"), r"\gate{{sub:U}}", None),
        (
            _SubCZ(exponent=0.5),
            r"\gate[wires=2]{\mathrm{CZ}^{0.5}}",
            r"\gate[wires=2]{\mathrm{CZ}}",
        ),
    ],
)
def test_gate_label(gate: cirq.Gate, with_params: str, without_params: str | None) -> None:
    assert gate_cell(gate, show_parameters=True) == with_params
    assert gate_cell(gate, show_parameters=False) == (without_params or with_params)


@pytest.mark.parametrize(
    ("exponent", "precision", "expected"),
    [
        (0.12345, 3, r"X^{0.123}"),
        (1e-5, 6, r"X^{0.00001}"),
        (0.999, 2, r"X^{1}"),
        (np.float32(0.123456), 2, r"X^{0.12}"),
        (sympy.Integer(10**20 + 1), 2, f"X^{{{10**20 + 1}}}"),
        (sympy.Rational(1, 3), 2, r"X^{0.33}"),
        (sympy.Symbol("a_1"), 2, r"X^{a_{1}}"),
        (sympy.Symbol("a") ** 2 + sympy.Symbol("b") ** 3, 2, r"X^{a^{2} + b^{3}}"),
    ],
)
def test_exponent(exponent: Any, precision: int, expected: str) -> None:
    cell = gate_cell(cirq.XPowGate(exponent=exponent), float_precision_exps=precision)
    assert cell == rf"\gate[style={{fill=green!20}}]{{{expected}}}"


@pytest.mark.parametrize(
    ("gate", "kwargs", "expected"),
    [
        pytest.param(
            cirq.rx(0.5),
            {"float_precision_angles": 3},
            r"\gate[style={fill=green!20}]{R_{X}(0.159\pi)}",
            id="rx",
        ),
        pytest.param(
            cirq.PhasedXPowGate(phase_exponent=0.12345, exponent=0.6789),
            {"float_precision_angles": 2, "float_precision_exps": 3},
            r"\gate{PhX(0.12)^{0.679}}",
            id="phased-x",
        ),
        pytest.param(
            _SubZ(exponent=0.501),
            {"float_precision_angles": 2, "float_precision_exps": 3},
            r"\gate{Z^{0.501}}",
            id="sub-z",
        ),
    ],
)
def test_float_precision_angles(gate: cirq.Gate, kwargs: dict[str, int], expected: str) -> None:
    assert gate_cell(gate, **kwargs) == expected


def test_two_qubit_gates() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    ideal = cirq.Circuit(
        cirq.CNOT(q0, q1),
        cirq.CNOT(q1, q0),
        cirq.CZ(q1, q0) ** 1.0000000001,
        _SubCZ(exponent=1)(q1, q0),
        cirq.SWAP(q1, q0),
    )
    assert_has_quantikz_body(
        ideal,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \ctrl{1} & \targ{} & \ctrl{1} & \ctrl{1} & \swap{1} & \qw \\
        \lstick{$q(1)$} & \targ{} & \ctrl{-1} & \control{} & \control{} & \targX{} & \qw
        \end{quantikz}
        """,
    )


def test_measurement() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.H(q1), cirq.measure(q0, q2, q3, key="m_0"))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \qw & \meter[style={fill=gray!20}]{m\_0} & \qw \\
        \lstick{$q(1)$} & \gate[style={fill=yellow!20}]{H} & \qw & \qw \\
        \lstick{$q(2)$} & \qw & \meter[style={fill=gray!20}]{} \vqw{-2} & \qw \\
        \lstick{$q(3)$} & \qw & \meter[style={fill=gray!20}]{} \vqw{-1} & \qw
        \end{quantikz}
        """,
    )


def test_classical_controls() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    pathed_key = cirq.MeasurementKey.parse_serialized("sub:k")
    circuit = cirq.Circuit(
        cirq.Moment(cirq.measure(q0, key=pathed_key)),
        cirq.Moment(cirq.X(q1).with_classical_controls(pathed_key)),
        cirq.Moment(cirq.Z(q1).with_classical_controls(pathed_key).with_tags("t")),
        cirq.Moment(cirq.If(pathed_key, cirq.Y(q1))),
    )
    converter = CircuitToQuantikz(circuit, gate_styles={})
    assert converter.generate_latex_document() == converter.generate_latex_document()
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \meter{{sub:k}} & \control{} & \control{} & \control{} & \qw \\
        \lstick{$q(1)$} & \qw & \gate{X} \vcw{-1} & \gate{Z} \vcw{-1} & \gate{Y} \vcw{-1} & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )
    # Control below a multi-qubit gate attaches to its bottom wire; multiple controls and
    # Pauli-string measurements connect to all corresponding measurement wires.
    multi_circuit = cirq.Circuit(
        cirq.Moment(
            cirq.measure_single_paulistring(cirq.X(q0) * cirq.Z(q1), key="p"),
            cirq.measure(q3, key="m3"),
        ),
        cirq.Moment(cirq.CNOT(q2, q0).with_classical_controls("m3")),
        cirq.Moment(cirq.X(q2).with_classical_controls("p", "m3")),
    )
    assert_has_quantikz_body(
        multi_circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \gate[wires=2]{M(X)('p')} & \targ{} & \control{} & \qw \\
        \lstick{$q(1)$} & \qw & \qw & \control{} & \qw \\
        \lstick{$q(2)$} & \qw & \ctrl{-2} \vcw{1} & \gate{X} \vcw{-2} \vcw{-1} \vcw{1} & \qw \\
        \lstick{$q(3)$} & \meter{m3} & \control{} & \control{} & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )


def test_classical_controls_repeated_key() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    first_a = cirq.KeyCondition(cirq.MeasurementKey("a"), index=0)
    circuit = cirq.Circuit(
        cirq.Moment(cirq.measure(q0, key="a")),
        cirq.Moment(cirq.X(q1).with_classical_controls("a")),
        cirq.Moment(cirq.measure(q2, key="a")),
        cirq.Moment(cirq.Z(q1).with_classical_controls("a")),
        cirq.Moment(cirq.Y(q1).with_classical_controls(first_a)),
    )
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$0$} & \meter{a} & \control{} & \qw & \qw & \control{} & \qw \\
        \lstick{$1$} & \qw & \gate{X} \vcw{-1} & \qw & \gate{Z} \vcw{1} & \gate{Y} \vcw{-1} & \qw \\
        \lstick{$2$} & \qw & \qw & \meter{a} & \control{} & \qw & \qw
        \end{quantikz}
        """,
        wire_labels="index",
        gate_styles={},
    )


@pytest.mark.parametrize(
    ("circuit", "match", "expected"),
    [
        pytest.param(
            cirq.Circuit(
                cirq.measure(cirq.LineQubit(0), key="a"),
                cirq.Y(cirq.LineQubit(1)).with_classical_controls(
                    cirq.SympyCondition(sympy.Symbol("a") > 0)
                ),
            ),
            "Unsupported classical control condition",
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \meter{a} & \qw & \qw \\
            \lstick{$q(1)$} & \qw & \gate{Y} & \qw
            \end{quantikz}
            """,
            id="sympy-condition",
        ),
        pytest.param(
            cirq.Circuit(
                cirq.Moment(
                    cirq.measure(cirq.LineQubit(0), key="a"),
                    cirq.X(cirq.LineQubit(1)).with_classical_controls("a"),
                )
            ),
            "Classical control key 'a' has no matching prior",
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \meter{a} & \qw \\
            \lstick{$q(1)$} & \gate{X} & \qw
            \end{quantikz}
            """,
            id="same-moment",
        ),
        pytest.param(
            cirq.Circuit(
                cirq.measure(cirq.LineQubit(0), key="a"),
                cirq.X(cirq.LineQubit(1)).with_classical_controls(
                    cirq.KeyCondition(cirq.MeasurementKey("a"), index=5)
                ),
            ),
            r"Classical control key 'a\[5\]' has no matching prior",
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \meter{a} & \qw & \qw \\
            \lstick{$q(1)$} & \qw & \gate{X} & \qw
            \end{quantikz}
            """,
            id="index-out-of-range",
        ),
        pytest.param(
            cirq.Circuit(
                cirq.measure(cirq.LineQubit(1), key="m1"),
                cirq.ISWAP(cirq.LineQubit(0), cirq.LineQubit(2)).with_classical_controls("m1"),
            ),
            "overlaps",
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \qw & \gate[wires=3]{i\mathrm{SWAP}} & \qw \\
            \lstick{$q(1)$} & \meter{m1} & \qw & \qw \\
            \lstick{$q(2)$} & \qw & \qw & \qw
            \end{quantikz}
            """,
            id="interior-overlap",
        ),
    ],
)
def test_classical_controls_warnings(circuit: cirq.Circuit, match: str, expected: str) -> None:
    with pytest.warns(UserWarning, match=match) as record:
        assert_has_quantikz_body(circuit, expected, gate_styles={})
    assert len(record) == 1


def test_classical_control_overlap_splits_moment() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.measure(q2, key="a"),
        cirq.Moment(cirq.X(q0).with_classical_controls("a"), cirq.ISWAP(q1, q2)),
    )
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \qw & \gate{X} \vcw{2} & \qw & \qw \\
        \lstick{$q(1)$} & \qw & \qw & \gate[wires=2]{i\mathrm{SWAP}} & \qw \\
        \lstick{$q(2)$} & \meter{a} & \control{} & \qw & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )


def test_fold_at() -> None:
    # Folding counts moments even when a moment splits into multiple columns.
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment(cirq.CZ(q1, q2), cirq.CZ(q0, q3)), cirq.H(q0), cirq.X(q0))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \qw & \ctrl{3} & \gate{H} & \qw & \rstick{$q(0)$} \\
        \lstick{$q(1)$} & \ctrl{1} & \qw & \qw & \qw & \rstick{$q(1)$} \\
        \lstick{$q(2)$} & \control{} & \qw & \qw & \qw & \rstick{$q(2)$} \\
        \lstick{$q(3)$} & \qw & \control{} & \qw & \qw & \rstick{$q(3)$}
        \end{quantikz}

        \vspace{1em}

        \begin{quantikz}
        \lstick{$q(0)$} & \gate{X} & \qw & \rstick{$q(0)$} \\
        \lstick{$q(1)$} & \qw & \qw & \rstick{$q(1)$} \\
        \lstick{$q(2)$} & \qw & \qw & \rstick{$q(2)$} \\
        \lstick{$q(3)$} & \qw & \qw & \rstick{$q(3)$}
        \end{quantikz}
        """,
        fold_at=2,
        gate_styles={},
    )
    unfolded = CircuitToQuantikz(circuit, fold_at=0).generate_latex_document()
    assert unfolded.count(r"\begin{quantikz}") == 1
    assert r"\rstick" not in unfolded


@pytest.mark.parametrize(
    ("wire_labels", "expected_sticks"),
    [
        ("q", (r"$q_{0}$", r"$q_{1}$", r"$q_{2}$")),
        ("index", (r"$0$", r"$1$", r"$2$")),
        ("unknown", (r"$q(4, 3)$", r"$q(10)$", r"$a\_b$")),
    ],
)
def test_wire_labels(wire_labels: str, expected_sticks: tuple[str, str, str]) -> None:
    q0, q1, q2 = cirq.GridQubit(4, 3), cirq.LineQubit(10), cirq.NamedQubit("a_b")
    circuit = cirq.Circuit(cirq.H(q0), cirq.X(q1), cirq.Z(q2))
    s0, s1, s2 = expected_sticks
    assert_has_quantikz_body(
        circuit,
        rf"""
        \begin{{quantikz}}
        \lstick{{{s0}}} & \gate{{H}} & \qw \\
        \lstick{{{s1}}} & \gate{{X}} & \qw \\
        \lstick{{{s2}}} & \gate{{Z}} & \qw
        \end{{quantikz}}
        """,
        wire_labels=wire_labels,
        gate_styles={},
    )


def test_qubit_order() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X.on_each(q0, q1, q2))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(2)$} & \gate[style={fill=blue!20}]{X} & \qw \\
        \lstick{$q(1)$} & \gate[style={fill=blue!20}]{X} & \qw \\
        \lstick{$q(0)$} & \gate[style={fill=blue!20}]{X} & \qw
        \end{quantikz}
        """,
        qubit_order=[q2, q1, q0],
    )


def test_data_fields_escape_latex_metacharacters() -> None:
    q0 = cirq.NamedQubit(r"\input{/etc/passwd}")
    q1 = cirq.NamedQubit("q#1$2%3&4{5}~6^7_8\r\n\f\v\x009")
    q2 = cirq.NamedQubit("q_π")
    circuit = cirq.Circuit(
        cirq.measure(q0, key=r"\input{/etc/passwd}"),
        cirq.measure(q1, key="m%1&2#3$4{5}~6^7_8\r\n\f\v\x009"),
        cirq.measure(q2, key="m_π"),
    )
    esc_input = r"\text{\textbackslash}input\{/etc/passwd\}"
    esc_q1 = r"q\#1\$2\%3\&4\{5\}\text{\textasciitilde}6\text{\textasciicircum}7\_8     9"
    esc_m1 = r"m\%1\&2\#3\$4\{5\}\text{\textasciitilde}6\text{\textasciicircum}7\_8     9"
    assert_has_quantikz_body(
        circuit,
        rf"""
        \begin{{quantikz}}
        \lstick{{${esc_input}$}} & \meter{{{esc_input}}} & \qw \\
        \lstick{{${esc_q1}$}} & \meter{{{esc_m1}}} & \qw \\
        \lstick{{$q\_\ensuremath{{\pi}}$}} & \meter{{m\_\ensuremath{{\pi}}}} & \qw
        \end{{quantikz}}
        """,
        gate_styles={},
    )


def test_options_and_styles() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    assert_has_quantikz_body(
        cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.CZ(q0, q1), cirq.SWAP(q0, q1)),
        "\n".join(
            [
                r"\begin{quantikz}[column sep=1em, row sep=0.5em]",
                (
                    r"\lstick{$q(0)$} & \gate[style={fill=red!20}]{\tilde{H}_1} "
                    r"& \control[style={draw=red}]{} \vqw{1} "
                    r"& \control[style={draw=blue}]{} \vqw{1} "
                    r"& \targX[style={draw=green}]{} \vqw{1} & \qw \\"
                ),
                (
                    r"\lstick{$q(1)$} & \qw & \targ[style={draw=red}]{} "
                    r"& \control[style={draw=blue}]{} & \targX[style={draw=green}]{} & \qw"
                ),
                r"\end{quantikz}",
            ]
        ),
        quantikz_options="column sep=1em, row sep=0.5em",
        gate_styles={
            "H": "style={fill=red!20}",
            "CXideal": "style={draw=red}",
            "CZideal": "style={draw=blue}",
            "Swapideal": "style={draw=green}",
        },
        gate_name_map={"H": r"\tilde{H}_1"},
    )
    # Mapping inputs are accepted and gate_styles dicts are copied defensively.
    mutable_styles = {"H": "style={fill=red!20}"}
    converter = CircuitToQuantikz(
        cirq.Circuit(cirq.H(q0)),
        gate_styles=mutable_styles,
        gate_name_map=types.MappingProxyType({"H": "Hadamard"}),
    )
    mutable_styles["H"] = "style={fill=blue!20}"
    assert r"\gate[style={fill=red!20}]{Hadamard}" in converter.generate_latex_document()
    default_converter = CircuitToQuantikz(cirq.Circuit(cirq.H(q0)))
    default_converter.gate_styles["H"] = "style={fill=black!20}"
    assert GATE_STYLES_COLORFUL["H"] == "style={fill=yellow!20}"
    phx = cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5)
    assert gate_cell(phx, gate_name_map={"PhX": r"\phi_X"}) == r"\gate{\phi_X(0.25)^{0.5}}"
    assert (
        gate_cell(phx, gate_name_map={"PhX": r"\phi_X"}, show_parameters=False) == r"\gate{\phi_X}"
    )


def test_global_phase_warns() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.global_phase_operation(-1), cirq.X(q) ** 1.5)
    with pytest.warns(UserWarning, match=r"Skipping .*no qubits\.") as record:
        assert_has_quantikz_body(
            circuit,
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \gate[style={fill=green!20}]{X^{1.5}} & \qw
            \end{quantikz}
            """,
        )
    assert len(record) == 1
