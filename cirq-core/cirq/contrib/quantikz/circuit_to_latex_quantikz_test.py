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
from typing import Any

import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.quantikz.circuit_to_latex_quantikz import (
    CircuitToQuantikz,
    DEFAULT_PREAMBLE_TEMPLATE,
)


def assert_has_quantikz_body(circuit: cirq.Circuit, expected: str, **kwargs: Any) -> None:
    doc = CircuitToQuantikz(circuit, **kwargs).generate_latex_document()
    body = doc.partition("\\begin{document}\n")[2].removesuffix("\n\\end{document}")
    assert body == textwrap.dedent(expected).strip()


def gate_cell(gate: cirq.Gate, **kwargs: Any) -> str:
    qubits = cirq.LineQubit.range(cirq.num_qubits(gate))
    doc = CircuitToQuantikz(cirq.Circuit(gate.on(*qubits)), **kwargs).generate_latex_document()
    return doc.split(" & ", maxsplit=2)[1]


class _StrGate(cirq.Gate):
    def __init__(self, text: str) -> None:
        self._text = text

    def _num_qubits_(self) -> int:
        return 1

    def __str__(self) -> str:
        return self._text


class _SymbolGate(cirq.Gate):
    def __init__(self, symbol: str) -> None:
        self._symbol = symbol

    def _num_qubits_(self) -> int:
        return 1

    def _circuit_diagram_info_(self, args: cirq.CircuitDiagramInfoArgs) -> cirq.CircuitDiagramInfo:
        return cirq.CircuitDiagramInfo(wire_symbols=(self._symbol,))


class _SubCZ(cirq.CZPowGate):
    pass


def test_empty_circuit_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Input circuit cannot be empty."):
        CircuitToQuantikz(cirq.Circuit())


def test_circuit_no_qubits_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Circuit contains no qubits."):
        CircuitToQuantikz(cirq.Circuit(cirq.global_phase_operation(-1)))


@pytest.mark.parametrize(
    "op",
    [
        cirq.CircuitOperation(cirq.FrozenCircuit(cirq.X(cirq.LineQubit(0)))),
        cirq.While("a", cirq.X(cirq.LineQubit(0))),
    ],
)
def test_unsupported_operation_raises_value_error(op: cirq.Operation) -> None:
    converter = CircuitToQuantikz(cirq.Circuit(op))
    with pytest.raises(ValueError, match="Only GateOperations are supported"):
        converter.generate_latex_document()


def test_document() -> None:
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


def test_preamble_template() -> None:
    q = cirq.LineQubit(0)
    doc = CircuitToQuantikz(cirq.Circuit(cirq.H(q))).generate_latex_document(
        preamble_template=r"\documentclass{article}"
    )
    assert doc == textwrap.dedent(r"""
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
        (cirq.Y, r"\gate[style={fill=blue!20}]{Y}", None),
        (cirq.Z, r"\gate[style={fill=blue!20}]{Z}", None),
        (cirq.H, r"\gate[style={fill=yellow!20}]{H}", None),
        (cirq.S, r"\gate[style={fill=green!20}]{S}", None),
        (cirq.T, r"\gate[style={fill=green!20}]{T}", None),
        (cirq.I, r"\gate{I}", None),
        (cirq.XPowGate(exponent=1), r"\gate[style={fill=blue!20}]{X}", None),
        (cirq.YPowGate(exponent=1), r"\gate[style={fill=blue!20}]{Y}", None),
        (cirq.ZPowGate(exponent=1), r"\gate[style={fill=blue!20}]{Z}", None),
        (cirq.XPowGate(exponent=1.0000000001), r"\gate[style={fill=green!20}]{X}", None),
        (cirq.X**0.5, r"\gate[style={fill=green!20}]{X^{0.5}}", r"\gate[style={fill=green!20}]{X}"),
        (
            cirq.Y**0.25,
            r"\gate[style={fill=green!20}]{Y^{0.25}}",
            r"\gate[style={fill=green!20}]{Y}",
        ),
        (cirq.H**0.5, r"\gate[style={fill=green!20}]{H^{0.5}}", r"\gate[style={fill=green!20}]{H}"),
        (
            cirq.rx(0.5),
            r"\gate[style={fill=green!20}]{R_{X}(0.159\pi)}",
            r"\gate[style={fill=green!20}]{R_{X}}",
        ),
        (
            cirq.ry(np.pi / 4),
            r"\gate[style={fill=green!20}]{R_{Y}(0.25\pi)}",
            r"\gate[style={fill=green!20}]{R_{Y}}",
        ),
        (
            cirq.rz(sympy.Symbol(r"\alpha")),
            r"\gate[style={fill=green!20}]{R_{Z}(\alpha)}",
            r"\gate[style={fill=green!20}]{R_{Z}}",
        ),
        (
            cirq.PhasedXZGate(x_exponent=1, z_exponent=1, axis_phase_exponent=0.5),
            r"\gate[style={fill=green!20}]{\Phi(a=0.5,x=1,z=1)}",
            r"\gate[style={fill=green!20}]{\Phi}",
        ),
        (
            cirq.FSimGate(np.pi / 2, np.pi / 6),
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{fSim}(0.5\pi, 0.167\pi)}",
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{fSim}}",
        ),
        (cirq.ISWAP, r"\gate[wires=2, style={fill=orange!20}]{i\mathrm{SWAP}}", None),
        (
            cirq.ISWAP**0.5,
            r"\gate[wires=2, style={fill=orange!20}]{i\mathrm{SWAP}^{0.5}}",
            r"\gate[wires=2, style={fill=orange!20}]{i\mathrm{SWAP}}",
        ),
        (cirq.CNOT**0.5, r"\gate[wires=2, style={fill=orange!20}]{@}", None),
        (
            cirq.CZ**0.5,
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{CZ}^{0.5}}",
            r"\gate[wires=2, style={fill=orange!20}]{\mathrm{CZ}}",
        ),
        (cirq.SWAP**0.5, r"\gate[wires=2]{×}", None),
        (
            cirq.depolarize(0.01),
            r"\gate[style={fill=red!20}]{D(0.01)}",
            r"\gate[style={fill=red!20}]{D}",
        ),
        (
            cirq.bit_flip(0.05),
            r"\gate[style={fill=red!20}]{BF(0.05)}",
            r"\gate[style={fill=red!20}]{BF}",
        ),
        (cirq.WaitGate(cirq.Duration(nanos=10)), r"\gate{WaitGate(10 ns)}", r"\gate{WaitGate}"),
        (_StrGate("FooGate()**1.0"), r"\gate{Foo}", None),
        (_StrGate("Foo**1"), r"\gate{Foo}", None),
        (_StrGate("Foo**a_1"), r"\gate{Foo^{a\_1}}", r"\gate{Foo}"),
        (_StrGate("CZ**a_1"), r"\gate{\mathrm{CZ}^{a\_1}}", r"\gate{\mathrm{CZ}}"),
        (_StrGate("Foo (1)"), r"\gate{Foo (1)}", r"\gate{Foo}"),
        (_SymbolGate("Foo**a_1"), r"\gate{Foo^{a\_1}}", r"\gate{Foo}"),
        (_SymbolGate(r"\beta**a_1"), r"\gate{\beta^{a\_1}}", r"\gate{\beta}"),
        (_SymbolGate("Foo (1)"), r"\gate{Foo (1)}", r"\gate{Foo}"),
        (cirq.CCX, r"\gate[wires=3]{@}", None),
        (_SubCZ(exponent=0.5), r"\gate[wires=2]{@}", r"\gate[wires=2]{\mathrm{CZ}}"),
    ],
)
def test_gate_label(gate: cirq.Gate, with_params: str, without_params: str | None) -> None:
    assert gate_cell(gate, show_parameters=True) == with_params
    assert gate_cell(gate, show_parameters=False) == (without_params or with_params)


@pytest.mark.parametrize(
    ("exponent", "precision", "expected"),
    [
        (2.0, 2, r"X^{2}"),
        (0.12345, 0, r"X^{0.0}"),
        (0.12345, 2, r"X^{0.12}"),
        (0.12345, 3, r"X^{0.123}"),
        (0.999, 2, r"X^{1.0}"),
        (sympy.N(1.5), 2, r"X^{1.5}"),
        (sympy.Rational(1, 3), 2, r"X^{0.33}"),
        (sympy.Symbol("a_1"), 2, r"X^{a\_1}"),
        (sympy.Symbol("a") ** 2, 2, r"X^{a^{2}}"),
        (sympy.E, 2, r"X^{E}"),
        (sympy.Integer(2) ** sympy.Rational(1, 3), 2, r"X^{2^{(1/3)}}"),
        (sympy.oo, 2, r"X^{oo}"),
    ],
)
def test_exponent(exponent: Any, precision: int, expected: str) -> None:
    cell = gate_cell(cirq.XPowGate(exponent=exponent), float_precision_exps=precision)
    assert cell == rf"\gate[style={{fill=green!20}}]{{{expected}}}"


def test_two_qubit_gates() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    ideal = cirq.Circuit(
        cirq.CNOT(q0, q1),
        cirq.CNOT(q1, q0),
        cirq.CZ(q1, q0),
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
    boxed = cirq.Circuit(cirq.ISWAP(q0, q1), cirq.ISWAP(q0, q2))
    assert_has_quantikz_body(
        boxed,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \gate[wires=2]{i\mathrm{SWAP}} & \gate[wires=3]{i\mathrm{SWAP}} & \qw \\
        \lstick{$q(1)$} & \qw & \qw & \qw \\
        \lstick{$q(2)$} & \qw & \qw & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )


def test_overlapping_moment_splits_into_columns() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment(cirq.CZ(q1, q2), cirq.CZ(q0, q3)))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \qw & \ctrl{3} & \qw \\
        \lstick{$q(1)$} & \ctrl{1} & \qw & \qw \\
        \lstick{$q(2)$} & \control{} & \qw & \qw \\
        \lstick{$q(3)$} & \qw & \control{} & \qw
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
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.measure(q0, key="a"),
        cirq.X(q1).with_classical_controls("a"),
        cirq.Y(q1).with_classical_controls(cirq.SympyCondition(sympy.Symbol("a") > 0)),
        cirq.Z(q1).with_classical_controls("a").with_tags("t"),
    )
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \meter{a} & \ctrl{} & \qw & \ctrl{} & \qw \\
        \lstick{$q(1)$} & \qw & \gate{X} \vcw{-1} & \gate{Y} & \gate{Z} \vcw{-1} & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )


def test_gate_box_resets_spanned_wires() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.measure(q2, key="a"),
        cirq.Moment(cirq.X(q0).with_classical_controls("a"), cirq.ISWAP(q1, q2)),
    )
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \qw & \gate{X} \vcw{2} & \qw \\
        \lstick{$q(1)$} & \qw & \gate[wires=2]{i\mathrm{SWAP}} & \qw \\
        \lstick{$q(2)$} & \meter{a} & \qw & \qw
        \end{quantikz}
        """,
        gate_styles={},
    )


@pytest.mark.parametrize("fold_at", [None, 0])
def test_fold_at_disabled(fold_at: int | None) -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.X(q), cirq.Y(q), cirq.Z(q))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \gate{H} & \gate{X} & \gate{Y} & \gate{Z} & \qw
        \end{quantikz}
        """,
        fold_at=fold_at,
        gate_styles={},
    )


def test_fold_at() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.X(q), cirq.Y(q), cirq.Z(q))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}
        \lstick{$q(0)$} & \gate{H} & \qw & \rstick{$q(0)$}
        \end{quantikz}

        \vspace{1em}

        \begin{quantikz}
        \lstick{$q(0)$} & \gate{X} & \gate{Y} & \qw & \rstick{$q(0)$}
        \end{quantikz}

        \vspace{1em}

        \begin{quantikz}
        \lstick{$q(0)$} & \gate{Z} & \qw & \rstick{$q(0)$}
        \end{quantikz}
        """,
        fold_at=2,
        gate_styles={},
    )
    for fold_at, rows in [(1, 4), (5, 2)]:
        doc = CircuitToQuantikz(circuit, fold_at=fold_at).generate_latex_document()
        assert doc.count(r"\begin{quantikz}") == rows


@pytest.mark.parametrize(
    ("wire_labels", "expected_sticks"),
    [
        ("q", (r"$q_{0}$", r"$q_{1}$", r"$q_{2}$")),
        ("index", (r"$0$", r"$1$", r"$2$")),
        ("qid", (r"$q(4, 3)$", r"$q(10)$", r"$a\_b$")),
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


def test_options_styles_and_name_map() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.X(q))
    assert_has_quantikz_body(
        circuit,
        r"""
        \begin{quantikz}[column sep=1em, row sep=0.5em]
        \lstick{$q(0)$} & \gate{Hadamard} & \gate{X} & \qw
        \end{quantikz}
        """,
        quantikz_options="column sep=1em, row sep=0.5em",
        gate_styles={},
        gate_name_map={"H": "Hadamard"},
    )


def test_global_phase_warns() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.global_phase_operation(-1), cirq.X(q) ** 1.5)
    with pytest.warns(UserWarning, match="no qubits"):
        assert_has_quantikz_body(
            circuit,
            r"""
            \begin{quantikz}
            \lstick{$q(0)$} & \gate[style={fill=green!20}]{X^{1.5}} & \qw
            \end{quantikz}
            """,
        )
