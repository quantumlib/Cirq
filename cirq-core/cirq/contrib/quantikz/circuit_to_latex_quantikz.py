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

r"""Converts Cirq circuits to Quantikz LaTeX (using modern Quantikz syntax).

This module provides a class, `CircuitToQuantikz`, to translate `cirq.Circuit`
objects into LaTeX code using the `quantikz` package. It aims to offer
flexible customization for gate styles, wire labels, and circuit folding.

Example:
    >>> import cirq
    >>> from cirq.contrib.quantikz import CircuitToQuantikz
    >>> q0, q1 = cirq.LineQubit.range(2)
    >>> circuit = cirq.Circuit(
    ...     cirq.H(q0),
    ...     cirq.CNOT(q0, q1),
    ...     cirq.measure(q0, key='m0'),
    ...     cirq.Rx(rads=0.5).on(q1)
    ... )
    >>> converter = CircuitToQuantikz(circuit, fold_at=2)
    >>> latex_code = converter.generate_latex_document()
    >>> print(latex_code)
    \documentclass[preview, border=2pt]{standalone}
    % Core drawing packages
    \usepackage{tikz}
    \usetikzlibrary{quantikz} % Loads the quantikz library (latest installed version)
    % Optional useful TikZ libraries
    \usetikzlibrary{fit, arrows.meta, decorations.pathreplacing, calligraphy}
    % Font encoding and common math packages
    \usepackage[T1]{fontenc}
    \usepackage{amsmath}
    \usepackage{amsfonts}
    \usepackage{amssymb}
    % --- Custom Preamble Injection Point ---
    % --- End Custom Preamble ---
    \begin{document}
    \begin{quantikz}
    \lstick{$q(0)$} & \gate[style={fill=yellow!20}]{H} & \qw & \rstick{$q(0)$} \\
    \lstick{$q(1)$} & \qw & \qw & \rstick{$q(1)$}
    \end{quantikz}
    <BLANKLINE>
    \vspace{1em}
    <BLANKLINE>
    \begin{quantikz}
    \lstick{$q(0)$} & \ctrl{1} & \meter[style={fill=gray!20}]{m0} & \qw & \rstick{$q(0)$} \\
    \lstick{$q(1)$} & \targ{} & \gate[style={fill=green!20}]{R_{X}(0.159\pi)} & \qw & \rstick{$q(1)$}
    \end{quantikz}
    \end{document}
"""  # noqa: E501

from __future__ import annotations

import itertools
import math
import os
import re
import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING

import sympy

from cirq import ops, protocols, value

if TYPE_CHECKING:
    import cirq

DEFAULT_PREAMBLE_TEMPLATE = r"""
\documentclass[preview, border=2pt]{standalone}
% Core drawing packages
\usepackage{tikz}
\usetikzlibrary{quantikz} % Loads the quantikz library (latest installed version)
% Optional useful TikZ libraries
\usetikzlibrary{fit, arrows.meta, decorations.pathreplacing, calligraphy}
% Font encoding and common math packages
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
""".lstrip()

_PAULI_STYLE = "style={fill=blue!20}"
_SINGLE_QUBIT_STYLE = "style={fill=green!20}"
_TWO_QUBIT_STYLE = "style={fill=orange!20}"
_NOISE_STYLE = "style={fill=red!20}"

# Style keys are gate base names (e.g. "X", "Rx", "FSim"), with "ideal" for
# ideal CX/CZ/SWAP or "_pow" when exponent != 1, "Measure", or the gate's class name.
GATE_STYLES_COLORFUL = {
    "H": "style={fill=yellow!20}",
    "_PauliX": _PAULI_STYLE,
    "_PauliY": _PAULI_STYLE,
    "_PauliZ": _PAULI_STYLE,
    "X": _PAULI_STYLE,
    "Y": _PAULI_STYLE,
    "Z": _PAULI_STYLE,
    "X_pow": _SINGLE_QUBIT_STYLE,
    "Y_pow": _SINGLE_QUBIT_STYLE,
    "Z_pow": _SINGLE_QUBIT_STYLE,
    "H_pow": _SINGLE_QUBIT_STYLE,
    "Rx": _SINGLE_QUBIT_STYLE,
    "Ry": _SINGLE_QUBIT_STYLE,
    "Rz": _SINGLE_QUBIT_STYLE,
    "PhasedXZ": _SINGLE_QUBIT_STYLE,
    "FSimGate": _TWO_QUBIT_STYLE,
    "FSim": _TWO_QUBIT_STYLE,
    "iSwap": _TWO_QUBIT_STYLE,
    "iSwap_pow": _TWO_QUBIT_STYLE,
    "CZ_pow": _TWO_QUBIT_STYLE,
    "CX_pow": _TWO_QUBIT_STYLE,
    "CXideal": "",
    "CZideal": "",
    "Swapideal": "",
    "Measure": "style={fill=gray!20}",
    "DepolarizingChannel": _NOISE_STYLE,
    "BitFlipChannel": _NOISE_STYLE,
    "ThermalChannel": _NOISE_STYLE,
}

_GATE_NAME_MAP = {
    "Rx": r"R_{X}",
    "Ry": r"R_{Y}",
    "Rz": r"R_{Z}",
    "FSim": r"\mathrm{fSim}",
    "PhasedXZ": r"\Phi",
    "CZ": r"\mathrm{CZ}",
    "CX": r"\mathrm{CX}",
    "iSwap": r"i\mathrm{SWAP}",
}

# Looked up by exact type because subclasses such as cirq.Rx inherit from cirq.XPowGate.
# Values are keys into `gate_name_map` and `gate_styles`.
_POW_GATE_KEYS: dict[type[cirq.Gate], str] = {
    ops.XPowGate: "X",
    ops.YPowGate: "Y",
    ops.ZPowGate: "Z",
    ops.HPowGate: "H",
    ops.CNotPowGate: "CX",
    ops.CZPowGate: "CZ",
    ops.SwapPowGate: "Swap",
    ops.ISwapPowGate: "iSwap",
}

_PARAMETERIZED_GATE_KEYS: dict[type[cirq.Gate], str] = {
    ops.Rx: "Rx",
    ops.Ry: "Ry",
    ops.Rz: "Rz",
    ops.PhasedXZGate: "PhasedXZ",
    ops.FSimGate: "FSim",
}

# Gates drawn with a pair of Quantikz commands instead of a box when exponent == 1.
_TWO_QUBIT_COMMANDS: dict[type[cirq.EigenGate], tuple[str, str, str]] = {
    ops.CNotPowGate: ("CXideal", r"\ctrl", r"\targ"),
    ops.CZPowGate: ("CZideal", r"\ctrl", r"\control"),
    ops.SwapPowGate: ("Swapideal", r"\swap", r"\targX"),
}

_PARAMETERS_START = re.compile(r"\^|\*\*|\(")
_PACKAGE_PREFIX = f"{os.path.dirname(__file__)}{os.sep}"


def _escape(text: str) -> str:
    text = text.replace("π", r"\pi")
    # A backslash indicates already-formatted LaTeX (e.g., `\mathrm{CZ}`), so skip `_` escaping.
    return text if "\\" in text else text.replace("_", r"\_")


def _superscript(text: str) -> str:
    """Rewrites `base**exponent` as `base^{exponent}`."""
    base, power, exponent = text.partition("**")
    return f"{base}^{{{_escape(exponent)}}}" if power else text


def _options(*options: str) -> str:
    joined = ", ".join(filter(None, options))
    return f"[{joined}]" if joined else ""


def _two_qubit_commands(gate: cirq.Gate) -> tuple[str, str, str] | None:
    for gate_type, commands in _TWO_QUBIT_COMMANDS.items():
        if isinstance(gate, gate_type) and gate.exponent == 1:
            return commands
    return None


class CircuitToQuantikz:
    r"""Converts a Cirq Circuit object to a Quantikz LaTeX string.

    Args:
        circuit: The `cirq.Circuit` object to convert.
        gate_styles: Optional dictionary mapping style keys (see
            `GATE_STYLES_COLORFUL`) to Quantikz style options. If `None`,
            `GATE_STYLES_COLORFUL` is used.
        quantikz_options: Optional global options for the `quantikz`
            environment (e.g., `"row sep=0.5em"`).
        fold_at: Optional number of moments after which to fold the circuit
            onto a new row. If `None`, the circuit is not folded.
        custom_preamble: Custom LaTeX code inserted into the preamble.
        custom_postamble: Custom LaTeX code inserted before `\end{document}`.
        wire_labels: How qubit wire labels are rendered:
            - `"q"`: $q_0, q_1, \dots$
            - `"index"`: $0, 1, \dots$
            - `"qid"`: string representation of the `cirq.Qid`
            - Any other value defaults to `"qid"`.
        show_parameters: Whether gate parameters (e.g., exponents for
            `XPowGate`, angles for `Rx`) are displayed in gate labels.
        gate_name_map: Optional dictionary mapping gate names to custom LaTeX
            strings.
        float_precision_exps: Number of decimal places for floating-point
            exponents.
        float_precision_angles: Unused; accepted for backward compatibility.
        qubit_order: Wire ordering for the circuit qubits.

    Raises:
        ValueError: If `circuit` is empty or contains no qubits.
    """

    def __init__(
        self,
        circuit: cirq.Circuit,
        *,
        gate_styles: dict[str, str] | None = None,
        quantikz_options: str | None = None,
        fold_at: int | None = None,
        custom_preamble: str = "",
        custom_postamble: str = "",
        wire_labels: str = "qid",
        show_parameters: bool = True,
        gate_name_map: dict[str, str] | None = None,
        float_precision_exps: int = 2,
        float_precision_angles: int = 2,
        qubit_order: cirq.QubitOrderOrList = ops.QubitOrder.DEFAULT,
    ) -> None:
        if not circuit:
            raise ValueError("Input circuit cannot be empty.")
        self.circuit = circuit
        self.gate_styles = GATE_STYLES_COLORFUL.copy() if gate_styles is None else gate_styles
        self.quantikz_options = quantikz_options or ""
        self.fold_at = fold_at
        self.custom_preamble = custom_preamble
        self.custom_postamble = custom_postamble
        self.wire_labels = wire_labels
        self.show_parameters = show_parameters
        self.current_gate_name_map = _GATE_NAME_MAP | (gate_name_map or {})
        self.float_precision_exps = float_precision_exps
        self.float_precision_angles = float_precision_angles
        self.sorted_qubits = ops.QubitOrder.as_qubit_order(qubit_order).order_for(
            circuit.all_qubits()
        )
        if not self.sorted_qubits:
            raise ValueError("Circuit contains no qubits.")
        self.num_qubits = len(self.sorted_qubits)
        self.qubit_to_index = {q: i for i, q in enumerate(self.sorted_qubits)}
        # Wires of measured qubits, to which classically controlled operations connect.
        self.key_to_index = {
            op.gate.key: [self.qubit_to_index[q] for q in op.qubits]
            for op in circuit.all_operations()
            if isinstance(op.gate, ops.MeasurementGate)
        }

    def _wire_label(self, qubit: cirq.Qid, index: int) -> str:
        if self.wire_labels == "q":
            return f"$q_{{{index}}}$"
        if self.wire_labels == "index":
            return f"${index}$"
        return f"${_escape(str(qubit))}$"

    def _format_exponent(self, exponent: cirq.TParamVal) -> str:
        if isinstance(exponent, sympy.Integer):
            return str(exponent)
        if isinstance(exponent, (sympy.Float, sympy.Rational)):
            exponent = float(exponent)
        if not isinstance(exponent, float):
            return _escape(str(exponent))
        if exponent.is_integer():
            return str(int(exponent))
        # Coerce float subclasses (e.g. np.float64) to built-in float for consistent rounding.
        return str(round(float(exponent), self.float_precision_exps))

    def _label_from_symbol(self, gate: cirq.Gate, symbol: str) -> str:
        """Returns the label of a gate based on its symbol in text diagrams."""
        if self.show_parameters:
            return _superscript(_escape(symbol))
        name = _PARAMETERS_START.split(symbol, maxsplit=1)[0].strip()
        if name == "@" and isinstance(gate, ops.CZPowGate):
            name = "CZ"
        return _escape(self.current_gate_name_map.get(name, name))

    def _label_from_str(self, gate: cirq.Gate) -> str:
        """Returns the label of a gate without diagram info, e.g. `cirq.WaitGate`."""
        text = str(gate)
        for suffix in ("**1.0", "**1", "()", "Gate"):
            text = text.removesuffix(suffix)
        name, power, exponent = text.partition("**")
        if not self.show_parameters:
            name = name.partition("(")[0].strip()
            return _escape(self.current_gate_name_map.get(name, name))
        if power:
            mapped = self.current_gate_name_map.get(name, name)
            text = f"{mapped}^{{{_escape(exponent)}}}"
        return _escape(text)

    def _style_key_and_label(self, gate: cirq.Gate) -> tuple[str, str]:
        """Returns the key of a boxed gate in `gate_styles` and the label drawn in its box."""
        gate_type = type(gate)
        if (key := _PARAMETERIZED_GATE_KEYS.get(gate_type)) is not None:
            label = self.current_gate_name_map.get(key, key)
            if self.show_parameters:
                symbol = protocols.circuit_diagram_info(gate).wire_symbols[0]
                label += _escape(symbol[symbol.index("(") :])
            return key, label
        if isinstance(gate, ops.EigenGate) and (key := _POW_GATE_KEYS.get(gate_type)) is not None:
            name = self.current_gate_name_map.get(key, key)
            if gate.exponent == 1:
                return key, name
            symbol = protocols.circuit_diagram_info(gate).wire_symbols[0]
            # Only append the exponent when the diagram symbol matches the base gate
            # (e.g. Z**0.5 already uses "S"; note this legacy check also drops the
            # exponent for S**-1 / T**-1 whose wire symbol is still "S" / "T").
            if (
                self.show_parameters
                and symbol == ("@" if key == "CZ" else key)
                and not (isinstance(gate.exponent, float) and math.isclose(gate.exponent, 1.0))
            ):
                symbol = f"{name}^{{{self._format_exponent(gate.exponent)}}}"
            # Re-enter `_label_from_symbol` to preserve legacy `**` superscript
            # expansion (e.g. `X**(a**2)`) and escaping for `gate_name_map` overrides.
            return f"{key}_pow", self._label_from_symbol(gate, symbol)
        info = protocols.circuit_diagram_info(gate, default=None)
        if info is None or not info.wire_symbols:
            return gate_type.__name__, self._label_from_str(gate)
        return gate_type.__name__, self._label_from_symbol(gate, info.wire_symbols[0])

    def _render_operation(self, op: cirq.Operation) -> dict[int, str]:
        """Returns the Quantikz cells that draw an operation, keyed by wire index."""
        untagged = op.untagged
        gate = (
            untagged.without_classical_controls().gate
            if isinstance(untagged, ops.ClassicallyControlledOperation)
            else untagged.gate
        )
        if gate is None:
            raise ValueError(f"Only GateOperations are supported {op}")
        wires = sorted(self.qubit_to_index[q] for q in op.qubits)
        top = wires[0]
        if isinstance(gate, ops.MeasurementGate):
            style = _options(self.gate_styles.get("Measure", ""))
            key = gate.key.replace("_", r"\_")
            cells = {top: rf"\meter{style}{{{key}}}"}
            for above, wire in itertools.pairwise(wires):
                cells[wire] = rf"\meter{style}{{}} \vqw{{{above - wire}}}"
        elif (commands := _two_qubit_commands(gate)) is not None:
            style_key, first_command, second_command = commands
            style = _options(self.gate_styles.get(style_key, ""))
            # CNOT preserves control->target direction; symmetric CZ/SWAP use sorted wires.
            if isinstance(gate, ops.CNotPowGate):
                first, second = (self.qubit_to_index[q] for q in op.qubits)
            else:
                first, second = wires
            cells = {
                first: f"{first_command}{style}{{{second - first}}}",
                second: f"{second_command}{style}{{}}",
            }
        else:
            style_key, label = self._style_key_and_label(gate)
            span = f"wires={wires[-1] - top + 1}" if len(wires) > 1 else ""
            style = _options(span, self.gate_styles.get(style_key, ""))
            # Preserve legacy behavior: clear the op's own wires under the box
            # (overwriting any `\ctrl{}` placed earlier in this moment);
            # intermediate spanned wires are left untouched.
            cells = dict.fromkeys(wires, r"\qw")
            cells[top] = rf"\gate{style}{{{label}}}"
        for condition in op.classical_controls:
            if isinstance(condition, value.KeyCondition):
                for wire in self.key_to_index[condition.key.name]:
                    cells[top] += rf" \vcw{{{wire - top}}}"
                    cells[wire] = r"\ctrl{}"
        return cells

    def _moment_columns(self, moment: cirq.Moment) -> Iterator[list[str]]:
        """Yields the columns of cells that draw a moment.

        Operations whose wire spans overlap are drawn in separate columns.
        """
        column = [r"\qw"] * self.num_qubits
        occupied: set[int] = set()
        for op in moment:
            if not op.qubits:
                warnings.warn(f"Op {op} no qubits.", skip_file_prefixes=(_PACKAGE_PREFIX,))
                continue
            wires = [self.qubit_to_index[q] for q in op.qubits]
            span = range(min(wires), max(wires) + 1)
            if not occupied.isdisjoint(span):
                yield column
                column = [r"\qw"] * self.num_qubits
                occupied.clear()
            occupied.update(span)
            for wire, cell in self._render_operation(op).items():
                column[wire] = cell
        yield column

    def _generate_latex_body(self) -> str:
        """Returns one quantikz environment per row of the folded circuit."""
        labels = [self._wire_label(q, i) for i, q in enumerate(self.sorted_qubits)]
        lsticks = [rf"\lstick{{{label}}}" for label in labels]
        rsticks = [rf"\rstick{{{label}}}" for label in labels] if self.fold_at else []
        empty_column = [r"\qw"] * self.num_qubits
        begin = rf"\begin{{quantikz}}{_options(self.quantikz_options)}"

        folds: list[list[list[str]]] = [[]]
        for i, moment in enumerate(self.circuit):
            folds[-1].extend(self._moment_columns(moment))
            # Preserve legacy folding: `i % fold_at == 0` folds after moment 0.
            if self.fold_at and i % self.fold_at == 0 and i < len(self.circuit) - 1:
                folds.append([])

        environments = []
        for fold in folds:
            columns = [lsticks, *fold, empty_column]
            if rsticks:
                columns.append(rsticks)
            rows = " \\\\\n".join(" & ".join(cells) for cells in zip(*columns, strict=True))
            environments.append(f"{begin}\n{rows}\n\\end{{quantikz}}")
        return "\n\n\\vspace{1em}\n\n".join(environments)

    def generate_latex_document(self, preamble_template: str | None = None) -> str:
        """Generates the complete LaTeX document string for the circuit.

        Args:
            preamble_template: Optional base LaTeX preamble. If `None` or empty,
                `DEFAULT_PREAMBLE_TEMPLATE` is used.

        Returns:
            Full LaTeX document string ready to compile.

        Raises:
            ValueError: If the circuit contains unsupported operations.
        """
        lines = [
            (preamble_template or DEFAULT_PREAMBLE_TEMPLATE).rstrip(),
            "% --- Custom Preamble Injection Point ---",
        ]
        if self.custom_preamble:
            lines.append(self.custom_preamble.rstrip())
        lines += ["% --- End Custom Preamble ---", r"\begin{document}", self._generate_latex_body()]
        if self.custom_postamble:
            lines += [
                "% --- Custom Postamble Start ---",
                self.custom_postamble.rstrip(),
                "% --- Custom Postamble End ---",
            ]
        lines.append(r"\end{document}")
        return "\n".join(lines)
