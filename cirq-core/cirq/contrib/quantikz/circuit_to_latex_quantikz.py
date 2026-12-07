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

r"""Converts Cirq circuits to Quantikz LaTeX.

This module provides a class, `CircuitToQuantikz`, to translate
`cirq.AbstractCircuit` objects into LaTeX code using the `quantikz` package.
It aims to offer flexible customization for gate styles, wire labels, and
circuit folding.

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
    \usetikzlibrary{quantikz} % Loads the quantikz library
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
    \lstick{$q(0)$} & \gate[style={fill=yellow!20}]{H} & \ctrl{1} & \qw & \rstick{$q(0)$} \\
    \lstick{$q(1)$} & \qw & \targ{} & \qw & \rstick{$q(1)$}
    \end{quantikz}
    <BLANKLINE>
    \vspace{1em}
    <BLANKLINE>
    \begin{quantikz}
    \lstick{$q(0)$} & \meter[style={fill=gray!20}]{m0} & \qw & \rstick{$q(0)$} \\
    \lstick{$q(1)$} & \gate[style={fill=green!20}]{R_{X}(0.16\pi)} & \qw & \rstick{$q(1)$}
    \end{quantikz}
    \end{document}
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import numbers
import re
import warnings
from collections.abc import Iterable, Mapping
from typing import Any, TYPE_CHECKING

import sympy

from cirq import ops, protocols, value

if TYPE_CHECKING:
    import cirq

DEFAULT_PREAMBLE_TEMPLATE = r"""
\documentclass[preview, border=2pt]{standalone}
% Core drawing packages
\usepackage{tikz}
\usetikzlibrary{quantikz} % Loads the quantikz library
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

GATE_STYLES_COLORFUL = {
    "H": "style={fill=yellow!20}",
    "_PauliX": _PAULI_STYLE,  # For cirq.X
    "_PauliY": _PAULI_STYLE,  # For cirq.Y
    "_PauliZ": _PAULI_STYLE,  # For cirq.Z
    "X": _PAULI_STYLE,  # For XPowGate(exponent=1)
    "Y": _PAULI_STYLE,  # For YPowGate(exponent=1)
    "Z": _PAULI_STYLE,  # For ZPowGate(exponent=1)
    "X_pow": _SINGLE_QUBIT_STYLE,  # For XPowGate(exponent!=1)
    "Y_pow": _SINGLE_QUBIT_STYLE,  # For YPowGate(exponent!=1)
    "Z_pow": _SINGLE_QUBIT_STYLE,  # For ZPowGate(exponent!=1)
    "H_pow": _SINGLE_QUBIT_STYLE,  # For HPowGate(exponent!=1)
    "Rx": _SINGLE_QUBIT_STYLE,
    "Ry": _SINGLE_QUBIT_STYLE,
    "Rz": _SINGLE_QUBIT_STYLE,
    "PhasedXZ": _SINGLE_QUBIT_STYLE,
    "FSim": _TWO_QUBIT_STYLE,
    "iSwap": _TWO_QUBIT_STYLE,  # For ISwapPowGate(exponent=1)
    "iSwap_pow": _TWO_QUBIT_STYLE,  # For ISwapPowGate(exponent!=1)
    "CZ_pow": _TWO_QUBIT_STYLE,  # For CZPowGate(exponent!=1)
    "CX_pow": _TWO_QUBIT_STYLE,  # For CNotPowGate(exponent!=1)
    "CXideal": "",  # No fill for \ctrl \targ
    "CZideal": "",  # No fill for \ctrl \control
    "Swapideal": "",  # No fill for \swap \targX
    "Measure": "style={fill=gray!20}",
    "DepolarizingChannel": _NOISE_STYLE,
    "BitFlipChannel": _NOISE_STYLE,
}

_GATE_NAME_MAP = {
    "Rx": r"R_{X}",
    "Ry": r"R_{Y}",
    "Rz": r"R_{Z}",
    "FSim": r"\mathrm{fSim}",
    "PhasedXZ": r"\Phi",
    "CZ": r"\mathrm{CZ}",
    "CX": r"\mathrm{CX}",
    "Swap": r"\mathrm{SWAP}",
    "iSwap": r"i\mathrm{SWAP}",
}

# Looked up by exact type in `_style_key_and_label` so subclasses such as `cirq.Rx`
# (which inherits from `cirq.XPowGate`) keep their own parameterized handling, and by
# `isinstance` in `_label_from_symbol` for custom subclasses whose symbol is `@` or `×`.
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


@dataclasses.dataclass(frozen=True)
class _TwoQubitCommands:
    """Quantikz commands for a two-qubit gate drawn without a box when exponent == 1."""

    style_key: str
    first: str
    # Quantikz v1 rejects optional [style] on \ctrl and \swap, so styled gates use
    # this standalone command paired with an explicit \vqw{delta}.
    styled_first: str
    second: str


_TWO_QUBIT_COMMANDS: dict[type[cirq.EigenGate], _TwoQubitCommands] = {
    ops.CNotPowGate: _TwoQubitCommands("CXideal", r"\ctrl", r"\control", r"\targ"),
    ops.CZPowGate: _TwoQubitCommands("CZideal", r"\ctrl", r"\control", r"\control"),
    ops.SwapPowGate: _TwoQubitCommands("Swapideal", r"\swap", r"\targX", r"\targX"),
}

_EXP_DIAGRAM_ARGS = protocols.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT.with_args(precision=None)

_UNBOXED_SYMBOLS = ("@", "×")

_PARAMETERS_START = re.compile(r"\^|\*\*|\(")

# Escape table for untrusted data fields (qubit names, measurement keys).
# Uses `\text{...}` and `\ensuremath{...}` so the result compiles without
# warnings in both math mode (`\lstick{$...$}`) and text mode (`\meter{...}`).
_LATEX_ESCAPES = str.maketrans(
    {
        **{chr(c): " " for c in (*range(0x20), 0x7F)},
        "\\": r"\text{\textbackslash}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "~": r"\text{\textasciitilde}",
        "^": r"\text{\textasciicircum}",
        "π": r"\ensuremath{\pi}",
    }
)


def _escape_data(text: str) -> str:
    """Escapes LaTeX metacharacters in untrusted data fields (qubit names, measurement keys)."""
    return text.translate(_LATEX_ESCAPES)


def _guard_colon(text: str) -> str:
    # Guard colons so TikZ does not parse `prefix:text` as a label angle.
    return f"{{{text}}}" if ":" in text else text


def _escape_label(text: str) -> str:
    """Escapes underscores and π in gate labels while passing raw LaTeX backslashes through."""
    if "\\" not in text:
        text = text.replace("_", r"\_")
    return text.replace("π", r"\pi")


def _top_level_index(text: str, token: str) -> int:
    """Returns the first index of `token` outside `(...)` and `{...}`, or -1."""
    depth = 0
    for i, ch in enumerate(text):
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(token, i):
            return i
    return -1


def _split_power(text: str) -> tuple[str, str]:
    """Splits `text` at the first top-level `**` into `(base, exponent)`."""
    index = _top_level_index(text, "**")
    if index == -1:
        return text, ""
    return text[:index], text[index + 2 :]


def _format_power(label: str, exponent: str) -> str:
    """Appends `^{exponent}` to `label`, grouping `label` if it already has a top-level `^`."""
    if _top_level_index(label, "^") != -1:
        label = f"{{{label}}}"
    return f"{label}^{{{exponent}}}"


def _base_name(symbol: str) -> str:
    """Returns the gate name prefix before any parameter or exponent syntax."""
    return _PARAMETERS_START.split(symbol, maxsplit=1)[0].strip()


def _options(*options: str) -> str:
    joined = ", ".join(filter(None, options))
    return f"[{joined}]" if joined else ""


def _is_unit_exponent(exponent: Any) -> bool:
    if isinstance(exponent, numbers.Integral):
        return exponent == 1
    if isinstance(exponent, numbers.Real):
        return math.isclose(float(exponent), 1.0)
    return False


def _unwrap_gate(op: cirq.Operation) -> cirq.Gate:
    try:
        gate = op.without_classical_controls().gate
    except NotImplementedError:
        gate = None
    if gate is None:
        raise ValueError(f"Only GateOperations are supported, got: {op!r}")
    return gate


def _two_qubit_commands(gate: cirq.Gate) -> _TwoQubitCommands | None:
    for gate_type, commands in _TWO_QUBIT_COMMANDS.items():
        if isinstance(gate, gate_type) and _is_unit_exponent(gate.exponent):
            return commands
    return None


class CircuitToQuantikz:
    r"""Converts a Cirq `AbstractCircuit` object to a Quantikz LaTeX string.

    Note:
        Qubit names and measurement keys are LaTeX-escaped (ASCII
        metacharacters, control characters, and `π`; other non-ASCII Unicode
        characters are passed through as-is and may require XeLaTeX/LuaLaTeX
        or custom preamble support), whereas gate names, `sympy.Symbol` names,
        `gate_name_map` values, `custom_preamble`, and `custom_postamble` are
        emitted as raw LaTeX so callers can pass math markup (such as `\alpha`).
        Do not compile output from untrusted circuits with TeX.

    Args:
        circuit: The `cirq.AbstractCircuit` object to convert.
        gate_styles: Optional mapping of style keys (see
            `GATE_STYLES_COLORFUL`) to Quantikz style options. If `None`,
            `GATE_STYLES_COLORFUL` is used.
        quantikz_options: Optional global options for the `quantikz`
            environment (e.g., `"row sep=0.5em"`).
        fold_at: Optional number of moments after which to fold the circuit
            onto a new row. If `None` or `0`, the circuit is not folded.
        custom_preamble: Custom LaTeX code inserted into the preamble.
        custom_postamble: Custom LaTeX code inserted before `\end{document}`.
        wire_labels: How qubit wire labels are rendered:
            - `"q"`: $q_0, q_1, \dots$
            - `"index"`: $0, 1, \dots$
            - `"qid"`: string representation of the `cirq.Qid`
            - Any other value defaults to `"qid"`.
        show_parameters: Whether gate parameters (e.g., exponents for
            `XPowGate`, angles for `Rx`) are displayed in gate labels.
        gate_name_map: Optional mapping of gate names to custom LaTeX strings.
        float_precision_exps: Number of decimal places for floating-point
            exponents.
        float_precision_angles: Number of decimal places for floating-point
            gate angles and parameters.
        qubit_order: Wire ordering for the circuit qubits.

    Raises:
        ValueError: If `circuit` is empty, contains no qubits, or `fold_at` is
            negative.
    """

    def __init__(
        self,
        circuit: cirq.AbstractCircuit,
        *,
        gate_styles: Mapping[str, str] | None = None,
        quantikz_options: str | None = None,
        fold_at: int | None = None,
        custom_preamble: str = "",
        custom_postamble: str = "",
        wire_labels: str = "qid",
        show_parameters: bool = True,
        gate_name_map: Mapping[str, str] | None = None,
        float_precision_exps: int = 2,
        float_precision_angles: int = 2,
        qubit_order: cirq.QubitOrderOrList = ops.QubitOrder.DEFAULT,
    ) -> None:
        if not circuit:
            raise ValueError("Input circuit cannot be empty.")
        if fold_at is not None and fold_at < 0:
            raise ValueError("fold_at must be non-negative.")
        self.circuit = circuit
        self.gate_styles = dict(GATE_STYLES_COLORFUL if gate_styles is None else gate_styles)
        self.quantikz_options = quantikz_options or ""
        self.fold_at = fold_at
        self.custom_preamble = custom_preamble
        self.custom_postamble = custom_postamble
        self.wire_labels = wire_labels
        self.show_parameters = show_parameters
        self.current_gate_name_map = {**_GATE_NAME_MAP, **(gate_name_map or {})}
        self.float_precision_exps = float_precision_exps
        self.float_precision_angles = float_precision_angles
        self.sorted_qubits = ops.QubitOrder.as_qubit_order(qubit_order).order_for(
            circuit.all_qubits()
        )
        if not self.sorted_qubits:
            raise ValueError("Circuit contains no qubits.")
        self.num_qubits = len(self.sorted_qubits)
        self.qubit_to_index = {q: i for i, q in enumerate(self.sorted_qubits)}

    @property
    def _angle_diagram_args(self) -> protocols.CircuitDiagramInfoArgs:
        return protocols.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT.with_args(
            precision=self.float_precision_angles
        )

    def _wire_label(self, qubit: cirq.Qid, index: int) -> str:
        if self.wire_labels == "q":
            return f"$q_{{{index}}}$"
        if self.wire_labels == "index":
            return f"${index}$"
        return f"${_escape_data(str(qubit))}$"

    def _mapped_name(self, name: str) -> str:
        return self.current_gate_name_map.get(name, _escape_label(name))

    def _format_exponent(self, exponent: Any) -> str:
        if isinstance(exponent, numbers.Integral):
            return str(exponent)
        if isinstance(exponent, numbers.Real):
            # Coerce Real subclasses (e.g., np.float32, np.float64) to built-in float
            # for consistent rounding.
            rounded = round(float(exponent), self.float_precision_exps)
            if rounded.is_integer():
                return str(int(rounded))
            return f"{rounded:.{self.float_precision_exps}f}".rstrip("0").rstrip(".")
        if isinstance(exponent, sympy.Basic):
            return sympy.latex(exponent)
        return _escape_label(str(exponent))

    def _with_exponent(self, label: str, exponent: Any) -> str:
        if _is_unit_exponent(exponent):
            return label
        return _format_power(label, self._format_exponent(exponent))

    def _name_label(self, text: str) -> str:
        """Maps the base name of `text` and renders a top-level `**exponent` as a superscript."""
        base, exponent = _split_power(text)
        if not self.show_parameters:
            return self._mapped_name(_base_name(base) or base)
        label = self._mapped_name(base)
        return _format_power(label, _escape_label(exponent)) if exponent else label

    def _label_from_symbol(self, gate: cirq.Gate, symbol: str, exponent: Any) -> str:
        """Returns the label of a gate based on its symbol in text diagrams."""
        if symbol in _UNBOXED_SYMBOLS:
            symbol = next(
                (key for gate_type, key in _POW_GATE_KEYS.items() if isinstance(gate, gate_type)),
                _split_power(str(gate))[0],
            )
        label = self._name_label(symbol)
        return self._with_exponent(label, exponent) if self.show_parameters else label

    def _label_from_str(self, gate: cirq.Gate) -> str:
        """Returns the label of a gate without diagram info, e.g. `cirq.WaitGate`."""
        text = str(gate)
        if "\n" in text:
            text = type(gate).__name__
        for suffix in ("**1.0", "**1", "()", "Gate"):
            text = text.removesuffix(suffix)
        return self._name_label(text)

    def _parameterized_label(self, gate: cirq.Gate, key: str) -> str:
        """Returns the label for a gate in `_PARAMETERIZED_GATE_KEYS`."""
        label = self._mapped_name(key)
        if self.show_parameters:
            symbol = protocols.circuit_diagram_info(gate, self._angle_diagram_args).wire_symbols[0]
            _, paren, params = symbol.partition("(")
            label += _escape_label(f"{paren}{params}")
        return label

    def _pow_label(self, gate: cirq.EigenGate, key: str) -> str:
        """Returns the label for a non-unit power gate in `_POW_GATE_KEYS`."""
        pow_info = protocols.circuit_diagram_info(gate, _EXP_DIAGRAM_ARGS)
        symbol = pow_info.wire_symbols[0]
        base = (
            self._mapped_name(key)
            if symbol in (key, *_UNBOXED_SYMBOLS)
            else self._mapped_name(symbol)
        )
        return self._with_exponent(base, pow_info.exponent) if self.show_parameters else base

    def _generic_label(self, gate: cirq.Gate) -> str:
        """Returns the label for a gate not handled by the built-in key tables."""
        info = protocols.circuit_diagram_info(gate, self._angle_diagram_args, default=None)
        if info is None or not info.wire_symbols:
            return self._label_from_str(gate)
        symbol, exponent = info.wire_symbols[0], info.exponent
        if "\n" in symbol:
            symbol = type(gate).__name__.removesuffix("Gate")
        elif isinstance(gate, ops.EigenGate):
            # Re-query with precision=None so exponent rounding stays separate from angle
            # rounding, and keep the unrounded symbol if angle rounding renamed the gate
            # (e.g., Z**0.501 rounding to "S").
            exp_info = protocols.circuit_diagram_info(gate, _EXP_DIAGRAM_ARGS)
            exponent = exp_info.exponent
            exp_symbol = exp_info.wire_symbols[0]
            if _base_name(symbol) != _base_name(exp_symbol):
                symbol = exp_symbol
        return self._label_from_symbol(gate, symbol, exponent)

    def _style_key_and_label(self, gate: cirq.Gate) -> tuple[str, str]:
        """Returns the key of a boxed gate in `gate_styles` and the label drawn in its box."""
        gate_type = type(gate)
        if isinstance(gate, ops.ControlledGate):
            _, sub_label = self._style_key_and_label(gate.sub_gate)
            return gate_type.__name__, f"{_escape_label(str(gate.control_values))}{sub_label}"
        if (key := _PARAMETERIZED_GATE_KEYS.get(gate_type)) is not None:
            return key, self._parameterized_label(gate, key)
        if isinstance(gate, ops.EigenGate) and (key := _POW_GATE_KEYS.get(gate_type)) is not None:
            if _is_unit_exponent(gate.exponent):
                return key, self._mapped_name(key)
            return f"{key}_pow", self._pow_label(gate, key)
        return gate_type.__name__, self._generic_label(gate)

    def _classical_control_wires(
        self, op: cirq.Operation, measurements: dict[str, list[list[int]]]
    ) -> list[int]:
        """Returns sorted wire indices of prior measurements controlling `op`."""
        wires: set[int] = set()
        for condition in sorted(op.classical_controls, key=str):
            if not isinstance(condition, value.KeyCondition):
                warnings.warn(
                    f"Unsupported classical control condition {condition!r} will be omitted."
                )
                continue
            key = str(condition.key)
            history = measurements.get(key)
            if history is None or not (-len(history) <= condition.index < len(history)):
                warnings.warn(
                    f"Classical control key {str(condition)!r} has no matching prior measurement "
                    "and will be omitted."
                )
                continue
            wires.update(history[condition.index])
        return sorted(wires)

    def _render_operation(
        self, op: cirq.Operation, gate: cirq.Gate, op_wires: list[int], control_wires: list[int]
    ) -> dict[int, str]:
        """Returns the Quantikz cells that draw an operation, keyed by wire index."""
        wires = sorted(op_wires)
        top = wires[0]
        # Reserve every wire spanned by the operation so classical controls cannot overwrite it.
        cells = dict.fromkeys(range(top, wires[-1] + 1), r"\qw")
        if isinstance(gate, ops.MeasurementGate):
            style = _options(self.gate_styles.get("Measure", ""))
            key = _guard_colon(_escape_data(gate.key))
            cells[top] = rf"\meter{style}{{{key}}}"
            for above, below in itertools.pairwise(wires):
                cells[below] = rf"\meter{style}{{}} \vqw{{{above - below}}}"
        elif (commands := _two_qubit_commands(gate)) is not None:
            style = _options(self.gate_styles.get(commands.style_key, ""))
            # CNOT preserves control->target direction; symmetric CZ/SWAP use sorted wires.
            first, second = op_wires if isinstance(gate, ops.CNotPowGate) else wires
            if style:
                cells[first] = rf"{commands.styled_first}{style}{{}} \vqw{{{second - first}}}"
            else:
                cells[first] = f"{commands.first}{{{second - first}}}"
            cells[second] = f"{commands.second}{style}{{}}"
        else:
            style_key, label = self._style_key_and_label(gate)
            label = _guard_colon(label)
            span = f"wires={wires[-1] - top + 1}" if len(wires) > 1 else ""
            style = _options(span, self.gate_styles.get(style_key, ""))
            cells[top] = rf"\gate{style}{{{label}}}"
        for wire in control_wires:
            if wire in cells:
                warnings.warn(
                    f"Classical control on wire {self.sorted_qubits[wire]!r} overlaps {op!r} "
                    "and will be omitted."
                )
                continue
            anchor = top if wire < top else wires[-1]
            cells[anchor] += rf" \vcw{{{wire - anchor}}}"
            cells[wire] = r"\control{}"
        return cells

    def _moment_columns(
        self, moment: cirq.Moment, measurements: dict[str, list[list[int]]]
    ) -> list[list[str]]:
        """Returns the columns of cells that draw a moment.

        Operations whose wire spans (including classical controls) overlap are
        drawn in separate columns.
        """
        columns: list[list[str]] = []
        column = [r"\qw"] * self.num_qubits
        occupied: set[int] = set()
        new_measurements: list[tuple[str, list[int]]] = []
        for op in moment:
            if not op.qubits:
                warnings.warn(f"Skipping {op!r}: it acts on no qubits.")
                continue
            gate = _unwrap_gate(op)
            control_wires = self._classical_control_wires(op, measurements)
            op_wires = [self.qubit_to_index[q] for q in op.qubits]
            span_wires = op_wires + control_wires
            span = range(min(span_wires), max(span_wires) + 1)
            if not occupied.isdisjoint(span):
                columns.append(column)
                column = [r"\qw"] * self.num_qubits
                occupied.clear()
            occupied.update(span)
            for wire, cell in self._render_operation(op, gate, op_wires, control_wires).items():
                column[wire] = cell
            if protocols.is_measurement(op):
                new_measurements.extend(
                    (key, op_wires) for key in protocols.measurement_key_names(op)
                )
        columns.append(column)
        # Record measurements after the moment finishes so same-moment ops cannot use them.
        for key, measured_wires in new_measurements:
            measurements.setdefault(key, []).append(measured_wires)
        return columns

    def _generate_latex_body(self) -> str:
        """Returns one quantikz environment per row of the folded circuit."""
        labels = [self._wire_label(q, i) for i, q in enumerate(self.sorted_qubits)]
        lsticks = [rf"\lstick{{{text}}}" for text in labels]
        rsticks = [rf"\rstick{{{text}}}" for text in labels] if self.fold_at else []
        empty_column = [r"\qw"] * self.num_qubits
        begin = rf"\begin{{quantikz}}{_options(self.quantikz_options)}"

        measurements: dict[str, list[list[int]]] = {}
        moment_groups: Iterable[Iterable[cirq.Moment]] = (
            itertools.batched(self.circuit, self.fold_at) if self.fold_at else [self.circuit]
        )
        folds = [
            [col for moment in group for col in self._moment_columns(moment, measurements)]
            for group in moment_groups
        ]

        environments = []
        for chunk in folds:
            columns = [lsticks, *chunk, empty_column]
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
