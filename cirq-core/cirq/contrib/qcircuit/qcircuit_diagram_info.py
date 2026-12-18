# Copyright 2018 The Cirq Developers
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

from cirq import _compat, ops, protocols

_DEPRECATION_DEADLINE = 'v1.9'
_DEPRECATION_FIX_MSG = (
    'cirq.contrib.qcircuit is deprecated. Use cirq.contrib.quantikz instead. '
    'For more details or to provide feedback see '
    'https://github.com/quantumlib/Cirq/issues/8355.'
)


def _escape_text_for_latex(text: str) -> str:
    escaped = (
        text.replace('\\', r'\textbackslash{}')
        .replace('{', r'\{')
        .replace('}', r'\}')
        .replace('^', r'\textasciicircum{}')
        .replace('~', r'\textasciitilde{}')
        .replace('_', r'\_')
        .replace('$', r'\$')
        .replace('%', r'\%')
        .replace('&', r'\&')
        .replace('#', r'\#')
    )
    return r'\text{' + escaped + '}'


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def escape_text_for_latex(text: str) -> str:
    return _escape_text_for_latex(text)


def _get_multigate_parameters(args: protocols.CircuitDiagramInfoArgs) -> tuple[int, int] | None:
    if (args.label_map is None) or (args.known_qubits is None):
        return None

    indices = [args.label_map[q] for q in args.known_qubits]
    min_index = min(indices)
    n_qubits = len(args.known_qubits)
    if sorted(indices) != list(range(min_index, min_index + n_qubits)):
        return None
    return min_index, n_qubits


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def get_multigate_parameters(args: protocols.CircuitDiagramInfoArgs) -> tuple[int, int] | None:
    return _get_multigate_parameters(args)


def _hardcoded_qcircuit_diagram_info(op: ops.Operation) -> protocols.CircuitDiagramInfo | None:
    if not isinstance(op, ops.GateOperation):
        return None
    symbols = (
        (r'\targ',)
        if op.gate == ops.X
        else (
            (r'\control', r'\control')
            if op.gate == ops.CZ
            else (
                (r'\control', r'\targ')
                if op.gate == ops.CNOT
                else (r'\meter',) if isinstance(op.gate, ops.MeasurementGate) else ()
            )
        )
    )
    return protocols.CircuitDiagramInfo(symbols) if symbols else None


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def hardcoded_qcircuit_diagram_info(op: ops.Operation) -> protocols.CircuitDiagramInfo | None:
    return _hardcoded_qcircuit_diagram_info(op)


def _convert_text_diagram_info_to_qcircuit_diagram_info(
    info: protocols.CircuitDiagramInfo,
) -> protocols.CircuitDiagramInfo:
    labels = [_escape_text_for_latex(e) for e in info.wire_symbols]
    if info.exponent != 1:
        labels[0] += '^{' + str(info.exponent) + '}'
    symbols = tuple(r'\gate{' + l + '}' for l in labels)
    return protocols.CircuitDiagramInfo(symbols)


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def convert_text_diagram_info_to_qcircuit_diagram_info(
    info: protocols.CircuitDiagramInfo,
) -> protocols.CircuitDiagramInfo:
    return _convert_text_diagram_info_to_qcircuit_diagram_info(info)


def _multigate_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo | None:
    if not (
        isinstance(op, ops.GateOperation) and isinstance(op.gate, ops.InterchangeableQubitsGate)
    ):
        return None

    multigate_parameters = _get_multigate_parameters(args)
    if multigate_parameters is None:
        return None

    info = protocols.circuit_diagram_info(op, args, default=None)

    min_index, n_qubits = multigate_parameters
    name = _escape_text_for_latex(
        str(op.gate).rsplit('**', 1)[0] if isinstance(op, ops.GateOperation) else str(op)
    )
    if (info is not None) and (info.exponent != 1):
        name += '^{' + str(info.exponent) + '}'
    box = r'\multigate{' + str(n_qubits - 1) + '}{' + name + '}'
    ghost = r'\ghost{' + name + '}'
    assert args.label_map is not None
    assert args.known_qubits is not None
    symbols = tuple(box if (args.label_map[q] == min_index) else ghost for q in args.known_qubits)
    # Force exponent=1 to defer to exponent formatting given above.
    return protocols.CircuitDiagramInfo(symbols, connected=False)


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def multigate_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo | None:
    return _multigate_qcircuit_diagram_info(op, args)


def _fallback_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo:
    args = args.with_args(use_unicode_characters=False)
    info = protocols.circuit_diagram_info(op, args, default=None)
    if info is None:
        name = str(op.gate or op)
        n_qubits = len(op.qubits)
        symbols = tuple(f'#{i + 1}' if i else name for i in range(n_qubits))
        info = protocols.CircuitDiagramInfo(symbols)
    return _convert_text_diagram_info_to_qcircuit_diagram_info(info)


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def fallback_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo:
    return _fallback_qcircuit_diagram_info(op, args)


def _get_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo:
    info = _hardcoded_qcircuit_diagram_info(op)
    if info is None:
        info = _multigate_qcircuit_diagram_info(op, args)
    if info is None:
        info = _fallback_qcircuit_diagram_info(op, args)
    return info


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def get_qcircuit_diagram_info(
    op: ops.Operation, args: protocols.CircuitDiagramInfoArgs
) -> protocols.CircuitDiagramInfo:
    return _get_qcircuit_diagram_info(op, args)
