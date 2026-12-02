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

import cirq
import cirq.contrib.qcircuit as ccq


def test_get_qcircuit_diagram_info() -> None:
    qubit_map: dict[cirq.LabelEntity, int]
    qubits = cirq.NamedQubit('x'), cirq.NamedQubit('y')

    gate = cirq.SwapPowGate(exponent=0.5)
    op = gate(*qubits)
    qubit_map = {q: i for i, q in enumerate(qubits)}
    args = cirq.CircuitDiagramInfoArgs(
        known_qubits=qubits,
        known_qubit_count=None,
        use_unicode_characters=True,
        precision=3,
        label_map=qubit_map,
    )
    with cirq.testing.assert_deprecated('cirq.contrib.qcircuit is deprecated', deadline='v1.9'):
        actual_info = ccq.get_qcircuit_diagram_info(op, args)
    name = r'{\text{SWAP}^{0.5}}'
    expected_info = cirq.CircuitDiagramInfo(
        (r'\multigate{1}' + name, r'\ghost' + name), exponent=1, connected=False
    )
    assert actual_info == expected_info

    gate = cirq.SWAP
    op = gate(*qubits)
    qubit_map = dict(zip(qubits, (4, 3)))
    args = cirq.CircuitDiagramInfoArgs(
        known_qubits=qubits,
        known_qubit_count=None,
        use_unicode_characters=True,
        precision=3,
        label_map=qubit_map,
    )
    with cirq.testing.assert_deprecated('cirq.contrib.qcircuit is deprecated', deadline='v1.9'):
        actual_info = ccq.get_qcircuit_diagram_info(op, args)
    expected_info = cirq.CircuitDiagramInfo(
        (r'\ghost{\text{SWAP}}', r'\multigate{1}{\text{SWAP}}'), connected=False
    )
    assert actual_info == expected_info

    qubit_map = dict(zip(qubits, (2, 5)))
    args = cirq.CircuitDiagramInfoArgs(
        known_qubits=qubits,
        known_qubit_count=None,
        use_unicode_characters=True,
        precision=3,
        label_map=qubit_map,
    )
    with cirq.testing.assert_deprecated('cirq.contrib.qcircuit is deprecated', deadline='v1.9'):
        actual_info = ccq.get_qcircuit_diagram_info(op, args)
    expected_info = cirq.CircuitDiagramInfo((r'\gate{\text{Swap}}',) * 2)
    assert actual_info == expected_info

    with cirq.testing.assert_deprecated('cirq.contrib.qcircuit is deprecated', deadline='v1.9'):
        actual_info = ccq.get_qcircuit_diagram_info(
            op, cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
        )
    assert actual_info == expected_info


def test_qcircuit_diagram_info_functions_deprecated() -> None:
    from cirq.contrib.qcircuit import qcircuit_diagram_info

    q0, q1 = cirq.LineQubit.range(2)
    args = cirq.CircuitDiagramInfoArgs(
        known_qubits=(q0, q1),
        known_qubit_count=None,
        use_unicode_characters=True,
        precision=3,
        label_map={q0: 0, q1: 1},
    )
    expected_msgs = (
        'cirq.contrib.qcircuit is deprecated',
        'cirq.contrib.quantikz',
        'https://github.com/quantumlib/Cirq/issues/8355',
    )

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert ccq.escape_text_for_latex('q_0') == r'\text{q\_0}'

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert ccq.get_multigate_parameters(args) == (0, 2)

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert qcircuit_diagram_info.hardcoded_qcircuit_diagram_info(
            cirq.X(q0)
        ) == cirq.CircuitDiagramInfo((r'\targ',))

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert qcircuit_diagram_info.convert_text_diagram_info_to_qcircuit_diagram_info(
            cirq.CircuitDiagramInfo(('H',))
        ) == cirq.CircuitDiagramInfo((r'\gate{\text{H}}',))

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert qcircuit_diagram_info.multigate_qcircuit_diagram_info(
            cirq.SWAP(q0, q1), args
        ) == cirq.CircuitDiagramInfo(
            (r'\multigate{1}{\text{SWAP}}', r'\ghost{\text{SWAP}}'), connected=False
        )

    with cirq.testing.assert_deprecated(*expected_msgs, deadline='v1.9'):
        assert qcircuit_diagram_info.fallback_qcircuit_diagram_info(
            cirq.H(q0), cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
        ) == cirq.CircuitDiagramInfo((r'\gate{\text{H}}',))
