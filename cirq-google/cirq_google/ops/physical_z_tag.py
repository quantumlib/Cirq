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

"""A class that can be used to denote a physical Z gate."""

from __future__ import annotations

from typing import Any

import cirq
from cirq_google.api.v2 import program_pb2


class PhysicalZTag:
    """Class to add as a tag onto an Operation to denote a Physical Z operation.

    By default, Z rotations on Google devices are implemented virtually by
    updating the hardware compiler's per-qubit software phase tracking,
    propagating them forward through single-qubit microwave gates and diagonal
    (`cirq.CZ`, `cirq.CZPowGate`) or swap-like (`cirq_google.SYC`) two-qubit
    gates until they reach a gate through which they cannot be pushed virtually
    (such as `cirq.ISWAP ** 0.5`).

    Attaching an instance of `PhysicalZTag()` instructs the hardware compiler
    to use physical Z frequency-detuning pulses instead of virtual Z tracking:

    *   On a `cirq.ZPowGate`: executes the Z rotation as a physical Z pulse.
    *   On a single-qubit gate with a trailing Z component (such as
        `cirq.PhasedXZGate`, `cirq.HPowGate`, or
        `cirq.ops.SingleQubitCliffordGate`): executes the trailing Z rotation
        as a physical Z pulse instead of a virtual Z.
    *   On a two-qubit entangling gate that uses virtual-Z phase matching by
        default (such as `cirq.CZ`, `cirq.CZPowGate`, or `cirq_google.SYC`):
        uses pre-gate physical Z rotations for phase matching instead of
        virtual Z phase matching. On entanglers that already use physical Z
        phase matching by default, such as `cirq.ISWAP ** 0.5`,
        `cirq.ISWAP ** -0.5`, or calibrated partial-swap `cirq.FSimGate`
        operations (e.g., with `cirq_google.FSimViaModelTag()`), this tag has
        no additional effect.

    Note that client-side transformers such as `cirq.eject_z` and
    `cirq.optimize_for_target_gateset` may strip `PhysicalZTag()` unless
    `cirq_google.PhysicalZTag()` is passed in
    `cirq.TransformerContext.tags_to_ignore`.
    """

    def __str__(self) -> str:
        return 'PhysicalZTag()'

    def __repr__(self) -> str:
        return 'cirq_google.PhysicalZTag()'

    def _json_dict_(self) -> dict[str, Any]:
        return cirq.obj_to_dict_helper(self, [])

    def __eq__(self, other) -> bool:
        return isinstance(other, PhysicalZTag)

    def __hash__(self) -> int:
        return 123

    def to_proto(self, msg: program_pb2.Tag | None = None) -> program_pb2.Tag:
        if msg is None:
            msg = program_pb2.Tag()
        msg.physical_z.SetInParent()
        return msg

    @staticmethod
    def from_proto(msg: program_pb2.Tag) -> PhysicalZTag:
        return PhysicalZTag()
