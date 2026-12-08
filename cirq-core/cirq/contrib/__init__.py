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

"""Community-contributed functionality that is not part of core supported Cirq APIs.

The Cirq contrib module serves as both a place to put ecosystem integrations and
as a kind of incubator for experimental features. New modules that are not yet
ready for full production use in Cirq can be introduced as contrib modules.

Contrib modules do not carry guarantees of stability or backwards compatibility
between releases of Cirq.
"""

from typing import TYPE_CHECKING

from cirq import _compat, _import
from cirq.contrib import acquaintance  # noqa: F401
from cirq.contrib import graph_device  # noqa: F401
from cirq.contrib import quirk  # noqa: F401
from cirq.contrib.qcircuit import circuit_to_latex_using_qcircuit as circuit_to_latex_using_qcircuit
from cirq.contrib import json  # noqa: F401
from cirq.contrib.circuitdag import CircuitDag as CircuitDag, Unique as Unique

if TYPE_CHECKING:
    from cirq.contrib import quantikz as quantikz
else:
    quantikz = _import.LazyLoader("quantikz", globals(), "cirq.contrib.quantikz")
del TYPE_CHECKING

_compat.deprecate_attributes(
    __name__,
    dict.fromkeys(
        ["CircuitDag", "Unique"],
        (
            "v1.9",
            (
                "This object will be removed from the cirq.contrib module.\n"
                "Please import it from the cirq.contrib.circuitdag module instead."
            ),
        ),
    ),
)
