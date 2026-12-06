# Copyright 2022 The Cirq Developers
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

"""Tools for representing a Circuit as a directed acyclic graph.

The main class in this module is `CircuitDag`, a `networkx.DiGraph` whose nodes
hold the operations of a circuit and whose edges record which operations must
be applied before which others.  By default, two operations are directly
ordered when they act on a common qubit; the graph also contains every ordering
that follows from those by transitivity.  This representation is useful for
tasks that depend on the ordering constraints between operations rather than on
the moment structure of a circuit, such as reordering or routing operations.

The other class, `Unique`, is the wrapper that `CircuitDag` uses to store
operations as graph nodes, so that equal operations at different places in a
circuit remain distinct nodes.

For example:

>>> import cirq
>>> from cirq.contrib import circuitdag
>>> q0, q1, q2 = cirq.LineQubit.range(3)
>>> circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q2), cirq.CZ(q1, q2))
>>> dag = circuitdag.CircuitDag.from_circuit(circuit)
>>> for line in sorted(f'{before.val} precedes {after.val}' for before, after in dag.edges):
...     print(line)
CNOT(q(0), q(1)) precedes CZ(q(1), q(2))
H(q(0)) precedes CNOT(q(0), q(1))
H(q(0)) precedes CZ(q(1), q(2))
X(q(2)) precedes CZ(q(1), q(2))
>>> print(dag.to_circuit())
0: ───H───@───────
          │
1: ───────X───@───
              │
2: ───X───────@───
"""

from cirq.contrib.circuitdag.circuit_dag import CircuitDag as CircuitDag, Unique as Unique
