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

"""Tools for representing a device as an edge-labelled graph.

This module models a quantum device (`cirq.Device`) using labelled undirected
hypergraphs (`UndirectedHypergraph`). Representing connectivity as a hypergraph
rather than a standard graph lets a single data structure describe single-qubit
operations (1-vertex hyperedges), two-qubit interactions (2-vertex hyperedges),
and higher-arity multi-qubit operations uniformly.

An `UndirectedGraphDevice` combines two hypergraphs:

*   A device graph (`device_graph`), whose vertices are `cirq.Qid` objects and
    whose hyperedges are sets of qubits that can jointly support an operation.
    Each edge is labelled by a
    `cirq.contrib.graph_device.graph_device.UndirectedGraphDeviceEdge`
    (defining which operations are allowed on those qubits and their durations)
    or `None` as an unlabelled placeholder.

*   An optional crosstalk graph (`crosstalk_graph`), whose vertices are
    `frozenset`s of qubits corresponding to device edges, and whose hyperedges
    (of size at least 2) carry validator callables (or `None` to forbid any
    operation on an incident edge) checked during moment validation.

Key components of this module include:

*   `UndirectedGraphDevice`: A `cirq.Device` subclass backed by a device
    hypergraph and an optional crosstalk hypergraph. It validates operations,
    moments, and circuits, queries operation durations via `duration_of`, and
    can be merged with another graph device using `+` or `+=`.

*   `UndirectedHypergraph`: A mutable, labelled undirected hypergraph with
    vertex/edge manipulation, graph union (`+` and `+=`), and random generation
    via `UndirectedHypergraph.random`.

*   `FixedDurationUndirectedGraphDeviceEdge` (a class taking a `cirq.Duration`)
    and `UnconstrainedUndirectedGraphDeviceEdge` (a singleton instance):
    Built-in implementations of `UndirectedGraphDeviceEdge` that allow any
    operation on an edge with a fixed duration or zero duration, respectively.
    Subclass `UndirectedGraphDeviceEdge` to enforce custom gate sets or
    operation-dependent durations.

*   `uniform_undirected_graph_device` and `uniform_undirected_linear_device`:
    Convenience builders for devices whose edges (or contiguous edges of the
    same arity on a line of `cirq.LineQubit`s) share a common edge label.

Example:

>>> import cirq
>>> from cirq.contrib import graph_device
>>> one_q = graph_device.FixedDurationUndirectedGraphDeviceEdge(
...     cirq.Duration(nanos=20)
... )
>>> two_q = graph_device.FixedDurationUndirectedGraphDeviceEdge(
...     cirq.Duration(nanos=40)
... )
>>> device = graph_device.uniform_undirected_linear_device(
...     3, {1: one_q, 2: two_q}
... )
>>> q0, q1, q2 = device.qubits
>>> device.duration_of(cirq.CZ(q0, q1))
cirq.Duration(nanos=40)
>>> device.validate_circuit(cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1)))
>>> device.validate_operation(cirq.CZ(q0, q2))
Traceback (most recent call last):
    ...
ValueError: (cirq.LineQubit(0), cirq.LineQubit(2)) not in device graph edges
"""

from cirq.contrib.graph_device.hypergraph import UndirectedHypergraph as UndirectedHypergraph

from cirq.contrib.graph_device.graph_device import (
    is_undirected_device_graph as is_undirected_device_graph,
    is_crosstalk_graph as is_crosstalk_graph,
    FixedDurationUndirectedGraphDeviceEdge as FixedDurationUndirectedGraphDeviceEdge,
    UndirectedGraphDevice as UndirectedGraphDevice,
    UnconstrainedUndirectedGraphDeviceEdge as UnconstrainedUndirectedGraphDeviceEdge,
)

from cirq.contrib.graph_device.uniform_graph_device import (
    uniform_undirected_graph_device as uniform_undirected_graph_device,
    uniform_undirected_linear_device as uniform_undirected_linear_device,
)
