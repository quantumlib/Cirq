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

"""Convenience constructors for uniform undirected graph devices."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import Any

from cirq import devices, ops
from cirq.contrib.graph_device.graph_device import UndirectedGraphDevice, UndirectedGraphDeviceEdge
from cirq.contrib.graph_device.hypergraph import UndirectedHypergraph


def uniform_undirected_graph_device(
    edges: Iterable[Iterable[ops.Qid]], edge_label: UndirectedGraphDeviceEdge | None = None
) -> UndirectedGraphDevice:
    """An undirected graph device all of whose edges share the same label.

    Each element of `edges` is converted to a `frozenset` of qubits and added to
    the device graph (along with its constituent qubits as vertices) with label
    `edge_label`.

    Args:
        edges: An iterable of qubit iterables specifying the hyperedges of the
            device graph.
        edge_label: The label to apply to every edge. Defaults to `None`. Pass
            a `cirq.contrib.graph_device.graph_device.UndirectedGraphDeviceEdge`
            instance (such as `UnconstrainedUndirectedGraphDeviceEdge` or a
            `FixedDurationUndirectedGraphDeviceEdge(duration)` instance) if the
            resulting device will be used to validate operations or query
            durations.

    Returns:
        An `UndirectedGraphDevice` with the specified edges and uniform label.
    """

    labelled_edges: dict[Iterable[Hashable], Any] = {frozenset(edge): edge_label for edge in edges}
    device_graph = UndirectedHypergraph(labelled_edges=labelled_edges)
    return UndirectedGraphDevice(device_graph=device_graph)


def uniform_undirected_linear_device(
    n_qubits: int, edge_labels: Mapping[int, UndirectedGraphDeviceEdge | None]
) -> UndirectedGraphDevice:
    """A uniform, undirected graph device whose qubits are arranged on a line.

    Uniformity refers to the fact that all edges of the same size (arity) have
    the same label. For each `(arity, label)` entry in `edge_labels`, every
    contiguous group of `arity` qubits along `cirq.LineQubit.range(n_qubits)`
    is added as an edge with that label. If `edge_labels` is empty (or every key
    exceeds `n_qubits`), an empty device is returned.

    Args:
        n_qubits: The number of `cirq.LineQubit`s on the line.
        edge_labels: A mapping from edge arity (at least 1) to the edge label
            applied to all contiguous edges of that size.

    Returns:
        An `UndirectedGraphDevice` over `cirq.LineQubit.range(n_qubits)` with
        the specified uniform edge labels (or an empty device if `edge_labels`
        is empty or no key is `<= n_qubits`).

    Raises:
        ValueError: If any key in `edge_labels` is less than 1.
    """

    if edge_labels and (min(edge_labels) < 1):
        raise ValueError(f'edge sizes {tuple(edge_labels.keys())} must be at least 1.')

    device = UndirectedGraphDevice()
    for arity, label in edge_labels.items():
        edges = (devices.LineQubit.range(i, i + arity) for i in range(n_qubits - arity + 1))
        device += uniform_undirected_graph_device(edges, label)
    return device
