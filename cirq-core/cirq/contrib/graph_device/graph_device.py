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

import abc
import itertools
from collections.abc import Hashable, Iterable
from typing import Any, cast, NoReturn, TYPE_CHECKING

from cirq import devices, ops, value
from cirq.contrib.graph_device.hypergraph import UndirectedHypergraph

if TYPE_CHECKING:
    import cirq


class UndirectedGraphDeviceEdge(metaclass=abc.ABCMeta):
    """An edge of an undirected graph device."""

    @abc.abstractmethod
    def duration_of(self, operation: ops.Operation) -> value.Duration:
        pass

    @abc.abstractmethod
    def validate_operation(self, operation: ops.Operation) -> None:
        pass


@value.value_equality
class FixedDurationUndirectedGraphDeviceEdge(UndirectedGraphDeviceEdge):
    """An edge of an undirected graph device on which every operation is
    allowed and has the same duration."""

    def __init__(self, duration: value.Duration) -> None:
        self._duration = duration

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        return self._duration

    def validate_operation(self, operation: ops.Operation) -> None:
        pass

    def _value_equality_values_(self):
        return self._duration


class _UnconstrainedUndirectedGraphDeviceEdge(UndirectedGraphDeviceEdge):
    """A device edge that allows everything."""

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        return value.Duration(picos=0)

    def validate_operation(self, operation: ops.Operation) -> None:
        pass

    def __eq__(self, other):
        return self.__class__ == other.__class__


UnconstrainedUndirectedGraphDeviceEdge = _UnconstrainedUndirectedGraphDeviceEdge()


def is_undirected_device_graph(graph: UndirectedHypergraph) -> bool:
    if not isinstance(graph, UndirectedHypergraph):
        return False
    if not all(isinstance(v, ops.Qid) for v in graph.vertices):
        return False
    for label in graph.labelled_edges.values():
        if not (label is None or isinstance(label, UndirectedGraphDeviceEdge)):
            return False
    return True


def is_crosstalk_graph(graph: UndirectedHypergraph) -> bool:
    if not isinstance(graph, UndirectedHypergraph):
        return False
    for vertex in graph.vertices:
        if not isinstance(vertex, frozenset):
            return False
        if not all(isinstance(v, ops.Qid) for v in vertex):
            return False
    for edge, label in graph.labelled_edges.items():
        if len(edge) < 2:
            return False
        if not ((label is None) or callable(label)):
            return False
    return True


def raise_crosstalk_error(*ops: ops.Operation) -> NoReturn:
    raise ValueError(f'crosstalk on {ops}')


class UndirectedGraphDevice(devices.Device):
    """A device whose properties are represented by an edge-labelled graph.

    Each (undirected) edge of the device graph is labelled by an
    UndirectedGraphDeviceEdge or None. None indicates that any operation is
    allowed and has zero duration.

    Each (undirected) edge of the constraint graph is labelled either by a
    function or None. The function takes as arguments operations on the
    adjacent device edges and raises an error if they are not simultaneously
    executable. If None, no such operations are allowed.

    Note that
        * the crosstalk graph is allowed to have vertices (i.e. device edges)
            that do not exist in the graph device.
        * duration_of does not check that operation is valid.
    """

    def __init__(
        self,
        device_graph: UndirectedHypergraph | None = None,
        crosstalk_graph: UndirectedHypergraph | None = None,
    ) -> None:
        """Inits UndirectedGraphDevice.

        Args:
            device_graph: An undirected hypergraph whose vertices correspond to
                qubits and whose edges determine allowable operations and their
                durations.
            crosstalk_graph: An undirected hypergraph whose vertices are edges
                of device_graph and whose edges give simultaneity constraints
                thereon.

        Raises:
            TypeError: If the crosstalk graph is not a valid crosstalk graph.
        """

        if device_graph is None:
            device_graph = UndirectedHypergraph()
        if not is_undirected_device_graph(device_graph):
            raise TypeError(f'not is_undirected_device_graph({device_graph})')
        if crosstalk_graph is None:
            crosstalk_graph = UndirectedHypergraph()
        if not is_crosstalk_graph(crosstalk_graph):
            raise TypeError(f'not is_crosstalk_graph({crosstalk_graph})')

        self.device_graph = device_graph
        self.crosstalk_graph = crosstalk_graph

    @property
    def qubits(self) -> tuple[cirq.Qid, ...]:
        """The qubits of the device graph, in sorted order."""
        return cast(tuple['cirq.Qid', ...], tuple(sorted(self.device_graph.vertices)))

    @property
    def edges(self) -> tuple[frozenset[Hashable], ...]:
        """The edges of the device graph, as `frozenset`s of qubits."""
        return tuple(sorted(self.device_graph.edges))

    @property
    def labelled_edges(self) -> dict[frozenset, Any]:
        """A shallow copy of the mapping from each device graph edge to its label."""
        return self.device_graph.labelled_edges

    def get_device_edge_from_op(self, operation: ops.Operation) -> UndirectedGraphDeviceEdge:
        return self.device_graph.labelled_edges[frozenset(operation.qubits)]

    def duration_of(self, operation: ops.Operation) -> value.Duration:
        return self.get_device_edge_from_op(operation).duration_of(operation)

    def validate_operation(self, operation: ops.Operation) -> None:
        try:
            device_edge = self.get_device_edge_from_op(operation)
        except Exception as error:
            if frozenset(operation.qubits) not in self.device_graph.edges:
                raise ValueError(f'{operation.qubits} not in device graph edges') from error
            raise  # pragma: no cover
        device_edge.validate_operation(operation)

    def validate_crosstalk(
        self, operation: ops.Operation, other_operations: Iterable[ops.Operation]
    ) -> None:
        adjacent_crosstalk_edges = frozenset(
            self.crosstalk_graph._adjacency_lists.get(frozenset(operation.qubits), ())
        )
        for crosstalk_edge in adjacent_crosstalk_edges:
            # pylint: disable=unreachable
            label = self.crosstalk_graph.labelled_edges[crosstalk_edge]
            validator = (
                raise_crosstalk_error(operation, *other_operations) if (label is None) else label
            )
            for crosstalk_operations in itertools.combinations(
                other_operations, len(crosstalk_edge) - 1
            ):
                validator(operation, *crosstalk_operations)

    def validate_moment(self, moment: cirq.Moment) -> None:
        super().validate_moment(moment)
        ops = moment.operations
        for i, op in enumerate(ops):
            other_ops = ops[:i] + ops[i + 1 :]
            self.validate_crosstalk(op, other_ops)

    def __eq__(self, other):
        return (self.device_graph == other.device_graph) and (
            self.crosstalk_graph == other.crosstalk_graph
        )

    def __iadd__(self, other):
        self.device_graph += other.device_graph
        self.crosstalk_graph += other.crosstalk_graph
        return self

    def __copy__(self):
        return self.__class__(
            device_graph=self.device_graph.__copy__(),
            crosstalk_graph=self.crosstalk_graph.__copy__(),
        )

    def __add__(self, other):
        device_sum = self.__copy__()
        device_sum += other
        return device_sum
